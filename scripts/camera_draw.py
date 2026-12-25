"""#837, lane C: the provisional camera pair's pictures along a recorded walk, drawn by an eye.

  camera_draw.py NAME_head.npz OUT --pair PAIR.json [--anchor mid] [--passes K] [--bodies NAME_bodies.npz]

Every `--every` ticks (10 = 10 Hz) of a walk camera_walks.py recorded, both cameras at their TRUE
poses (the head's body's pose and the pair's mount) are drawn by an eye served at
127.0.0.1:`--port`: POST /shoot {camera: {pos, forward, up, fovy, width, height}, passes,
[anchor: [x, y]], [state: {names, pos, quat}], [hide: [names]]} answering {png, [depth, label],
[lamps]} -- in loop-1225, the website's own eye page with a throwaway hook, which is not in this
repository. One render serves both real lenses: f 522 px (the 3.6 mm lens on the 728x544 stream)
over the 2.8 mm lens's field, 936x700; the 3.6 mm picture is its middle 728x544, the 2.8 mm one it
resized to 728x544 (camera_vo.lens_image). `--lens f2.1` draws that field apart at 728x544.
`--anchor mid` lights both pictures of a frame from the pair's middle (the lit eye picks its lamps
and the sun's shadow box by an anchor). `--bodies` draws the sim's state as recorded (every body at
its pose, the robot's own arms too, the head the pair sits in hidden); `--ghost S` adds the other
robot as this robot's own bodies S seconds later, drawn, never flown.

Writes OUT/{L,R}/NNNNNN.png, with `--passes K` the left camera's depth (float32 metres, .f32.gz)
and labels (.u16.gz) every K-th frame, OUT/lamps/ (the lamps the eye lit), and OUT/frames.json:
each frame's tick, time, phase, camera poses and anchor. Resumable: a frame whose right picture is
on disk is skipped.
"""
import argparse
import base64
import gzip
import json
import math
import pathlib
import sys
import time
import urllib.request

import numpy as np

RENDER_F_PX = 522.0         # the 3.6 mm lens at 728 px (3.6 mm / 6.9 um)


def quat_mat(w, x, y, z):
  return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                   [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                   [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def cameras(row, cols, mount):
  """Both cameras' (pos, forward, up) in the world, from a head row."""
  c = {k: row[cols.index(k)] for k in cols}
  R = quat_mat(c["hqw"], c["hqx"], c["hqy"], c["hqz"])
  p = np.array([c["hx"], c["hy"], c["hz"]])
  pt = math.radians(mount["pitch_down_deg"])
  fwd = R @ np.array([math.cos(pt), 0.0, -math.sin(pt)])
  up = R @ np.array([math.sin(pt), 0.0, math.cos(pt)])
  out = {}
  for side, s in (("L", 1.0), ("R", -1.0)):
    out[side] = (p + R @ np.array([mount["x_m"], s * mount["baseline_m"] / 2, mount["z_m"]]), fwd, up)
  return out


def render_size(pair, lens):
  if lens == "both":
    L = pair["lenses"]["f2.8"]
    w = 2 * RENDER_F_PX * math.tan(math.radians(L["hfov_deg"] / 2))
    W = int(round(w / 2)) * 2
    H = int(round(W * pair["part"]["sensor_px"][1] / pair["part"]["sensor_px"][0] / 2)) * 2
    return W, H, math.degrees(2 * math.atan(H / 2 / RENDER_F_PX))
  W, H = pair["stream"]["px"]
  return W, H, pair["lenses"][lens]["vfov_deg"]


def pair_middle(cams):
  """The light's anchor for both pictures of a pair: the pair's middle in plan (MuJoCo x, y)."""
  return [float((cams["L"][0][0] + cams["R"][0][0]) / 2), float((cams["L"][0][1] + cams["R"][0][1]) / 2)]


#: The second robot's prefix in the eye's pair scene (pluggybot.robot.SECOND_PREFIX).
SECOND_PREFIX = "r2_"
#: `--ghost`: the other robot is drawn only while its root is this far from the camera at least:
#: the pair's discs keep a robot 0.65 m from another standing one; 1.0 m leaves its body whole.
GHOST_MIN_M = 1.0


def state_at(bodies, j, own, ghost_j=None, ghost_root=None, cam=None):
  """The sim's state to draw at body row `j`: every body's pose; with `ghost_j`, the robot's own
  bodies at row `ghost_j` drawn again as the second robot (unless its root is under GHOST_MIN_M
  from `cam`). Returns (state, ghost drawn)."""
  names = [str(n) for n in bodies["names"]]
  xpos, xquat = bodies["xpos"], bodies["xquat"]           # each read once: an npz's are decompressed whole
  out_n, out_p, out_q = list(names), xpos[j].tolist(), xquat[j].tolist()
  drawn = False
  if ghost_j is not None:
    gp, gq = xpos[ghost_j], xquat[ghost_j]
    r = names.index(ghost_root)
    if np.hypot(gp[r, 0] - cam[0], gp[r, 1] - cam[1]) >= GHOST_MIN_M:
      for i in own:
        out_n.append(SECOND_PREFIX + names[i])
        out_p.append(gp[i].tolist())
        out_q.append(gq[i].tolist())
      drawn = True
  return {"names": out_n, "pos": out_p, "quat": out_q}, drawn


def shoot(port, cam, passes, anchor=None, state=None, hide=None):
  ask = {"camera": cam, "passes": passes}
  if anchor is not None:
    ask["anchor"] = anchor
  if state is not None:
    ask["state"] = state
  if hide:
    ask["hide"] = hide
  req = urllib.request.Request(f"http://127.0.0.1:{port}/shoot", headers={"content-type": "application/json"},
                               data=json.dumps(ask).encode())
  r = json.loads(urllib.request.urlopen(req, timeout=300).read())
  if "error" in r:
    raise RuntimeError(r["error"])
  return r


def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("head", help="the walk's NAME_head.npz (camera_walks.py)")
  ap.add_argument("out")
  ap.add_argument("--pair", required=True, help="the pair's JSON (part, lenses, stream, mount)")
  ap.add_argument("--port", type=int, default=5221)
  ap.add_argument("--every", type=int, default=10)
  ap.add_argument("--lens", default="both")
  ap.add_argument("--passes", type=int, default=0, help="the left's depth and labels every K-th frame")
  ap.add_argument("--dense", default=None, help="NAME_dense.npz, for the phases")
  ap.add_argument("--limit", type=int, default=0)
  ap.add_argument("--anchor", choices=("none", "mid"), default="none",
                  help="mid: the lit eye's anchor is the pair's middle in plan, for both pictures (rooftop #596)")
  ap.add_argument("--bodies", default=None, help="NAME_bodies.npz (camera_walks.py --bodies): draw the sim's state")
  ap.add_argument("--hide", default="waist_yaw_link,nav_cam_body",
                  help="--bodies: bodies hidden (the head the pair sits in; the camera module it replaces)")
  ap.add_argument("--ghost", type=float, default=0.0,
                  help="--bodies: the other robot drawn as this robot's own bodies this many s later (DRAWN, never flown)")
  a = ap.parse_args(argv)
  pair = json.loads(pathlib.Path(a.pair).read_text())
  z = np.load(a.head)
  rows, cols = z["rows"], list(z["columns"])
  from camera_vo import even_rows                  # frames are picked by row: a get-up's gap is refused
  even_rows(rows[:, cols.index("t")])
  phase = np.load(a.dense)["phase"] if a.dense else None
  W, H, fovy = render_size(pair, a.lens)
  out = pathlib.Path(a.out)
  for d in ("L", "R", "depth", "label", "lamps"):
    (out / d).mkdir(parents=True, exist_ok=True)
  idx = list(range(0, len(rows), a.every))
  if a.limit:
    idx = idx[:a.limit]
  bodies = own = None
  if a.bodies:
    bodies = dict(np.load(a.bodies))   # loaded once: an npz decompresses an array whole at every read (1.5 s a frame)
    tick_row = {int(t): j for j, t in enumerate(bodies["ticks"])}
    bn = [str(n) for n in bodies["names"]]
    # the robot's own bodies: its root's subtree, as the world compiled it (camera_walks.py's `robot`)
    own = [int(i) for i in bodies["robot"]]
    root = bn[min(own)]
    ghost_rows = int(round(a.ghost * 100 / (bodies["ticks"][1] - bodies["ticks"][0]))) if a.ghost else 0
  frames = []
  t0, n, spent = time.time(), 0, 0.0
  for k, i in enumerate(idx):
    cams = cameras(rows[i], cols, pair["mount"])
    frames.append({"k": k, "tick": i, "t": float(rows[i, 0]), "phase": None if phase is None else str(phase[i]),
                   "cams": {s: [list(map(float, v)) for v in cams[s]] for s in cams}})
    anchor = pair_middle(cams) if a.anchor == "mid" else None
    frames[-1]["anchor"] = anchor
    if (out / "R" / f"{k:06d}.png").exists():
      if (out / "lamps" / f"{k:06d}.json").exists():
        frames[-1]["lamps"] = json.loads((out / "lamps" / f"{k:06d}.json").read_text())
      continue
    lamps = {}
    state = None
    if bodies is not None:
      j = tick_row[i]
      gj = j + ghost_rows if ghost_rows and j + ghost_rows < len(bodies["ticks"]) else None
      mid = [(cams["L"][0][0] + cams["R"][0][0]) / 2, (cams["L"][0][1] + cams["R"][0][1]) / 2]
      state, drawn = state_at(bodies, j, own, gj, root, mid)
      frames[-1]["ghost"] = drawn
    for s in ("L", "R"):
      pos, fwd, up = cams[s]
      cam = {"pos": list(map(float, pos)), "forward": list(map(float, fwd)), "up": list(map(float, up)),
             "fovy": fovy, "width": W, "height": H}
      passes = s == "L" and a.passes > 0 and k % a.passes == 0
      ts = time.time()
      r = shoot(a.port, cam, passes, anchor, state, a.hide.split(",") if bodies is not None else None)
      spent += time.time() - ts
      lamps[s] = r.get("lamps")
      if passes:
        (out / "depth" / f"{k:06d}.f32.gz").write_bytes(gzip.compress(base64.b64decode(r["depth"]), 3))
        (out / "label" / f"{k:06d}.u16.gz").write_bytes(gzip.compress(base64.b64decode(r["label"]), 3))
      p = out / s / f"{k:06d}.png"
      p.with_suffix(".tmp").write_bytes(base64.b64decode(r["png"]))
      p.with_suffix(".tmp").rename(p)
      n += 1
    frames[-1]["lamps"] = lamps
    (out / "lamps" / f"{k:06d}.json").write_text(json.dumps(lamps))
    if k % 500 == 0:
      print(f"frame {k}/{len(idx)}: {n} pictures, {spent / max(n, 1) * 1000:.0f} ms each, {time.time() - t0:.0f} s", flush=True)
  meta = {"head": a.head, "every": a.every, "lens": a.lens, "W": W, "H": H, "fovy": fovy,
          "renderFpx": RENDER_F_PX if a.lens == "both" else None, "anchor": a.anchor, "bodies": a.bodies,
          "hide": a.hide if a.bodies else None, "ghostS": a.ghost, "pair": pair, "frames": frames}
  (out / "frames.json").write_text(json.dumps(meta))
  print(f"done: {len(idx)} frames, {n} pictures drawn in {time.time() - t0:.0f} s")
  return 0


if __name__ == "__main__":
  sys.exit(main())
