"""#816's three.js batch: the views along the robot's own paths, checked and
counted before any model reads them (numpy alone, beside `depth_score.py`).

`depth_spike.py --path ROOT` lays the truth (MuJoCo's depth and its body map
at each kept pose, both ordinary cameras at three turns of the waist); the
site's eye page, patched, draws each view's picture, its depth (the truth the
models are scored against) and which mesh each pixel shows (ROOT/eye/). This
script reads them all:

`--check ROOT`: per view, (1) the three.js depth against MuJoCo's where both
show the same body (a wall's face should agree within a centimetre); (2) both
laid into the band (`depth_score.band`, out to `MAX_RANGE_M`) and compared
bearing by bearing: a view whose two bands disagree on more than
`MISMATCH_SHARE` of its bearings is MISMATCHED -- the site draws something
there that is not MuJoCo's geometry (the map is laid from MuJoCo's) -- and is
set apart; (3) the FAIRNESS count: the share of the picture showing objects
of the agreed kinds (`AGREED`, Ben's rule: furniture, a picture frame, a door
or doorway, a step, the fence, the station, a tag; the foot of a wall alone
does not count), fair at `FAIR_SHARE` or more. Doorways are gaps, not meshes:
a pixel whose ray passes through a doorway's opening (`depth_spike.doorways`)
before it meets a surface shows that doorway, and counts where that surface
stands 15 cm or more over the floor (`doorway_counted`). Writes
ROOT/check.json and each view's bands into ROOT/bands/<pose>.npz.

`--sheets ROOT`: the contact sheets (ROOT/figures/): each view with its count
and its verdict.
"""

import argparse
import gzip
import json
import math
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import depth_score as ds  # noqa: E402
from depth_spike import from_mm  # noqa: E402

#: The band is laid out to here, m: the 6-10 m bin needs it past the LIDAR's
#: 8 m (`depth_score.MAX_RANGE`, stage 1's).
MAX_RANGE_M = 10.0
#: The distance bins the band is scored in, m (the first is the bars').
BINS_M = ((0.0, 3.0), (3.0, 6.0), (6.0, 10.0))
#: Ben's rule (2026-12-14, the plan 2026-12-19): a view is fair when objects
#: of these kinds cover at least `FAIR_SHARE` of it.
AGREED = ("furniture", "frame", "door", "doorway", "step", "fence", "station", "tag")
FAIR_SHARE = 0.01
#: Ben's correction (2026-12-21), round 2's headline count: only kinds whose
#: size a model could know count. A framed picture comes in any size, and the
#: station and its tags are ours alone; `AGREED`'s count is reported beside it.
AGREED_SIZED = ("furniture", "door", "doorway", "step", "fence")
#: A bearing disagrees when one band has a surface within `MAX_RANGE_M` and
#: the other none, or both one more than `DISAGREE_M` apart (the bars' 10
#: cm); a view is mismatched when more than `MISMATCH_SHARE` of the bearings
#: either band reads disagree.
DISAGREE_M, MISMATCH_SHARE = 0.10, 0.10
#: A wall's face agrees when within this, m (the plan's centimetre).
WALL_AGREE_M = 0.01
#: A doorway nearer the camera than this, m, is being walked through, not seen.
DOOR_NEAR_M = 0.3
W, H = 1280, 720

FURNITURE_HINTS = {"couch", "bed", "table", "dining_table", "chair", "shelf", "counter", "whiteboard", "cage"}
FLOOR_HINTS = {"floor", "ground", "sidewalk", "street", "floor_plate"}
PROP_TOPS = {"cube", "cube_mat", "garden_light", "lab_bowl", "lab_wheel", "lab_hide", "bin", "can", "candle",
             "cup", "fork", "frame", "napkin", "place_card", "plate", "plate_2", "tray", "shelf_labels"}
KINDS = ("nothing", "wall", "wall_foot", "floor", "horizon", "furniture", "frame", "door", "step", "fence",
         "station", "tag", "sign", "prop", "plant", "robot", "other")
TAG = re.compile(r"tag\d+")


def kind_of(e: dict) -> str:
  """A mesh's kind, off the eye's label table (`labels.json`: its mesh,
  its top-level group -- the body -- and the body's hint)."""
  top, mesh, hint = e["top"] or "", e["mesh"] or "", e.get("hint")
  if e.get("robot"):
    return "robot"
  if e.get("picture"):
    return "frame"
  if TAG.search(mesh) or TAG.search(top):
    return "tag"
  if hint == "wall":
    return "wall_foot" if "baseboard" in mesh else "wall"
  if hint in FLOOR_HINTS or top == "world":
    return "floor"
  if hint == "fence":
    return "fence"
  if hint == "stairs":
    return "step"
  if hint in FURNITURE_HINTS or top.startswith(("ink:", "chest", "drawer")) \
     or top in {"store_counter", "stock_cart", "cube_board"}:
    return "furniture"
  if hint in {"plant", "tree"}:
    return "plant"
  if hint == "mouse" or top in PROP_TOPS or top.startswith(("block_", "mass_")):
    return "prop"
  if top == "horizon":
    return "horizon"
  if top.startswith("station"):
    return "station"
  if top.startswith("door"):
    return "door"
  if top.endswith("_sign"):
    return "sign"
  return "other"


def kind_table(labels: list[dict]) -> tuple[np.ndarray, list[str]]:
  """Each label id's kind code (`KINDS`' index; 0 nothing drawn), and the
  tops no rule classified."""
  out = np.zeros(max(e["id"] for e in labels) + 1, dtype=np.uint8)
  other = []
  for e in labels:
    k = kind_of(e)
    out[e["id"]] = KINDS.index(k)
    if k == "other":
      other.append(e["top"])
  return out, sorted(set(other))


def load_u16(path: pathlib.Path) -> np.ndarray:
  return np.frombuffer(gzip.decompress(path.read_bytes()), dtype=np.uint16).reshape(H, W)


def doorway_mask(cam: dict, K: dict, depth: np.ndarray, doorways: list[dict], floor_z: float) -> np.ndarray:
  """The pixels whose ray passes through a doorway's opening before it meets
  a surface (`depth`, axial m, NaN none), at the depth's own size."""
  h, w = depth.shape
  xu, yv = ds.rays(K, w, h)
  r, up, f = (np.asarray(cam[k], dtype=float) for k in ("right", "up", "forward"))
  d = xu[..., None] * r + (-yv)[..., None] * up + f
  pos = np.asarray(cam["pos"], dtype=float)
  out = np.zeros((h, w), dtype=bool)
  for dw in doorways:
    along, across = dw["axis"], 1 - dw["axis"]
    mid = np.array([0.0, 0.0])
    mid[along], mid[across] = (dw["lo"] + dw["hi"]) / 2, dw["c"]
    if math.hypot(mid[0] - pos[0], mid[1] - pos[1]) > MAX_RANGE_M + 5:
      continue
    with np.errstate(divide="ignore", invalid="ignore"):
      t = (dw["c"] - pos[across]) / d[..., across]
    pa = pos[along] + t * d[..., along]
    pz = pos[2] + t * d[..., 2]
    hit = ((t > DOOR_NEAR_M) & (pa >= dw["lo"]) & (pa <= dw["hi"]) & (pz >= floor_z) & (pz <= floor_z + dw["top"])
           & (~np.isfinite(depth) | (t <= depth + 0.05)))
    out |= hit
  return out


def doorway_counted(cam: dict, K: dict, depth: np.ndarray, doorways: list[dict], floor_z: float) -> np.ndarray:
  """The doorway pixels the fairness count stands on: seen through an opening
  (`doorway_mask`) and on a surface standing `depth_score.BAND_M[0]` or more
  over the floor, what the band can read there. Ben's call (2026-12-20):
  counted by every pixel seen through an opening, the colour camera (40 deg
  down) counted the floor past a threshold, 201 of its 396 fair views."""
  pts = ds.world_points(depth, cam, K)
  with np.errstate(invalid="ignore"):
    stands = np.isfinite(depth) & (pts[..., 2] - floor_z >= ds.BAND_M[0])
  return doorway_mask(cam, K, depth, doorways, floor_z) & stands


def counted_masks(kind: np.ndarray, door: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """The pixels each fairness count stands on, (`AGREED`'s, `AGREED_SIZED`'s):
  a pixel of the count's kinds, or a doorway seen through (`doorway_counted`)
  whatever it shows there -- each pixel once, so a picture seen through a
  doorway counts as the doorway."""
  plan = np.isin(kind, [KINDS.index(k) for k in AGREED if k != "doorway"])
  sized = np.isin(kind, [KINDS.index(k) for k in AGREED_SIZED if k != "doorway"])
  return plan | door, sized | door


def band_disagree(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
  """Two bands (NaN no surface): the bearings either reads within
  `MAX_RANGE_M`, and how many of those disagree."""
  fa, fb = np.isfinite(a), np.isfinite(b)
  either = fa | fb
  both = fa & fb
  dis = (fa ^ fb) | (both & (np.abs(np.where(both, a - b, 0.0)) > DISAGREE_M))
  return int(either.sum()), int((dis & either).sum())


def origin_of(p: dict, npz) -> np.ndarray:
  """The band's origin: the LIDAR's place, levelled, as the robot lays its
  scan from it (`Scan.origin`, forward and left of the pelvis)."""
  yaw = p["yaw"]
  px, py = p["pelvis"][:2]
  ox, oy = np.asarray(npz["lidar_origin"], dtype=float)
  return np.array([px + math.cos(yaw) * ox - math.sin(yaw) * oy, py + math.sin(yaw) * ox + math.cos(yaw) * oy])


#: Round 2's proposed refinement of the fairness count (for Ben, 2026-12-21):
#: when one flat surface -- within `FLAT_TOL_M` of a plane -- holds
#: `FLAT_SHARE` of the pixels a view's depth measured, only the counted
#: pixels measured OFF that surface count: a counted thing that IS the
#: surface filling the view shows no edge to judge its size by. Found on
#: LILocBench, whose side cameras pass corridor walls at 0.3-1 m and whose
#: labeller calls such a wall a door (80-100 % of the picture). Counting a
#: view out whenever one surface fills it would also have set apart 55 of the
#: batch's fair views, a floor with a chair's corner on it.
FLAT_TOL_M, FLAT_SHARE, FLAT_TRIES, FLAT_SAMPLE = 0.03, 0.95, 200, 20000


def _camera_points(depth: np.ndarray, K: dict):
  h, w = depth.shape
  xu, yv = ds.rays(K, w, h)
  ok = np.isfinite(depth) & (depth > 0)
  return np.stack([xu * depth, yv * depth, depth], axis=-1), ok


def flat_plane(depth: np.ndarray, K: dict, rng: np.random.Generator):
  """A picture's largest flat surface by RANSAC over the camera's own points:
  (the share of its measured pixels on it, a point on it, its unit normal),
  or (0, None, None) with too few measured."""
  P, ok = _camera_points(depth, K)
  pts = P[ok]
  if len(pts) < 100:
    return 0.0, None, None
  if len(pts) > FLAT_SAMPLE:
    pts = pts[rng.choice(len(pts), size=FLAT_SAMPLE, replace=False)]
  best, best_a, best_n = 0, None, None
  for _ in range(FLAT_TRIES):
    a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
    n = np.cross(b - a, c - a)
    nn = np.linalg.norm(n)
    if nn < 1e-9:
      continue
    k = int((np.abs((pts - a) @ (n / nn)) < FLAT_TOL_M).sum())
    if k > best:
      best, best_a, best_n = k, a, n / nn
  return best / len(pts), best_a, best_n


def flat_share(depth: np.ndarray, K: dict, rng: np.random.Generator) -> float:
  """The share of a picture's measured pixels on its largest flat surface."""
  return flat_plane(depth, K, rng)[0]


def counted_off_flat(depth: np.ndarray, K: dict, counted: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
  """(the largest flat surface's share of the measured pixels, the share of
  the picture the count stands on once a surface filling the view takes its
  own pixels back): with one surface holding `FLAT_SHARE`, only counted
  pixels measured off it count; else the count as it was."""
  share, a, n = flat_plane(depth, K, rng)
  if share < FLAT_SHARE:
    return share, float(counted.mean())
  P, ok = _camera_points(depth, K)
  with np.errstate(invalid="ignore"):
    off = ok & (np.abs((P - a) @ n) >= FLAT_TOL_M)
  return share, float((counted & off).mean())


def check_pose(args) -> dict:
  """One pose's views: the check, the counts, and the bands (written)."""
  root, p, camj, kinds, bodies, doorways = args
  root = pathlib.Path(root)
  npz = np.load(root / "truth" / f"{p['name']}.npz")
  origin = origin_of(p, npz)
  wall_k = KINDS.index("wall")
  rows, bands = {}, {}
  for view, cam in p["views"].items():
    name = f"{p['name']}__{view}"
    K = camj[view]
    th = load_u16(root / "eye" / "depth" / f"{name}.u16.gz")
    lab = load_u16(root / "eye" / "label" / f"{name}.u16.gz")
    mj = np.asarray(npz[f"mj_{view}"])
    seg = np.asarray(npz[f"seg_{view}"])
    zt, zm = from_mm(th), from_mm(mj)
    kind = kinds[np.minimum(lab, len(kinds) - 1)]
    kind[lab >= len(kinds)] = KINDS.index("other")
    door = doorway_counted(cam, K, zt, doorways, p["floorZ"])
    share = {k: float(np.mean(kind == i)) for i, k in enumerate(KINDS)}
    share["doorway"] = float(door.mean())
    counted, sized = counted_masks(kind, door)
    # (1) the same body in both: a wall's face within a centimetre
    lab_body = bodies["label_body"][np.minimum(lab, len(bodies["label_body"]) - 1)]
    same = (lab_body >= 0) & (lab_body == seg.astype(np.int64) - 1) & np.isfinite(zt) & np.isfinite(zm)
    wall = same & (kind == wall_k)
    dz = np.abs(zt - zm)
    # (2) both laid into the band
    bt, seen = ds.band(ds.world_points(zt, cam, K), origin, p["yaw"], p["floorZ"], max_range=MAX_RANGE_M)
    bm, _ = ds.band(ds.world_points(zm, cam, K), origin, p["yaw"], p["floorZ"], max_range=MAX_RANGE_M)
    n_either, n_dis = band_disagree(bt, bm)
    differ = np.isfinite(zt) & np.isfinite(zm) & (dz > 0.05) & (zm <= MAX_RANGE_M)
    blame = {}
    if differ.any():
      ids, counts = np.unique(lab[differ], return_counts=True)
      for i, c in zip(ids.tolist(), counts.tolist()):
        b = bodies["label_top"][i] if i < len(bodies["label_top"]) else "?"
        blame[b] = blame.get(b, 0) + c
    blame = dict(sorted(blame.items(), key=lambda kv: -kv[1])[:4])
    rows[name] = {
      "pose": p["name"], "view": view, "cam": view.split("_")[0], "facing": view.split("_")[1],
      "share": share, "counted": float(counted.mean()), "fair": bool(counted.mean() >= FAIR_SHARE),
      "countedSized": float(sized.mean()), "fairSized": bool(sized.mean() >= FAIR_SHARE),
      "same": int(same.sum()), "wall": int(wall.sum()), "wall_within": int((wall & (dz <= WALL_AGREE_M)).sum()),
      "wall_p99_m": float(np.percentile(dz[wall], 99)) if wall.any() else None,
      "differ": float(differ.mean()), "blame": {k: v / max(int(differ.sum()), 1) for k, v in blame.items()},
      "band_either": n_either, "band_disagree": n_dis,
      "mismatched": bool(n_either and n_dis > MISMATCH_SHARE * n_either),
    }
    bands[f"three_{view}"], bands[f"mj_{view}"], bands[f"seen_{view}"] = bt, bm, seen
  (root / "bands").mkdir(exist_ok=True)
  np.savez_compressed(root / "bands" / f"{p['name']}.npz", origin=origin, **bands)
  return rows


def check(root: pathlib.Path, jobs: int = 3, only: list[str] | None = None) -> dict:
  from multiprocessing import Pool
  meta = json.loads((root / "truth" / "poses.json").read_text())
  camj = json.loads((root / "camera.json").read_text())
  labels = json.loads((root / "eye" / "labels.json").read_text())
  kinds, other = kind_table(labels)
  # each label id's body, as MuJoCo's index (-1 none): the eye's top-level
  # group is the body's name
  index = {n: i for i, n in enumerate(meta["bodies"])}
  label_body = np.full(len(kinds), -1, dtype=np.int64)
  label_top = [""] * len(kinds)
  for e in labels:
    label_body[e["id"]] = index.get(e["top"], -1)
    label_top[e["id"]] = e["top"]
  bodies = {"label_body": label_body, "label_top": label_top}
  poses = [p for p in meta["poses"] if not only or p["name"] in only]
  work = [(str(root), p, camj, kinds, bodies, meta["doorways"]) for p in poses]
  rows = {}
  with Pool(jobs, maxtasksperchild=20) as pool:
    for i, r in enumerate(pool.imap(check_pose, work)):
      rows.update(r)
      if i % 20 == 0:
        print(f"{i + 1}/{len(work)} poses", flush=True)
  out = {"rule": {"agreed": AGREED, "agreedSized": AGREED_SIZED, "fairShare": FAIR_SHARE, "disagreeM": DISAGREE_M,
                  "mismatchShare": MISMATCH_SHARE, "wallAgreeM": WALL_AGREE_M, "maxRangeM": MAX_RANGE_M},
         "unclassified": other, "views": rows}
  (root / "check.json").write_text(json.dumps(out))
  summarize_check(out)
  return out


def recount_pose(args) -> dict:
  """One pose's views counted by both counts (`counted_masks`), off the
  eye's labels and depth alone: {view: (the plan's, the sized count's)}."""
  root, p, camj, kinds, doorways = args
  root = pathlib.Path(root)
  out = {}
  for view, cam in p["views"].items():
    name = f"{p['name']}__{view}"
    zt = from_mm(load_u16(root / "eye" / "depth" / f"{name}.u16.gz"))
    lab = load_u16(root / "eye" / "label" / f"{name}.u16.gz")
    kind = kinds[np.minimum(lab, len(kinds) - 1)]
    kind[lab >= len(kinds)] = KINDS.index("other")
    plan, sized = counted_masks(kind, doorway_counted(cam, camj[view], zt, doorways, p["floorZ"]))
    out[name] = (float(plan.mean()), float(sized.mean()))
  return out


def recount(root: pathlib.Path, jobs: int = 3) -> dict:
  """ROOT/check.json's views counted again by both counts, its bands left
  as they are: each gains `countedSized` and `fairSized`, and the plan's
  count must come back as it was."""
  from multiprocessing import Pool
  meta = json.loads((root / "truth" / "poses.json").read_text())
  camj = json.loads((root / "camera.json").read_text())
  kinds, _ = kind_table(json.loads((root / "eye" / "labels.json").read_text()))
  out = json.loads((root / "check.json").read_text())
  work = [(str(root), p, camj, kinds, meta["doorways"]) for p in meta["poses"]]
  with Pool(jobs, maxtasksperchild=20) as pool:
    for r in pool.imap_unordered(recount_pose, work):
      for name, (plan, sized) in r.items():
        row = out["views"][name]
        if abs(plan - row["counted"]) > 1e-12:
          raise SystemExit(f"{name}: the plan's count came back {plan}, not {row['counted']}")
        row["countedSized"], row["fairSized"] = sized, bool(sized >= FAIR_SHARE)
  out["rule"]["agreedSized"] = AGREED_SIZED
  (root / "check.json").write_text(json.dumps(out))
  summarize_check(out)
  return out


def summarize_check(out: dict) -> None:
  rows = out["views"]
  print(f"\nunclassified tops: {out['unclassified']}")
  wall = sum(r["wall"] for r in rows.values())
  within = sum(r["wall_within"] for r in rows.values())
  print(f"walls, same wall in both: {within}/{wall} pixels within {WALL_AGREE_M * 100:.0f} cm "
        f"({within / max(wall, 1):.4f})")
  for cam in ("nav", "color"):
    vs = [r for r in rows.values() if r["cam"] == cam]
    mis = [r for r in vs if r["mismatched"]]
    print(f"{cam:5s}: {len(vs)} views, mismatched {len(mis)}")
    for key, what in (("fair", "the plan's count"), ("fairSized", "the sized count")):
      if all(key in r for r in vs):
        print(f"  {what:17s}: fair {sum(r[key] for r in vs)}, fair and not mismatched "
              f"{sum(r[key] and not r['mismatched'] for r in vs)}")


# ---- the contact sheets ----------------------------------------------------

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
#: Each kind's colour where a sheet lights the counted pixels.
KIND_RGB = {"furniture": (255, 140, 0), "frame": (255, 0, 200), "door": (0, 200, 255), "doorway": (255, 230, 0),
            "step": (120, 255, 0), "fence": (160, 80, 255), "station": (255, 40, 40), "tag": (0, 255, 160),
            "sign": (200, 200, 200), "prop": (120, 120, 255), "plant": (60, 180, 60)}
SHORT = {"furniture": "furn", "frame": "frame", "door": "door", "doorway": "dway", "step": "step",
         "fence": "fence", "station": "stn", "tag": "tag"}


def _font(size):
  from PIL import ImageFont
  try:
    return ImageFont.truetype(FONT, size)
  except OSError:
    return ImageFont.load_default()


def _caption(r: dict) -> str:
  parts = sorted(((r["share"][k], SHORT[k]) for k in AGREED if r["share"].get(k, 0) >= 0.001), reverse=True)
  return " ".join(f"{n} {v * 100:.1f}" for v, n in parts[:2]) or "none"


def lit(root: pathlib.Path, name: str, p: dict, camj: dict, kinds: np.ndarray, doorways: list[dict]):
  """A view's picture with the pixels its count stands on lit by kind."""
  from PIL import Image
  view = name.split("__")[1]
  img = np.asarray(Image.open(root / "eye" / "png" / f"{name}.png").convert("RGB")).astype(float)
  lab = load_u16(root / "eye" / "label" / f"{name}.u16.gz")
  th = load_u16(root / "eye" / "depth" / f"{name}.u16.gz")
  zt = np.where((th == 0) | (th == 65535), np.nan, th / 1000.0)
  kind = kinds[np.minimum(lab, len(kinds) - 1)]
  door = doorway_counted(p["views"][view], camj[view], zt, doorways, p["floorZ"])
  for k in AGREED:
    m = door if k == "doorway" else (kind == KINDS.index(k))
    if k != "doorway":
      m = m & ~door
    img[m] = img[m] * 0.35 + np.array(KIND_RGB[k]) * 0.65
  return Image.fromarray(img.astype(np.uint8))


def differ_lit(root: pathlib.Path, name: str):
  """A view's picture with where its two drawings part lit: red where three.js
  is nearer by more than 5 cm, blue where MuJoCo is, yellow a surface in one
  and none in the other."""
  from PIL import Image
  pose, view = name.split("__")
  img = np.asarray(Image.open(root / "eye" / "png" / f"{name}.png").convert("RGB")).astype(float)
  zt = from_mm(load_u16(root / "eye" / "depth" / f"{name}.u16.gz"))
  zm = from_mm(np.load(root / "truth" / f"{pose}.npz")[f"mj_{view}"])
  dz = zt - zm
  for m, rgb in (((dz < -0.05), (255, 40, 40)), ((dz > 0.05), (40, 120, 255)),
                 (np.isfinite(zt) != np.isfinite(zm), (255, 230, 0))):
    img[m] = img[m] * 0.3 + np.array(rgb) * 0.7
  return Image.fromarray(img.astype(np.uint8))


def _fit(draw, text: str, font, width: int) -> str:
  """The caption cut to its tile, so a long one never runs into the next."""
  if draw.textlength(text, font=font) <= width:
    return text
  while text and draw.textlength(text + "…", font=font) > width:
    text = text[:-1]
  return text + "…"


def _body(name: str) -> str:
  return name.removeprefix("furniture_").replace("_ground", " ground")


def sheet(items: list[tuple], path: pathlib.Path, cols: int, tw: int, title: str, aspect: float = 9 / 16) -> None:
  """A grid of thumbnails: items are (PIL image, caption, border RGB), each
  `aspect` as tall as it is wide."""
  from PIL import Image, ImageDraw
  th = int(round(tw * aspect))
  cap = max(12, tw // 14)
  cell_w, cell_h = tw + 6, th + 6 + 2 * cap + 4
  rows = max(1, math.ceil(len(items) / cols))
  out = Image.new("RGB", (cols * cell_w, 40 + rows * cell_h), (24, 24, 24))
  draw = ImageDraw.Draw(out)
  draw.text((8, 8), title, fill=(255, 255, 255), font=_font(22))
  f = _font(cap)
  for i, (img, caption, border) in enumerate(items):
    x, y = (i % cols) * cell_w, 40 + (i // cols) * cell_h
    draw.rectangle([x, y, x + tw + 5, y + th + 5], fill=border)
    out.paste(img.resize((tw, th)), (x + 3, y + 3))
    for j, line in enumerate(caption.split("\n")[:2]):
      draw.text((x + 3, y + th + 6 + j * cap), _fit(draw, line, f, tw), fill=(230, 230, 230), font=f)
  out.save(path)
  print(f"wrote {path} ({len(items)} views, {out.size[0]}x{out.size[1]})")


GREEN, RED, ORANGE, GREY = (40, 200, 60), (220, 40, 40), (255, 150, 0), (90, 90, 90)


def sheets(root: pathlib.Path) -> None:
  from PIL import Image
  meta = json.loads((root / "truth" / "poses.json").read_text())
  camj = json.loads((root / "camera.json").read_text())
  chk = json.loads((root / "check.json").read_text())["views"]
  labels = json.loads((root / "eye" / "labels.json").read_text())
  kinds, _ = kind_table(labels)
  poses = {p["name"]: p for p in meta["poses"]}
  figs = root / "figures"
  figs.mkdir(exist_ok=True)

  def border(r):
    return ORANGE if r["mismatched"] else (GREEN if r["fair"] else RED)

  def thumb(name, size=320):
    return Image.open(root / "eye" / "png" / f"{name}.png").convert("RGB").resize((size, size * 9 // 16))

  # every view, a sheet a flight and camera: each pose's three facings as the
  # robot sees them, left to right
  for f in meta["flights"]:
    for cam in CAMERAS_:
      items = []
      for p in meta["poses"]:
        if p["flight"] != f["name"]:
          continue
        for facing in ("left", "ahead", "right"):
          name = f"{p['name']}__{cam}_{facing}"
          r = chk[name]
          items.append((thumb(name, 240), f"{p['name'][-3:]} {facing[0]} {r['counted'] * 100:.1f}%\n{_caption(r)}",
                        border(r)))
      fair = sum(1 for it in items if it[2] == GREEN)
      sheet(items, figs / f"sheet_{f['name']}_{cam}.png", 12, 240,
            f"{f['name']} {cam}: {len(items)} views (left, ahead, right a pose); green fair {fair}, "
            f"red unfair, orange mismatched (set apart); % = share of the picture the count stands on")
  # the unfair views, larger
  for cam in CAMERAS_:
    names = [n for n, r in chk.items() if r["cam"] == cam and not r["fair"]]
    items = [(thumb(n), f"{n} {chk[n]['counted'] * 100:.2f}%\n{_caption(chk[n])}", RED) for n in names]
    if items:
      sheet(items, figs / f"unfair_{cam}.png", 6, 320, f"{cam}: the {len(items)} unfair views "
            f"(under {FAIR_SHARE * 100:.0f} % of the picture on the agreed kinds)")
  # the fair views nearest the threshold, the counted pixels lit
  for cam in CAMERAS_:
    names = sorted((n for n, r in chk.items() if r["cam"] == cam and r["fair"] and not r["mismatched"]),
                   key=lambda n: chk[n]["counted"])[:36]
    items = [(lit(root, n, poses[n.split("__")[0]], camj, kinds, meta["doorways"]).resize((320, 180)),
              f"{n} {chk[n]['counted'] * 100:.2f}%\n{_caption(chk[n])}", GREEN) for n in names]
    if items:
      sheet(items, figs / f"margin_{cam}.png", 6, 320, f"{cam}: the {len(items)} fair views nearest the "
            f"threshold, what the count stands on lit (orange furniture, magenta frame, yellow doorway, "
            f"violet fence, cyan door, green step/tag, red station)")
  # the mismatched views
  names = [n for n, r in chk.items() if r["mismatched"]]
  items = []
  for n in names:
    r = chk[n]
    blame = ", ".join(f"{_body(b)} {v * 100:.0f}%" for b, v in list(r["blame"].items())[:2])
    items.append((differ_lit(root, n).resize((320, 180)),
                  f"{n} {r['band_disagree']}/{r['band_either']}{'' if r['fair'] else ' unfair'}\n{blame}", ORANGE))
  if items:
    sheet(items, figs / "mismatched.png", 6, 320, f"the {len(items)} mismatched views (bands part on more than "
          f"{MISMATCH_SHARE * 100:.0f} % of the bearings either reads); lit where the drawings part by over 5 cm: "
          f"red three.js nearer, blue MuJoCo nearer, yellow a surface in one only")


CAMERAS_ = ("nav", "color")


# ---- placing the robot: the scan matcher on a map the LIDAR laid ---------

#: The trial (the plan): the matcher starts `START_M` and `START_DEG` off the
#: true pose, `STARTS` times round it (each its own direction, the heading's
#: error alternating in sign), and places the robot when it ends within
#: `PLACED_M` and `PLACED_DEG` of the truth.
START_M, START_DEG, STARTS = 0.20, 3.0, 8
PLACED_M, PLACED_DEG = 0.05, 1.0


def start_offsets(yaw: float, start_m: float = START_M, start_deg: float = START_DEG) -> list[tuple[float, float, float]]:
  """The starts' offsets from the true pose (world dx, dy, dtheta): one
  every 360/`STARTS` deg round it, from the robot's own heading."""
  out = []
  for k in range(STARTS):
    a = yaw + 2 * math.pi * k / STARTS
    out.append((start_m * math.cos(a), start_m * math.sin(a), (1 if k % 2 == 0 else -1) * math.radians(start_deg)))
  return out


def load_map(root: pathlib.Path):
  """The map the matcher is scored against: every flight row's LIDAR band
  laid at its true pose (`depth_spike.py --path`'s map_scans.npz), as the
  robot lays its own (`Navigator._scan_step`)."""
  from pluggybot.home.world import GRID_BOUNDS
  from pluggybot.mapping.occupancy_grid import GRAZE_M, OccupancyGrid
  from pluggybot.navigator import GRID_M
  from pluggybot.perception.lidar import MAX_RANGE
  ms = np.load(root / "truth" / "map_scans.npz")
  gx0, gy0, gx1, gy1 = GRID_BOUNDS
  grid = OccupancyGrid(x_min=gx0, y_min=gy0, x_max=gx1, y_max=gy1, resolution=GRID_M)
  ends = np.cumsum(ms["count"])
  for i, end in enumerate(ends):
    sl = slice(end - ms["count"][i], end)
    grid.update(tuple(ms["pose"][i]), ms["angles"][sl], ms["ranges"][sl], MAX_RANGE,
                origin=tuple(ms["origin"][i]), free_from=ms["free_from"][sl], graze_m=GRAZE_M)
  return grid


def place(grid, truth: tuple[float, float, float], angles, ranges, origin) -> list[dict]:
  """One scan placed from every start, a fresh matcher each (its doubt and
  its lost run are state): each trial's verdict and how far it ended."""
  from pluggybot.mapping.scan_match import ScanMatcher
  from pluggybot.perception.lidar import MAX_RANGE
  x, y, th = truth
  out = []
  for dx, dy, dth in start_offsets(th):
    m = ScanMatcher(grid, origin=tuple(origin), max_range=MAX_RANGE)
    r = m.match((x + dx, y + dy, th + dth), np.asarray(angles, dtype=float), np.asarray(ranges, dtype=float),
                tuple(origin))
    off_m = math.hypot(r.pose[0] - x, r.pose[1] - y)
    off_deg = abs(math.degrees((r.pose[2] - th + math.pi) % (2 * math.pi) - math.pi))
    out.append({"why": r.why, "accepted": bool(r.accepted), "offM": off_m, "offDeg": off_deg,
                "placed": bool(r.accepted and off_m <= PLACED_M and off_deg <= PLACED_DEG)})
  return out


#: Round 2's practical placing measure (#816's plan, Ben's OK 2026-12-21):
#: each trial starts `LOOSE_START_M` and `LOOSE_START_DEG` off, takes the
#: matcher's own search (within `SEARCH_M` and `SEARCH_RAD` of the start,
#: the place with the most of the band on mapped walls) refined by its fit,
#: WITHOUT its acceptance bar (`FOUND_SHARE` of the readings within
#: `INLIER_M`, a LIDAR's bar), and is BROUGHT IN within `BROUGHT_M` and
#: `BROUGHT_DEG`: close enough to walk a 1.0 m door with a 0.54 m body. It
#: MOVED OFF when it ends further from the truth than it began, in distance
#: or in heading. Started inside its tolerance, it would count a matcher that
#: never moved (the batch's accepted trials ended where they began).
LOOSE_START_M, LOOSE_START_DEG = 0.40, 5.0
BROUGHT_M, BROUGHT_DEG = 0.15, 3.0


def place_loose(grid, truth: tuple[float, float, float], angles, ranges, origin) -> list[dict]:
  """One scan brought in from every loose start, a fresh matcher each:
  where it ended, whether it was brought in or moved off, and whether the
  matcher as served would have taken it (`accepted`)."""
  from pluggybot.mapping.scan_match import MIN_INLIERS, ScanMatcher
  from pluggybot.perception.lidar import MAX_RANGE
  x, y, th = truth
  out = []
  for dx, dy, dth in start_offsets(th, LOOSE_START_M, LOOSE_START_DEG):
    m = ScanMatcher(grid, origin=tuple(origin), max_range=MAX_RANGE)
    start = (x + dx, y + dy, th + dth)
    m.refresh(start[0], start[1])
    pts = m.points(np.asarray(angles, dtype=float), np.asarray(ranges, dtype=float), tuple(origin))
    end, accepted = start, False
    if m.field is not None and len(pts) >= MIN_INLIERS:
      found = m._search(start, pts)
      fit = m._fit(start if found is None else found, pts)
      end = fit[0]
      accepted = m._judge(start, pts, fit, found=True)[1] == "found"
    off_m = math.hypot(end[0] - x, end[1] - y)
    off_deg = abs(math.degrees((end[2] - th + math.pi) % (2 * math.pi) - math.pi))
    out.append({"points": int(len(pts)), "offM": off_m, "offDeg": off_deg, "accepted": bool(accepted),
                "broughtIn": bool(off_m <= BROUGHT_M and off_deg <= BROUGHT_DEG),
                "movedOff": bool(off_m > LOOSE_START_M + 1e-9 or off_deg > LOOSE_START_DEG + 1e-9)})
  return out


def loose_summary(trials: list[dict], truth: list[dict]) -> dict:
  """The loose measure over `trials` beside the true depth's own trials on the
  same poses: brought in, moved off and accepted, and the plan's pass --
  brought in at 90 % of the true depth's rate or more, and moved off no more
  often than it."""
  n, tn = len(trials), len(truth)
  inn, off = sum(t["broughtIn"] for t in trials), sum(t["movedOff"] for t in trials)
  t_in, t_off = sum(t["broughtIn"] for t in truth), sum(t["movedOff"] for t in truth)
  rate = inn / n if n else float("nan")
  t_rate = t_in / tn if tn else float("nan")
  ok = bool(n and t_in and rate >= 0.9 * t_rate and off / n <= t_off / tn)
  return {"broughtIn": inn, "trials": n, "movedOff": off, "accepted": sum(t["accepted"] for t in trials),
          "rate": rate, "ofTruth": rate / t_rate if t_in else float("nan"), "pass": ok}


def bin_angles() -> np.ndarray:
  """Each band bearing's own angle, rad (`depth_score.bins_of`' centres)."""
  return -math.pi + np.arange(ds.BEARINGS) * (2 * math.pi / ds.BEARINGS)


def lidar_check(root: pathlib.Path) -> dict:
  """The LIDAR's own band placed from every start at every pose: what the
  setup gives the sensor the map was laid by."""
  meta = json.loads((root / "truth" / "poses.json").read_text())
  grid = load_map(root)
  rows = {}
  for p in meta["poses"]:
    npz = np.load(root / "truth" / f"{p['name']}.npz")
    truth = (p["pelvis"][0], p["pelvis"][1], p["yaw"])
    rows[p["name"]] = place(grid, truth, npz["lidar_angles"], npz["lidar_ranges"], npz["lidar_origin"])
  trials = [t for r in rows.values() for t in r]
  placed = sum(t["placed"] for t in trials)
  whys = {}
  for t in trials:
    whys[t["why"]] = whys.get(t["why"], 0) + 1
  print(f"LIDAR band, {len(rows)} poses x {STARTS} starts: placed {placed}/{len(trials)} "
        f"({placed / max(len(trials), 1):.3f}); verdicts {whys}")
  off = np.array([t["offM"] for t in trials if t["accepted"]])
  if len(off):
    print(f"  accepted: median {np.median(off) * 100:.1f} cm, p90 {np.percentile(off, 90) * 100:.1f} cm off")
  (root / "lidar_check.json").write_text(json.dumps(rows))
  return rows


# ---- the scores: the band by distance, and placing the robot -------------

#: How each output is made metric: a metric model as it comes (`raw`) and
#: scaled from the floor (`+floor`), a relative one from the floor alone
#: (`depth_score.floor_fit`'s kinds); `alsoFit` adds a fit of another kind.
FITS = {"metric": [("raw", None), ("+floor", "depth")], "rel_depth": [("+floor", "depth")],
        "inv_depth": [("+floor", "inv_depth")], "affine_depth": [("+floor", "affine_depth")]}


def variants(info: dict) -> list[tuple[str, str | None]]:
  out = list(FITS[info.get("kind", "metric")])
  for k in info.get("alsoFit", []):
    out.append((f"+floor_{k.split('_')[0]}", k))
  return out


def compare_bins(model: np.ndarray, truth: np.ndarray, seen: np.ndarray) -> list[dict]:
  """A band against the truth's, per distance bin (`BINS_M`): the bearings
  the truth has a surface on in the bin, how many the model reads, its
  errors there, and phantoms -- bearings seen with no surface in the truth
  out to the bin's far edge, where the model reads one in the bin."""
  out = []
  fm, ft = np.isfinite(model), np.isfinite(truth)
  for lo, hi in BINS_M:
    view = ft & (truth > lo) & (truth <= hi)
    have = view & fm
    quiet = seen & ~(ft & (truth <= hi + ds.NEAR_WINDOW_M))
    phantom = quiet & fm & (model > lo) & (model <= hi)
    out.append({"n": int(view.sum()), "have": int(have.sum()),
                "err": np.abs(model[have] - truth[have]).round(4).tolist(),
                "phantom": int(phantom.sum()), "quiet": int(quiet.sum())})
  return out


def join(bands: list[np.ndarray]) -> np.ndarray:
  """Facings' bands, one robot frame, joined: per bearing the median of
  those that read it (round 2's `_look_whole`)."""
  if not bands:
    return np.full(ds.BEARINGS, np.nan)
  stack = np.stack(bands)
  with np.errstate(all="ignore"):
    import warnings
    with warnings.catch_warnings():
      warnings.simplefilter("ignore", RuntimeWarning)
      return np.nanmedian(stack, axis=0)


def eligible(chk: dict, pose: str, cam: str, fair_key: str = "fair") -> list[str]:
  """A pose's facings of one camera that are fair (by `fair_key`: the plan's
  count, or `fairSized`) and not mismatched."""
  return [f for f in ("left", "ahead", "right")
          if chk[f"{pose}__{cam}_{f}"][fair_key] and not chk[f"{pose}__{cam}_{f}"]["mismatched"]]


def model_bands(root: pathlib.Path, p: dict, camj: dict, models: dict, cached=None) -> dict:
  """Every model variant's band in each of a pose's views, {(key, view):
  band}: from `cached` (`--bands`' ROOT/model_bands/<pose>.npz) where it holds
  the key, else from the model's depth -- the band needs the depth, the score
  only the band, so a pod that holds the depth lays the bands (#816: its
  1.7 GB of depth crawled home at 0.3 MB/s)."""
  origin = np.load(root / "bands" / f"{p['name']}.npz")["origin"]
  out = {}
  for model, (mdir, info) in models.items():
    for var, fit in variants(info):
      key = f"{model}{'' if var == 'raw' else var}"
      for view, cam in p["views"].items():
        if cached is not None and f"{key}|{view}" in cached:
          out[key, view] = np.asarray(cached[f"{key}|{view}"], dtype=float)
          continue
        f = pathlib.Path(mdir) / f"{p['name']}__{view}.npz"
        if not f.exists():
          continue
        pred = np.asarray(np.load(f)["depth"], dtype=np.float32).astype(float)
        K = camj[view]
        if fit:
          zf = ds.floor_depth(cam, K, W, H, p["floorZ"])
          pred = ds.floor_fit(pred, zf, fit, ds.fit_rng(model + var, view, p["name"]))
          if pred is None:
            pred = np.full((H, W), np.nan)
        out[key, view], _ = ds.band(ds.world_points(pred, cam, K), origin, p["yaw"], p["floorZ"],
                                    max_range=MAX_RANGE_M)
  return out


def bands_pose(args) -> str:
  """One pose's model bands, laid from the depth and written."""
  root, p, camj, models = args
  root = pathlib.Path(root)
  b = model_bands(root, p, camj, models)
  (root / "model_bands").mkdir(exist_ok=True)
  tmp = root / "model_bands" / f"{p['name']}.tmp.npz"
  np.savez_compressed(tmp, **{f"{k}|{v}": a for (k, v), a in b.items()})
  tmp.rename(root / "model_bands" / f"{p['name']}.npz")
  return p["name"]


def read_models(pred_root: pathlib.Path) -> dict:
  """{model: (its directory, its kind.json)}: one directory a model."""
  models = {}
  for d in sorted(pred_root.iterdir()) if pred_root.exists() else []:
    if d.is_dir() and (d / "kind.json").exists():
      models[d.name] = (str(d), json.loads((d / "kind.json").read_text()))
  return models


def bands(root: pathlib.Path, pred_root: pathlib.Path, jobs: int = 3, only: list[str] | None = None) -> None:
  """Every model's bands, ROOT/model_bands/<pose>.npz: numpy alone, so it runs
  where the depth is."""
  from multiprocessing import Pool
  meta = json.loads((root / "truth" / "poses.json").read_text())
  camj = json.loads((root / "camera.json").read_text())
  models = read_models(pred_root)
  work = [(str(root), p, camj, models) for p in meta["poses"] if not only or p["name"] in only]
  with Pool(jobs, maxtasksperchild=20) as pool:
    for i, _ in enumerate(pool.imap_unordered(bands_pose, work)):
      if i % 20 == 0:
        print(f"{i + 1}/{len(work)} poses", flush=True)


def score_pose(args) -> dict:
  """One pose: every model variant's band a view (`model_bands`), compared
  by bin, and each camera's joined view placed."""
  root, p, camj, chk, models, fair_key = args
  root = pathlib.Path(root)
  npz = np.load(root / "truth" / f"{p['name']}.npz")
  tb = np.load(root / "bands" / f"{p['name']}.npz")
  origin = tb["origin"]
  lidar_origin = tuple(np.asarray(npz["lidar_origin"], dtype=float))
  truth_pose = (p["pelvis"][0], p["pelvis"][1], p["yaw"])
  grid = _GRID[0]
  out = {"bins": {}, "place": {}}
  cache = root / "model_bands" / f"{p['name']}.npz"
  bands = model_bands(root, p, camj, models, np.load(cache) if cache.exists() else None)
  for (key, view), b in bands.items():
    out["bins"][f"{key}|{p['name']}__{view}"] = compare_bins(b, tb[f"three_{view}"], tb[f"seen_{view}"])
  # placing the robot: each camera's eligible facings joined, every source
  ang = bin_angles()
  for cam in CAMERAS_:
    facings = eligible(chk, p["name"], cam, fair_key)
    views = [f"{cam}_{f}" for f in facings]
    if not views:
      continue
    seen = np.zeros(ds.BEARINGS, dtype=bool)
    for v in views:
      seen |= tb[f"seen_{v}"]
    sources = {"truth": join([tb[f"three_{v}"] for v in views]),
               "mujoco": join([tb[f"mj_{v}"] for v in views])}
    for key in sorted({k for k, _ in bands}):
      if all((key, v) in bands for v in views):
        sources[key] = join([bands[key, v] for v in views])
    res, loose = {}, {}
    off = tuple(origin_offset(p, origin))
    for src, b in sources.items():
      ok = np.isfinite(b)
      res[src] = place(grid, truth_pose, ang[ok], b[ok], off)
      loose[src] = place_loose(grid, truth_pose, ang[ok], b[ok], off)
    # the LIDAR, all round and on the joined view's bearings alone
    la, lr = np.asarray(npz["lidar_angles"], dtype=float), np.asarray(npz["lidar_ranges"], dtype=float)
    on = seen[ds.bins_of(la)]
    for src, (a, r) in {"lidar": (la, lr), "lidar_in_view": (la[on], lr[on])}.items():
      res[src] = place(grid, truth_pose, a, r, lidar_origin)
      loose[src] = place_loose(grid, truth_pose, a, r, lidar_origin)
    out["place"][cam] = {"facings": facings, "trials": res, "loose": loose}
  return {p["name"]: out}


def origin_offset(p: dict, origin: np.ndarray) -> tuple[float, float]:
  """The band's origin as the matcher takes it: forward and left of the
  pelvis."""
  c, s_ = math.cos(p["yaw"]), math.sin(p["yaw"])
  dx, dy = origin[0] - p["pelvis"][0], origin[1] - p["pelvis"][1]
  return (c * dx + s_ * dy, -s_ * dx + c * dy)


_GRID: list = [None]


def _init_grid(root: str) -> None:
  _GRID[0] = load_map(pathlib.Path(root))


def score(root: pathlib.Path, pred_root: pathlib.Path, jobs: int = 3, only: list[str] | None = None,
          fair_key: str = "fair", out_name: str = "scores.json") -> dict:
  from multiprocessing import Pool
  meta = json.loads((root / "truth" / "poses.json").read_text())
  camj = json.loads((root / "camera.json").read_text())
  chk = json.loads((root / "check.json").read_text())["views"]
  models = read_models(pred_root)
  poses = [p for p in meta["poses"] if not only or p["name"] in only]
  work = [(str(root), p, camj, chk, models, fair_key) for p in poses]
  rows = {}
  with Pool(jobs, initializer=_init_grid, initargs=(str(root),), maxtasksperchild=20) as pool:
    for i, r in enumerate(pool.imap(score_pose, work)):
      rows.update(r)
      if i % 20 == 0:
        print(f"{i + 1}/{len(work)} poses", flush=True)
  out = {"models": {k: v[1] for k, v in models.items()}, "fairKey": fair_key, "poses": rows}
  (root / out_name).write_text(json.dumps(out))
  tables(out, chk, fair_key)
  return out


def pooled(rows: list[dict]) -> dict:
  n = sum(r["n"] for r in rows)
  have = sum(r["have"] for r in rows)
  err = np.concatenate([np.asarray(r["err"]) for r in rows]) if rows else np.zeros(0)
  quiet = sum(r["quiet"] for r in rows)
  return {"bearings": n, "coverage": have / n if n else float("nan"),
          "median_m": float(np.median(err)) if len(err) else float("nan"),
          "p90_m": float(np.percentile(err, 90)) if len(err) else float("nan"),
          "phantom": sum(r["phantom"] for r in rows) / quiet if quiet else float("nan")}


def tables(out: dict, chk: dict, fair_key: str = "fair") -> dict:
  """The band by distance over each camera's fair views (the first bin is
  bar 1), and how often each source places the robot (bar 2: a model at 90 %
  of the camera's true depth or more)."""
  summary = {"band": {}, "place": {}, "loose": {}}
  keys = sorted({k.split("|")[0] for r in out["poses"].values() for k in r["bins"]})
  for cam in CAMERAS_:
    pool = {n for n, r in chk.items() if r["cam"] == cam and r[fair_key] and not r["mismatched"]}
    scored = {k.split("|")[1] for r in out["poses"].values() for k in r["bins"]} & pool
    print(f"\n== {cam}: the band over {len(scored)} of its {len(pool)} fair views: coverage / median error "
          f"(cm), by distance ==")
    print(f"{'source':24s} " + " ".join(f"{f'{lo:.0f}-{hi:.0f} m':>18s}" for lo, hi in BINS_M) + "  bar 1")
    for key in keys:
      per_bin = [[] for _ in BINS_M]
      for r in out["poses"].values():
        for k, rows in r["bins"].items():
          model, name = k.split("|")
          if model == key and name in pool:
            for i, b in enumerate(rows):
              per_bin[i].append(b)
      s = [pooled(b) for b in per_bin]
      summary["band"].setdefault(cam, {})[key] = s
      ok = s[0]["coverage"] >= ds.BAR_COVERAGE and s[0]["median_m"] <= ds.BAR_ERROR_M
      print(f"{key:24s} " + " ".join(f"{x['coverage']:8.3f} / {x['median_m'] * 100:6.1f}" for x in s)
            + ("  PASS" if ok else "  fail"))
    print(f"\n== {cam}: placing the robot, eligible facings joined ==")
    counts = {}
    for r in out["poses"].values():
      pl = r["place"].get(cam)
      if not pl:
        continue
      for src, trials in pl["trials"].items():
        c = counts.setdefault(src, [0, 0])
        c[0] += sum(t["placed"] for t in trials)
        c[1] += len(trials)
    truth = counts.get("truth", [0, 1])
    t_rate = truth[0] / max(truth[1], 1)
    for src, (a, b) in sorted(counts.items(), key=lambda kv: -kv[1][0] / max(kv[1][1], 1)):
      rate = a / max(b, 1)
      rel = rate / t_rate if t_rate else float("nan")
      summary["place"].setdefault(cam, {})[src] = {"placed": a, "trials": b, "rate": rate, "ofTruth": rel}
      tag = "" if src in ("truth", "mujoco", "lidar", "lidar_in_view") else ("  PASS" if rel >= 0.9 else "  fail")
      print(f"{src:24s} {a:5d}/{b:5d} {rate:.3f}  ({rel:.2f} of the true depth's){tag}")
    lo: dict = {}
    for r in out["poses"].values():
      for src, trials in (r["place"].get(cam) or {}).get("loose", {}).items():
        lo.setdefault(src, []).extend(trials)
    if lo:
      print(f"-- {cam}, loose: started {LOOSE_START_M * 100:.0f} cm and {LOOSE_START_DEG:.0f} deg off, brought within "
            f"{BROUGHT_M * 100:.0f} cm and {BROUGHT_DEG:.0f} deg / moved off / the matcher as served took it")
      for src in sorted(lo, key=lambda k: -sum(t["broughtIn"] for t in lo[k]) / len(lo[k])):
        s = loose_summary(lo[src], lo.get("truth", []))
        summary["loose"].setdefault(cam, {})[src] = s
        tag = "" if src in ("truth", "mujoco", "lidar", "lidar_in_view") else ("  PASS" if s["pass"] else "  fail")
        print(f"{src:24s} {s['broughtIn']:5d}/{s['trials']:5d} {s['rate']:.3f}  off {s['movedOff']:4d}  "
              f"taken {s['accepted']:5d}{tag}")
  return summary


if __name__ == "__main__":
  from pluggybot.batch import watched
  watched()
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("--check", metavar="ROOT", type=pathlib.Path)
  ap.add_argument("--only", help="comma-separated pose names")
  ap.add_argument("--jobs", type=int, default=3)
  ap.add_argument("--sheets", metavar="ROOT", type=pathlib.Path, help="the contact sheets: ROOT/figures/")
  ap.add_argument("--score", metavar="ROOT", type=pathlib.Path,
                  help="score every model in --pred (default ROOT/pred): ROOT/scores.json")
  ap.add_argument("--pred", type=pathlib.Path, help="one directory a model: kind.json and <view>.npz")
  ap.add_argument("--bands", metavar="ROOT", type=pathlib.Path,
                  help="lay every model's bands from its depth (--pred, default ROOT/pred): ROOT/model_bands/, "
                       "which --score reads")
  ap.add_argument("--lidar-check", metavar="ROOT", type=pathlib.Path,
                  help="place the robot with the LIDAR's own band: the setup's sanity")
  ap.add_argument("--recount", metavar="ROOT", type=pathlib.Path,
                  help="ROOT/check.json's views counted again by both counts (adds countedSized, fairSized)")
  ap.add_argument("--count", choices=("plan", "sized"), default="plan",
                  help="--score's fair views: the plan's count (AGREED) or the sized one (AGREED_SIZED)")
  ap.add_argument("--out-name", default=None, help="--score's output file in ROOT (default scores.json, "
                  "scores_sized.json with --count sized)")
  a = ap.parse_args()
  if a.check:
    check(a.check, a.jobs, a.only.split(",") if a.only else None)
  if a.recount:
    recount(a.recount, a.jobs)
  if a.lidar_check:
    lidar_check(a.lidar_check)
  if a.sheets:
    sheets(a.sheets)
  if a.bands:
    bands(a.bands, a.pred or a.bands / "pred", a.jobs, a.only.split(",") if a.only else None)
  if a.score:
    key = "fair" if a.count == "plan" else "fairSized"
    score(a.score, a.pred or a.score / "pred", a.jobs, a.only.split(",") if a.only else None, key,
          a.out_name or ("scores.json" if a.count == "plan" else "scores_sized.json"))
