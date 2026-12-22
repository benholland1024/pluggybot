"""#816 round 2, Part D: the three.js batch's views drawn again lit -- a lamp
in each room where MuJoCo hangs one, shadows, and the soft darkening where
surfaces meet (ambient occlusion) -- with the furniture, the depth and the
labels unchanged, so the batch's truth and fairness counts carry over.

`--check ROOT LIT`: the views LIT/check drew with their depth and labels
against the batch's own (ROOT/eye): they must be the same, or the light
moved something.

`--dark ROOT LIT`: how dark each lit view draws what its fairness count
stands on (the agreed kinds and the doorways seen through), beside the
batch's unlit picture: LIT/dark.json. A kind lost in shadow is a cue the
lit trial does not hold (Ben's fairness rule).

`--sheets ROOT LIT`: the lit views beside the batch's, the darkest first.

`--score ROOT LIT --bands DIR --kinds DIR --frames FRAMES`: the lit views
scored as the batch's were, from the bands the pod laid from their depth
(`lit_root`, `score_d`): by the corrected count and the plan's, each less
the views whose counted pixels the light took, beside the batch's unlit
numbers over the same views; the third bar and the corridor with them.
"""

import argparse
import json
import pathlib
import shutil
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

#: A counted pixel the light takes under this (luminance, 0-255) from at or
#: over it unlit is lost in shadow: dark things (the fence's rails, the
#: station's box) are under it lit or not, and the light did not hide them.
SHADOW_LUMA = 30.0


def luma(img: np.ndarray) -> np.ndarray:
  """Rec. 709 luminance of an RGB picture, 0-255."""
  return img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722


def check(root: pathlib.Path, lit: pathlib.Path) -> dict:
  import depth_path as dp
  rows = {}
  for f in sorted((lit / "check" / "label").glob("*.u16.gz")):
    name = f.name[: -len(".u16.gz")]
    la, lb = dp.load_u16(f), dp.load_u16(root / "eye" / "label" / f.name)
    da = dp.load_u16(lit / "check" / "depth" / f.name)
    db = dp.load_u16(root / "eye" / "depth" / f.name)
    rows[name] = {"labelsDiffer": int((la != lb).sum()), "depthDiffer": int((da != db).sum()),
                  "depthMaxMm": int(np.abs(da.astype(int) - db.astype(int)).max())}
  same = all(r["labelsDiffer"] == 0 and r["depthDiffer"] == 0 for r in rows.values())
  print(f"{len(rows)} check views: {'depth and labels the SAME as the batch' if same else 'DIFFER'}")
  for n, r in rows.items():
    if r["labelsDiffer"] or r["depthDiffer"]:
      print(f"  {n}: {r}")
  return rows


def counted_mask(root: pathlib.Path, name: str, p: dict, camj: dict, kinds: np.ndarray, doorways: list):
  """The pixels each fairness count stands on, (the plan's, the sized
  count's): `depth_path.counted_masks`."""
  import depth_path as dp
  view = name.split("__")[1]
  lab = dp.load_u16(root / "eye" / "label" / f"{name}.u16.gz")
  zt = dp.from_mm(dp.load_u16(root / "eye" / "depth" / f"{name}.u16.gz"))
  kind = kinds[np.minimum(lab, len(kinds) - 1)]
  kind[lab >= len(kinds)] = dp.KINDS.index("other")
  door = dp.doorway_counted(p["views"][view], camj[view], zt, doorways, p["floorZ"])
  return dp.counted_masks(kind, door)


def lost_in_shadow(lit_luma: np.ndarray, unlit_luma: np.ndarray, counted: np.ndarray) -> tuple[float, float]:
  """(the share of the counted pixels the light took under `SHADOW_LUMA`,
  the share already under it unlit): a thing dark in its own colour (a
  fence's rail, the station's box) is dark lit or not, and was never lost."""
  if not counted.any():
    return 0.0, 0.0
  a, b = lit_luma[counted], unlit_luma[counted]
  return float(((a < SHADOW_LUMA) & (b >= SHADOW_LUMA)).mean()), float((b < SHADOW_LUMA).mean())


def dark(root: pathlib.Path, lit: pathlib.Path) -> dict:
  from PIL import Image
  import depth_path as dp
  meta = json.loads((root / "truth" / "poses.json").read_text())
  camj = json.loads((root / "camera.json").read_text())
  kinds, _ = dp.kind_table(json.loads((root / "eye" / "labels.json").read_text()))
  chk = json.loads((root / "check.json").read_text())["views"]
  poses = {p["name"]: p for p in meta["poses"]}
  rows = {}
  for f in sorted((lit / "eye" / "png").glob("*.png")):
    name = f.stem
    a = luma(np.asarray(Image.open(f).convert("RGB")).astype(float))
    b = luma(np.asarray(Image.open(root / "eye" / "png" / f.name).convert("RGB")).astype(float))
    m, ms = counted_mask(root, name, poses[name.split("__")[0]], camj, kinds, meta["doorways"])
    lost, dark_unlit = lost_in_shadow(a, b, m)
    lost_s, _ = lost_in_shadow(a, b, ms)
    rows[name] = {"fair": chk[name]["fair"], "counted": float(m.mean()),
                  "fairSized": chk[name]["fairSized"], "countedSized": float(ms.mean()), "countedLostSized": lost_s,
                  "stillFairSized": bool(chk[name]["fairSized"] and (ms.mean() * (1 - lost_s)) >= dp.FAIR_SHARE),
                  "lumaLit": float(a.mean()), "lumaUnlit": float(b.mean()),
                  "countedLumaLit": float(a[m].mean()) if m.any() else None,
                  "countedLumaUnlit": float(b[m].mean()) if m.any() else None,
                  "countedLost": lost, "countedDarkUnlit": dark_unlit, "stillFair": bool(chk[name]["fair"] and (m.mean() * (1 - lost)) >= dp.FAIR_SHARE)}
  (lit / "dark.json").write_text(json.dumps(rows))
  fair = [r for r in rows.values() if r["fair"]]
  print(f"{len(rows)} lit views ({len(fair)} fair in the batch): picture luminance median "
        f"{np.median([r['lumaLit'] for r in rows.values()]):.0f} lit vs "
        f"{np.median([r['lumaUnlit'] for r in rows.values()]):.0f} unlit; counted pixels median "
        f"{np.median([r['countedLumaLit'] for r in fair]):.0f} lit vs "
        f"{np.median([r['countedLumaUnlit'] for r in fair]):.0f} unlit")
  print(f"counted pixels already dark unlit (luminance under {SHADOW_LUMA:.0f}): median "
        f"{np.median([r['countedDarkUnlit'] for r in fair]) * 100:.1f} %")
  print(f"counted pixels the light took under it (lost in shadow): median "
        f"{np.median([r['countedLost'] for r in fair]) * 100:.1f} %, worst {max(r['countedLost'] for r in fair) * 100:.1f} %; "
        f"fair views no longer fair with their lost pixels taken out: {sum(not r['stillFair'] for r in fair)}")
  fair_s = [r for r in rows.values() if r["fairSized"]]
  print(f"the sized count: {len(fair_s)} fair; counted pixels the light took under it: median "
        f"{np.median([r['countedLostSized'] for r in fair_s]) * 100:.1f} %, worst "
        f"{max(r['countedLostSized'] for r in fair_s) * 100:.1f} %; no longer fair: "
        f"{sum(not r['stillFairSized'] for r in fair_s)}")
  return rows


def sheets(root: pathlib.Path, lit: pathlib.Path) -> None:
  """The lit views beside the batch's, darkest counted pixels first: each
  pair the batch's unlit picture then the lit one."""
  from PIL import Image
  import depth_path as dp
  rows = json.loads((lit / "dark.json").read_text())
  out = lit / "sheets"
  out.mkdir(exist_ok=True)
  names = sorted((n for n, r in rows.items() if r["fair"]), key=lambda n: -rows[n]["countedLost"])
  items = []
  for n in names[:24]:
    r = rows[n]
    items.append((Image.open(root / "eye" / "png" / f"{n}.png").convert("RGB"),
                  f"{n} unlit\ncounted {r['counted'] * 100:.1f}%, luma {r['countedLumaUnlit']:.0f}", dp.GREY))
    items.append((Image.open(lit / "eye" / "png" / f"{n}.png").convert("RGB"),
                  f"lit: luma {r['countedLumaLit']:.0f}, {r['countedLost'] * 100:.1f}% lost",
                  dp.GREEN if r["stillFair"] else dp.RED))
  dp.sheet(items, out / "darkest.png", 4, 400, f"Part D: the {len(items) // 2} fair views the light darkened most "
           f"(of {len(rows)} drawn); each pair unlit then lit; lost = counted pixels the light took under "
           f"luminance {SHADOW_LUMA:.0f}; red if the lost pixels would leave it under the fairness share")
  items = []
  for n in sorted(rows)[::2][:24]:
    items.append((Image.open(root / "eye" / "png" / f"{n}.png").convert("RGB"), f"{n} unlit", dp.GREY))
    items.append((Image.open(lit / "eye" / "png" / f"{n}.png").convert("RGB"), f"{n} lit", dp.GREY))
  dp.sheet(items, out / "pairs.png", 4, 400, "Part D: a spread of views, each pair the batch's unlit picture then lit")


def lit_root(root: pathlib.Path, lit: pathlib.Path, bands: pathlib.Path, kinds: pathlib.Path) -> pathlib.Path:
  """LIT/root, what `depth_path.score` reads: the batch's truth, truth
  bands and lens; its fairness (check.json) with each count less the views
  whose counted pixels the light took (dark.json: `stillFair`,
  `stillFairSized`; the unlit flags kept as `fairUnlit`, `fairSizedUnlit`);
  the pod's lit bands as its model_bands; and pred/ holding each model's
  kind.json (KINDS/<model>/, the pod's) and no depth, so a band the pod did
  not lay is missing, never laid again from the batch's unlit depth."""
  r = lit / "root"
  r.mkdir(exist_ok=True)
  for name in ("truth", "bands", "camera.json"):
    if not (r / name).exists():
      (r / name).symlink_to(root / name)
  mb = r / "model_bands"
  if mb.is_symlink():
    mb.unlink()
  mb.symlink_to(bands.resolve())
  dark = json.loads((lit / "dark.json").read_text())
  chk = json.loads((root / "check.json").read_text())
  for n, v in chk["views"].items():
    d = dark.get(n)
    v["fairUnlit"], v["fairSizedUnlit"] = v["fair"], v["fairSized"]
    v["fair"] = bool(v["fair"] and d is not None and d["stillFair"])
    v["fairSized"] = bool(v["fairSized"] and d is not None and d["stillFairSized"])
  (r / "check.json").write_text(json.dumps(chk))
  pred = r / "pred"
  if pred.exists():
    shutil.rmtree(pred)
  for k in sorted(kinds.glob("*/kind.json")):
    (pred / k.parent.name).mkdir(parents=True)
    shutil.copy(k, pred / k.parent.name / "kind.json")
  return r


def score_d(root: pathlib.Path, lit: pathlib.Path, bands: pathlib.Path, kinds: pathlib.Path,
            frames: pathlib.Path, jobs: int = 3) -> dict:
  """Part D's scores (LIT/root/scores_{sized,plan}.json, LIT/tables_d.json):
  `depth_path.score` on the lit bands by each count, then bar 1 and the
  third bar (the invented share within 3 m) lit beside the batch's unlit
  bands over the same views, and the corridor in every view facing ahead
  against the true corridors (FRAMES/corridor_truth.json)."""
  import depth_near as dn
  import depth_path as dp
  import depth_score as ds
  r = lit_root(root, lit, bands, kinds)
  chk = json.loads((r / "check.json").read_text())["views"]
  unlit = json.loads((root / "scores_sized.json").read_text())["poses"]
  out: dict = {"counts": {}}
  for fair_key, name in (("fairSized", "scores_sized.json"), ("fair", "scores_plan.json")):
    dp.score(r, r / "pred", jobs, fair_key=fair_key, out_name=name)   # afresh: a kept file would be the last bands'
    sc = json.loads((r / name).read_text())
    res = {"tables": dp.tables(sc, chk, fair_key), "band": {}}
    count = "the corrected count" if fair_key == "fairSized" else "the plan's count"
    for cam in dp.CAMERAS_:
      pool = {n for n, v in chk.items() if v["cam"] == cam and v[fair_key] and not v["mismatched"]}
      print(f"\n== Part D, {cam}, {len(pool)} fair views by {count}, less what the light took: within 3 m, "
            f"read / median cm / invented, lit | the batch's unlit over the same views ==")
      for key in sorted({k.split("|")[0] for row in sc["poses"].values() for k in row["bins"]}):
        lit_b, unlit_b = [], []
        for pn, row in sc["poses"].items():
          for k, bins in row["bins"].items():
            m, view = k.split("|")
            if m == key and view in pool:
              lit_b.append(bins[0])
              ub = unlit.get(pn, {}).get("bins", {}).get(k)
              if ub is not None:
                unlit_b.append(ub[0])
        a, b = dp.pooled(lit_b), dp.pooled(unlit_b)
        bar1 = a["coverage"] >= ds.BAR_COVERAGE and a["median_m"] <= ds.BAR_ERROR_M
        third = a["phantom"] <= dn.PHANTOM_BAR
        res["band"].setdefault(cam, {})[key] = {"lit": a, "unlit": b, "bar1": bar1, "third": third,
                                                "views": len(lit_b), "unlitViews": len(unlit_b)}
        print(f"{key:24s} {a['coverage']:6.3f} / {a['median_m'] * 100:5.1f} / {a['phantom']:6.3f}"
              f"{'  bar1' if bar1 else '      '}{'  third' if third else '       '} | "
              f"{b['coverage']:6.3f} / {b['median_m'] * 100:5.1f} / {b['phantom']:6.3f}")
    out["counts"][fair_key] = res
  truth = json.loads((frames / "corridor_truth.json").read_text())
  pairs: dict = {}
  for f in sorted(bands.glob("*.npz")):
    with np.load(f) as z:
      for k in z.files:
        if not k.endswith("|corr"):
          continue
        key, view, _ = k.split("|")
        n = f"{f.stem}__{view}"
        if n in truth:
          for tag, suffix, i in (("8", "|corr", 0), ("15", "|corr15", 1)):
            pairs.setdefault((view.split("_")[0], key, tag), []).append((truth[n][i], float(z[f"{key}|{view}{suffix}"])))
  out["corridor"] = {}
  for cam in dp.CAMERAS_:
    print(f"\n== Part D, {cam}: the corridor in every view facing ahead, lit (from 8 cm; from 15 cm) ==")
    for key in sorted({k for c, k, _ in pairs if c == cam}):
      a, b = dn.corridor_rates(pairs[cam, key, "8"]), dn.corridor_rates(pairs[cam, key, "15"])
      out["corridor"][f"{cam}|{key}"] = {"8": a, "15": b}
      print(f"{key:24s} seen {a['seenInTime']}/{a['seenViews']} invented {a['invented']}/{a['emptyViews']}   | "
            f"15 cm: seen {b['seenInTime']}/{b['seenViews']} invented {b['invented']}/{b['emptyViews']}")
  (lit / "tables_d.json").write_text(json.dumps(out))
  return out


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("--check", action="store_true")
  ap.add_argument("--dark", action="store_true")
  ap.add_argument("--sheets", action="store_true")
  ap.add_argument("--score", action="store_true", help="Part D's scores from the pod's lit bands")
  ap.add_argument("--bands", type=pathlib.Path, help="the pod's lit bands (<pose>.npz), for --score")
  ap.add_argument("--kinds", type=pathlib.Path, help="the pod's <model>/kind.json for the lit set, for --score")
  ap.add_argument("--frames", type=pathlib.Path, help="Part B's frames (corridor_truth.json), for --score")
  ap.add_argument("--jobs", type=int, default=3)
  ap.add_argument("root", type=pathlib.Path, help="the three.js batch's root")
  ap.add_argument("lit", type=pathlib.Path, help="Part D's lit pictures (eye/, check/)")
  a = ap.parse_args()
  if a.check:
    check(a.root, a.lit)
  if a.dark:
    dark(a.root, a.lit)
  if a.sheets:
    sheets(a.root, a.lit)
  if a.score:
    score_d(a.root, a.lit, a.bands, a.kinds, a.frames, a.jobs)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
