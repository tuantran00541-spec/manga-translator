"""Build the compact P0 eval pack shipped with the D6 rig.

Reads the P0 lock (cases.json + oracle/ core GT + slice sources) and
writes p0pack/: per-case crops at box+PAD window (img, core, oracle),
a cases subset JSON, and R29 rescue-box crops. Villainous is excluded
(no core GT in the lock; EVAL-SPEC OPEN-4) and recorded as excluded.
Run locally once; the pack is committed with the rig.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

PAD = 64
P0 = Path("/home/hatch/workspace/p0-eval-lock-20261215")
SLICE_DIRS = {
    "wudang": P0 / "data/wudang/slices",
    "ch124": P0 / "data/ch124/slices",
    "kunon": Path("/home/hatch/workspace/showcase-manga-20261214/chapter"),
    "busybody": Path("/home/hatch/workspace/showcase-hayai-20261215/chapter"),
}
RAW_DIR = P0 / "data/ctd-eval/raw"


def slice_path(case):
    s = case["series"]
    if s in SLICE_DIRS:
        return SLICE_DIRS[s] / case["slice"]
    return RAW_DIR / case["slice"]


def window(box, w, h, pad=PAD):
    x0 = max(0, box[0] - pad); y0 = max(0, box[1] - pad)
    x1 = min(w, box[2] + pad); y1 = min(h, box[3] + pad)
    return x0, y0, x1, y1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent / "p0pack"))
    ap.add_argument("--rescue29", default="/home/hatch/workspace/d6-factory-20261215/ref/rescue29.json")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    data = json.loads((P0 / "cases.json").read_text())
    kept, excluded = [], []
    img_cache = {}
    for c in data["cases"]:
        core_src = c.get("core_gt_path")
        if not core_src and c["series"] == "synthetic-tone" \
                and c.get("ctd_mask_packaged"):
            core_src = c["ctd_mask_packaged"]  # exact GT per EVAL-SPEC §4
        if c["series"] == "villainous" or not core_src:
            excluded.append({"id": c["id"], "series": c["series"],
                             "reason": "no core GT in P0 lock (OPEN-4)"})
            continue
        sp = slice_path(c)
        if not sp.exists():
            excluded.append({"id": c["id"], "series": c["series"],
                             "reason": f"slice missing: {sp}"})
            continue
        if str(sp) not in img_cache:
            img_cache[str(sp)] = np.asarray(Image.open(sp).convert("RGB"))
        img = img_cache[str(sp)]
        h, w = img.shape[:2]
        x0, y0, x1, y1 = window(c["box"], w, h)
        core = np.asarray(Image.open(P0 / core_src).convert("L"))
        if core.shape[:2] != (h, w):
            excluded.append({"id": c["id"], "series": c["series"],
                             "reason": f"core GT size {core.shape} != slice {(h, w)}"})
            continue
        Image.fromarray(img[y0:y1, x0:x1]).save(
            out / "crops" / f"{c['id']}_img.jpg", quality=92)
        Image.fromarray((core[y0:y1, x0:x1] > 0).astype(np.uint8) * 255).save(
            out / "crops" / f"{c['id']}_core.png")
        rec = {"id": c["id"], "series": c["series"], "stratum": c["stratum"],
               "subtype": c.get("subtype", ""), "box": c["box"],
               "win": [x0, y0, x1, y1],
               "img": f"crops/{c['id']}_img.jpg",
               "core": f"crops/{c['id']}_core.png", "oracle": None}
        if c.get("oracle_mask_path"):
            ora = np.asarray(Image.open(P0 / c["oracle_mask_path"]).convert("L"))
            Image.fromarray((ora[y0:y1, x0:x1] > 0).astype(np.uint8) * 255).save(
                out / "crops" / f"{c['id']}_oracle.png")
            rec["oracle"] = f"crops/{c['id']}_oracle.png"
        kept.append(rec)
    # R29 rescue boxes (ch124/wudang slices from the P0 data dirs)
    r29 = json.loads(Path(args.rescue29).read_text())["boxes"]
    r29_out = []
    for i, rb in enumerate(r29):
        d = SLICE_DIRS.get(rb["chapter"])
        sp = d / f"{rb['unit']}.png" if d else None
        if sp is None or not sp.exists():
            # wudang units in rescue29 use chapter wudang with unit like 001_46
            alt = P0 / "data/wudang/slices" / f"{rb['unit']}.png"
            sp = alt if alt.exists() else None
        if sp is None:
            r29_out.append({"idx": i, **rb, "img": None})
            continue
        img = np.asarray(Image.open(sp).convert("RGB"))
        h, w = img.shape[:2]
        x0, y0, x1, y1 = window(rb["box"], w, h)
        name = f"r29_{i:02d}_{rb['chapter']}_{rb['unit']}_img.jpg"
        Image.fromarray(img[y0:y1, x0:x1]).save(out / "crops" / name, quality=92)
        r29_out.append({"idx": i, **rb, "win": [x0, y0, x1, y1],
                        "img": f"crops/{name}"})
    # r29 boxes whose slices live only in the ctd-eval pkg (kowloon/sm)
    # keep img=None; eval_p0 resolves them from --pkg on the runner.
    pack = {"meta": {"source": "p0-eval-lock-20261215 cases.json",
                     "pad": PAD, "n_cases": len(kept),
                     "excluded": excluded},
            "cases": kept, "r29": r29_out}
    (out / "pack.json").write_text(json.dumps(pack, indent=1))
    from collections import Counter
    print("kept", len(kept), Counter(c["stratum"] for c in kept))
    print("by series", Counter(c["series"] for c in kept))
    print("excluded", len(excluded), Counter(e["series"] for e in excluded))
    print("r29 with img", sum(1 for r in r29_out if r["img"]), "/", len(r29_out))


if __name__ == "__main__":
    main()
