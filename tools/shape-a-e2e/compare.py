#!/usr/bin/env python3
"""Compare arm P vs R: mask IoU, clean pixel diff, box agreement, worst-page
sheets + worst-20 clean/original copies for artifact + local D2 scoring."""
import json, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import setup_env, OUT, CID

setup_env()
import cv2
import numpy as np
from app.mask_store import decode_mask_value
from app.manifest_utils import load_manifest_raw

mp = load_manifest_raw(CID["P"])
mr = load_manifest_raw(CID["R"])


def page_union(page, h, w, field="mask"):
    canvas = np.zeros((h, w), bool)
    boxes = []
    for b in page.get("boxes", []):
        if b.get("removed"):
            continue
        m = decode_mask_value(b.get(field))
        if m is None or not np.any(m):
            continue
        x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
        mb = np.asarray(m) > 127
        if mb.shape != (y2 - y1, x2 - x1):
            mb = cv2.resize(mb.astype(np.uint8), (x2 - x1, y2 - y1),
                            interpolation=cv2.INTER_NEAREST) > 0
        canvas[y1:y2, x1:x2] |= mb
        boxes.append(b)
    return canvas, boxes


def iou(a, b):
    u = int(np.count_nonzero(a | b))
    if u == 0:
        return 1.0
    return int(np.count_nonzero(a & b)) / u


rows = []
for i in range(146):
    pp, pr = mp["pages"][i], mr["pages"][i]
    h, w = int(pp["height"]), int(pp["width"])
    up, bp = page_union(pp, h, w, "mask")
    ur, br = page_union(pr, h, w, "mask")
    lp, _ = page_union(pp, h, w, "letters_mask")
    lr, _ = page_union(pr, h, w, "letters_mask")
    cp = cv2.imread(pp["clean"]) if pp.get("clean") else None
    cr = cv2.imread(pr["clean"]) if pr.get("clean") else None
    if cp is None or cr is None:
        rows.append({"page": i, "error": f"clean missing P={cp is not None} R={cr is not None}"})
        continue
    d = np.abs(cp.astype(np.int16) - cr.astype(np.int16))
    dmax = d.max(axis=2)
    gp = {(int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])) for b in bp}
    gr = {(int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])) for b in br}
    rows.append({
        "page": i,
        "mask_iou": round(iou(up, ur), 4),
        "letters_iou": round(iou(lp, lr), 4),
        "mask_px_p": int(np.count_nonzero(up)),
        "mask_px_r": int(np.count_nonzero(ur)),
        "clean_mean_absdiff": round(float(d.mean()), 4),
        "clean_pct_px_gt8": round(float((dmax > 8).mean() * 100), 4),
        "clean_pct_px_gt32": round(float((dmax > 32).mean() * 100), 4),
        "clean_max_absdiff": int(dmax.max()),
        "boxes_p": len(bp), "boxes_r": len(br),
        "boxes_exact_match": len(gp & gr),
        "boxes_only_p": sorted(gp - gr), "boxes_only_r": sorted(gr - gp),
    })
    if i % 30 == 0:
        print(i, rows[-1]["mask_iou"], rows[-1]["clean_pct_px_gt8"], flush=True)

ok = [r for r in rows if "error" not in r]
ious = np.array([r["mask_iou"] for r in ok])
summary = {
    "pages": len(ok),
    "mask_iou_min": float(ious.min()), "mask_iou_median": float(np.median(ious)),
    "mask_iou_mean": float(ious.mean()),
    "letters_iou_min": float(min(r["letters_iou"] for r in ok)),
    "letters_iou_median": float(np.median([r["letters_iou"] for r in ok])),
    "worst_mask_iou": sorted(ok, key=lambda r: r["mask_iou"])[:8],
    "worst_clean_diff": sorted(ok, key=lambda r: -r["clean_pct_px_gt8"])[:8],
    "pages_boxes_differ": [r["page"] for r in ok if r["boxes_only_p"] or r["boxes_only_r"]],
    "total_boxes_p": sum(r["boxes_p"] for r in ok),
    "total_boxes_r": sum(r["boxes_r"] for r in ok),
    "mean_absdiff_chapter": float(np.mean([r["clean_mean_absdiff"] for r in ok])),
    "pages_identical_clean": sum(1 for r in ok if r["clean_max_absdiff"] == 0),
}
json.dump({"summary": summary, "pages": rows},
          open(OUT / "results" / "compare.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k not in ("worst_mask_iou", "worst_clean_diff")}, indent=1))
print("worst IoU pages:", [(r["page"], r["mask_iou"]) for r in summary["worst_mask_iou"]])
print("worst diff pages:", [(r["page"], r["clean_pct_px_gt8"]) for r in summary["worst_clean_diff"]])

# worst-20 pages by clean diff (union with worst-5 IoU): sheets + cleans + originals
worst = []
for r in sorted(ok, key=lambda r: -r["clean_pct_px_gt8"])[:20] + summary["worst_mask_iou"][:5]:
    if r["page"] not in worst:
        worst.append(r["page"])
worst_dir = OUT / "worst"
for i in worst:
    pp, pr = mp["pages"][i], mr["pages"][i]
    orig = cv2.imread(pp["original"])
    cp = cv2.imread(pp["clean"])
    cr = cv2.imread(pr["clean"])
    d = np.abs(cp.astype(np.int16) - cr.astype(np.int16)).max(axis=2).astype(np.uint8)
    heat = cv2.applyColorMap(np.clip(d * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    up, _ = page_union(pp, orig.shape[0], orig.shape[1], "mask")
    ur, _ = page_union(pr, orig.shape[0], orig.shape[1], "mask")
    xor = (up ^ ur).astype(np.uint8) * 255
    xor3 = cv2.cvtColor(xor, cv2.COLOR_GRAY2BGR)
    xor3[xor > 0] = (0, 0, 255)
    sheet = np.hstack([orig, cp, cr, heat, xor3])
    cv2.imwrite(str(worst_dir / f"page_{i:03d}_sheet.png"), sheet)
    shutil.copy2(pp["clean"], worst_dir / f"page_{i:03d}_clean_P.png")
    shutil.copy2(pr["clean"], worst_dir / f"page_{i:03d}_clean_R.png")
    shutil.copy2(pp["original"], worst_dir / f"page_{i:03d}_orig.png")
    print("worst page", i, flush=True)

# all cleans for local D2 scoring (artifact includes them; ~146 PNGs/arm)
cleans_dir = OUT / "cleans"
cleans_dir.mkdir(exist_ok=True)
for arm, m in (("P", mp), ("R", mr)):
    for i, p in enumerate(m["pages"]):
        if p.get("clean"):
            shutil.copy2(p["clean"], cleans_dir / f"{arm}_{i:03d}.png")
json.dump({"worst_pages": worst}, open(OUT / "results" / "worst_pages.json", "w"))
print("DONE")
