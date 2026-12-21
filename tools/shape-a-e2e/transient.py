#!/usr/bin/env python3
"""Transient memory bound of letter_mask post, per arm (env-driven).

For 5 representative pages (worst-IoU + largest crops), per box:
prob = production probability(crop) untraced; then tracemalloc around the
post chain only:
  arm R: ctd_native.post(...) (Rust; tracemalloc sees only Python-side copies)
  arm P: production Python chain lines from ctd_mask.letter_mask
         (_faint_letters -> text_size -> grow -> _edge_fragments -> _plate)
Reports peak traced bytes / crop px (B/px), plus RSS-delta bound: 30 repeated
post calls on the largest crop after warmup (Rust pooled buffers are invisible
to tracemalloc; RSS growth bounds them).
"""
import json, sys, tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import setup_env, rss_mb, OUT, CID

setup_env()
import cv2
import numpy as np
from app.detector import ctd_mask as cm
from app.detector import ctd_native as cn
from app.image_io import read_image
from app.manifest_utils import load_manifest_raw

arm = sys.argv[1]
assert cn.post_enabled() == (arm == "R")

compare = json.load(open(OUT / "results" / "compare.json"))
worst_pages = [r["page"] for r in compare["summary"]["worst_mask_iou"][:3]]
m = load_manifest_raw(CID["P"])
areas = []
for i, p in enumerate(m["pages"]):
    a = max(((int(b["x2"]) - int(b["x1"])) * (int(b["y2"]) - int(b["y1"]))
             for b in p.get("boxes", []) if not b.get("removed")), default=0)
    areas.append((a, i))
areas.sort(reverse=True)
pages = sorted(set(worst_pages + [areas[0][1], areas[len(areas) // 2][1]]))[:5]
print(f"arm {arm} pages {pages}", flush=True)


def python_post(image, first, prob):
    bx1, by1, bx2, by2 = first
    h, w = image.shape[:2]
    crop = image[by1:by2, bx1:bx2]
    seed = cm._faint_letters(prob > cm.THRESHOLD, prob)
    ex1, ey1, ex2, ey2 = max(0, bx1 - cm.RING), max(0, by1 - cm.RING), min(w, bx2 + cm.RING), min(h, by2 + cm.RING)
    ring = np.ones((ey2 - ey1, ex2 - ex1), bool)
    ring[by1 - ey1:by2 - ey1, bx1 - ex1:bx2 - ex1] = False
    bg = cv2.cvtColor(image[ey1:ey2, ex1:ex2], cv2.COLOR_BGR2LAB)[ring]
    size = cm.text_size(seed, prob)
    grown = cm.grow(crop, seed, bg, int(size * cm.REACH))
    grown = cm._edge_fragments(crop, seed, grown, size, (by1 == 0, by2 == h))
    plate = cm._plate(crop, seed, grown, bg, size, (bx1 > 0, by1 > 0, bx2 < w, by2 < h))
    if plate is not None:
        grown = grown | plate
    return grown, seed


def rust_post(image, first, prob):
    return cn.post(image, first, prob, threshold=cm.THRESHOLD, ring=cm.RING,
                   reach_k=cm.REACH, outline=cm.OUTLINE, edge=cm.EDGE, chain=cm.CHAIN,
                   fringe_k=cm.FRINGE, fringe_near=cm.FRINGE_NEAR, fringe_fade=cm.FRINGE_FADE,
                   fringe_tol=cm.FRINGE_TOLERANCE, fringe_flat_share=cm.FRINGE_FLAT_SHARE,
                   fringe_ink_share=cm.FRINGE_INK_SHARE)


rows = []
largest = None
for pi in pages:
    page = m["pages"][pi]
    image = read_image(Path(page["original"]))
    h, w = image.shape[:2]
    for b in page.get("boxes", []):
        if b.get("removed") or not b.get("safe_to_inpaint"):
            continue
        x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
        pad = min(48, max(8, int((y2 - y1) * cm.PAD_SHARE)))
        first = (max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad))
        if min(first[2] - first[0], first[3] - first[1]) < 8:
            continue
        crop = image[first[1]:first[3], first[0]:first[2]]
        prob = cm.probability(crop)
        px = crop.shape[0] * crop.shape[1]
        tracemalloc.start()
        if arm == "R":
            out = rust_post(image, first, prob)
            assert out is not None
        else:
            out = python_post(image, first, prob)
        _cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append({"page": pi, "box": [x1, y1, x2, y2], "crop_px": px,
                     "peak_bytes": peak, "bpp": round(peak / px, 2)})
        if largest is None or px > largest[0]:
            largest = (px, image, first, prob)
        print(f"p{pi} box {x1},{y1},{x2},{y2} px={px} peak={peak} B/px={peak/px:.2f}", flush=True)

px, image, first, prob = largest
run = rust_post if arm == "R" else python_post
for _ in range(5):
    run(image, first, prob)
rss_before = rss_mb()
for _ in range(30):
    run(image, first, prob)
rss_after = rss_mb()

bpps = [r["bpp"] for r in rows]
out = {"arm": arm, "pages": pages, "n_boxes": len(rows),
       "bpp_median": float(np.median(bpps)), "bpp_max": float(np.max(bpps)),
       "bpp_weighted": round(sum(r["peak_bytes"] for r in rows) / sum(r["crop_px"] for r in rows), 2),
       "rss_delta_30calls_mb": round(rss_after - rss_before, 2),
       "largest_crop_px": px, "rows": rows}
json.dump(out, open(OUT / "results" / f"transient_{arm}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)
