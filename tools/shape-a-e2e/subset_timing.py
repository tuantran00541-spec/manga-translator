#!/usr/bin/env python3
"""Mask-only timing subset (21 pages, every 7th): production detector.text_boxes
with cached Kiuyha raw boxes, per env arm (P: POST=0, R: post on, N: RS=0).
Splits fused-post saving (R vs P) from bit-exact-kernel saving (P vs N).
Also times production PNG write of the 21 arm-P cleans under each env.
"""
import json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import setup_env, rss_mb, install_timers, install_box_cache, load_cache, ep_info, OUT, CID

setup_env()
arm = sys.argv[1]
from app.dependencies import pipeline
from app.detector import ctd_native as cn
from app.image_io import read_image, write_image
from app.manifest_utils import load_manifest_raw
from app.pipelines import resolve_pipeline_profile

print(f"arm {arm} rs={cn.enabled()} post={cn.post_enabled()} EP={ep_info()}", flush=True)
m = load_manifest_raw(CID["P"])
profile = resolve_pipeline_profile(m)
detector = pipeline.detector_for_profile(profile.detector)
cache = load_cache()
stats = install_box_cache(detector, cache)
tm = install_timers()

pages = list(range(0, 146, 7))
t0 = time.time()
per_page = []
for pi in pages:
    image = read_image(Path(m["pages"][pi]["original"]))
    t1 = time.perf_counter()
    boxes = detector.text_boxes(image)
    dt = time.perf_counter() - t1
    per_page.append({"page": pi, "boxes": len(boxes), "text_boxes_s": round(dt, 3),
                     "rss_mb": round(rss_mb(), 1)})
    print(f"p{pi} boxes={len(boxes)} {dt:.2f}s lm_cum={tm.t['letter_mask']:.2f}s", flush=True)

tmp_png = OUT / "tmpdir" / f"png_timing_{arm}.png"
t1 = time.perf_counter()
for pi in pages:
    img = read_image(Path(m["pages"][pi]["clean"]))
    write_image(tmp_png, img)
png_s = time.perf_counter() - t1

out = {"arm": arm, "pages": pages, "wall_s": round(time.time() - t0, 2),
       "timers": tm.snapshot(), "cache_stats": stats,
       "png_write_21_s": round(png_s, 3), "per_page": per_page,
       "rss_end_mb": round(rss_mb(), 1), "ep": ep_info()}
json.dump(out, open(OUT / "results" / f"subset_timing_{arm}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "per_page"}), flush=True)
