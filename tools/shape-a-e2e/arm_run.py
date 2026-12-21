#!/usr/bin/env python3
"""Run one arm segment: production process_pages over a page range, workers=1.

Usage: arm_run.py <P|R> <start> <end>   (env MANGA_CTD_RS_POST set by caller)
Appends per-page RSS/timer rows to out/results/arm_<arm>_pages.jsonl and writes
out/results/arm_<arm>_segment_<start>_<end>.json at exit.
"""
import faulthandler, json, os, sys, time
from pathlib import Path

faulthandler.enable()
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (setup_env, rss_mb, hwm_mb, ru_maxrss_mb, install_timers,
                    install_box_cache, load_cache, save_cache, ep_info, OUT, CID)

setup_env()
arm = sys.argv[1]
start, end = int(sys.argv[2]), int(sys.argv[3])
cid = CID[arm]

from app.dependencies import pipeline
from app.pipelines import resolve_pipeline_profile
from app.manifest_utils import load_manifest_raw
from app.detector import ctd_native as cn

print(f"arm={arm} cid={cid} pages {start}-{end} rs_enabled={cn.enabled()} post_enabled={cn.post_enabled()} POST_ENV={os.environ.get('MANGA_CTD_RS_POST')} RS_ENV={os.environ.get('MANGA_CTD_RS')}", flush=True)
print("EP", ep_info(), flush=True)
assert cn.enabled(), "ctd_rs must be importable/enabled for both arms"
assert cn.post_enabled() == (arm == "R"), f"post_enabled mismatch for arm {arm}"

manifest = load_manifest_raw(cid)
profile = resolve_pipeline_profile(manifest)
detector = pipeline.detector_for_profile(profile.detector)
cache = load_cache()
cache_stats = install_box_cache(detector, cache)
tm = install_timers()

rows_path = OUT / "results" / f"arm_{arm}_pages.jsonl"
rows = open(rows_path, "a")
done_pages = []
t0 = time.time()
rss0 = rss_mb()
print(f"start RSS={rss0:.0f}MB", flush=True)


def cb(idx):
    done_pages.append(idx)
    row = {"arm": arm, "page": idx, "seg": [start, end],
           "t_s": round(time.time() - t0, 2), "rss_mb": round(rss_mb(), 1),
           "hwm_mb": round(hwm_mb(), 1), "timers": tm.snapshot()}
    rows.write(json.dumps(row) + "\n")
    rows.flush()
    print(f"[{arm}] page {idx} done t={time.time()-t0:.1f}s RSS={rss_mb():.0f}MB HWM={hwm_mb():.0f}MB lm={tm.t['letter_mask']:.1f}s inpaint={tm.t['inpainter_inpaint']:.1f}s", flush=True)


indices = list(range(start, end + 1))
pipeline.process_pages(cid, indices, workers=1, progress_callback=cb)
save_cache(cache)
rows.close()

seg = {"arm": arm, "cid": cid, "start": start, "end": end,
       "wall_s": round(time.time() - t0, 2), "rss_start_mb": round(rss0, 1),
       "rss_end_mb": round(rss_mb(), 1), "hwm_mb": round(hwm_mb(), 1),
       "ru_maxrss_mb": round(ru_maxrss_mb(), 1),
       "pages_done": sorted(done_pages), "timers": tm.snapshot(),
       "cache_stats": cache_stats,
       "post_enabled": cn.post_enabled(), "rs_enabled": cn.enabled(),
       "ep": ep_info()}
json.dump(seg, open(OUT / "results" / f"arm_{arm}_segment_{start}_{end}.json", "w"), indent=1)
print(f"SEGMENT DONE {json.dumps(seg)[:600]}", flush=True)
