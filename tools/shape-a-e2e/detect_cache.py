#!/usr/bin/env python3
"""Detect-once: cache Kiuyha raw boxes (+low/medium_aux/braille) per page image."""
import faulthandler, json, sys, time
from pathlib import Path

faulthandler.enable()
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import setup_env, rss_mb, img_key, load_cache, save_cache, ep_info, OUT, CID

setup_env()

from app.dependencies import pipeline
from app.image_io import read_image
from app.pipelines import resolve_pipeline_profile
from app.manifest_utils import load_manifest_raw

print("EP", ep_info(), flush=True)
manifest = load_manifest_raw(CID["P"])
profile = resolve_pipeline_profile(manifest)
detector = pipeline.detector_for_profile(profile.detector)
print("detector", type(detector).__name__, "profile", profile.key, flush=True)

cache = load_cache()
t0 = time.time()
total_raw = 0
for i, page in enumerate(manifest["pages"]):
    image = read_image(Path(page["original"]))
    k = img_key(image)
    if k in cache and cache[k].get("braille") is not None:
        total_raw += len(cache[k]["raw"])
        continue
    raw = detector._raw_slice_boxes(image)
    low = [list(b) for b in (getattr(detector._low_cache, "value", None) or [])]
    medium = [list(b) for b in (getattr(detector._medium_aux_cache, "value", None) or set())]
    rec, _canvas = detector._braille_ui_boxes(image, raw)
    cache[k] = {"page": i, "raw": [list(b) for b in raw], "low": low,
                "medium_aux": medium, "braille": [list(b) for b in rec]}
    total_raw += len(raw)
    if i % 20 == 0 or i == 145:
        print(f"page {i} raw={len(raw)} braille={len(rec)} t={time.time()-t0:.1f}s RSS={rss_mb():.0f}MB", flush=True)
    save_cache(cache)

save_cache(cache)
print(f"DONE pages={len(manifest['pages'])} total_raw_boxes={total_raw} wall={time.time()-t0:.1f}s RSS={rss_mb():.0f}MB", flush=True)
json.dump({"total_raw_boxes": total_raw, "wall_s": time.time() - t0, "ep": ep_info()},
          open(OUT / "results" / "detect_cache_summary.json", "w"))
