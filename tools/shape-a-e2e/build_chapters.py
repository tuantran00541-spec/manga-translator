#!/usr/bin/env python3
"""Build per-arm chapter copies (5a11a001=P / 5a11a002=R) from data/sliced +
data/manifest_template.json into REPO/data (app runtime dirs, gitignored)."""
import json, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, DATA, CID

tmpl = json.load(open(DATA / "manifest_template.json"))
files = sorted(p.name for p in (DATA / "sliced").glob("*.png"))
assert len(files) == 146, len(files)
assert [p["file"] for p in tmpl["pages"]] == files, "template/sliced mismatch"

for arm, cid in CID.items():
    raw_dir = REPO / "data" / "raw" / cid / "sliced"
    proc_dir = REPO / "data" / "processed" / cid
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        dst = raw_dir / f
        if not dst.exists():
            shutil.copy2(DATA / "sliced" / f, dst)
    m = {k: tmpl.get(k) for k in ("comic_format", "requested_comic_format",
                                  "schema_version", "translation_target_lang", "source_url")}
    m["chapter_id"] = cid
    pages = []
    for i, p in enumerate(tmpl["pages"]):
        pages.append({
            "original": str(raw_dir / p["file"]),
            "clean": None,
            "skipped": bool(p.get("skipped", False)),
            "process_required": True,
            "preserve_regions": p.get("preserve_regions", []),
            "source_page": p.get("source_page", i),
            "slice_index": p.get("slice_index", 0),
            "width": p.get("width"),
            "height": p.get("height"),
            "stitch_core": p.get("stitch_core"),
            "source_revision": 1,
            "process_revision": 0,
            "clean_revision": 0,
            "render_revision": 0,
            "artifact_generation": 0,
            "boxes": [],
            "text_objects": [],
            "balloons": [],
            "rendered": False,
            "needs_review": False,
            "detection_state": "pending",
            "detection_issues": [],
            "unverified_regions": [],
            "deferred_regions": [],
            "residue_regions": [],
            "residue_checked": False,
            "cleanup_verified": False,
            "chapter_coverage_checked": False,
        })
    m["pages"] = pages
    m["workflow"] = {"stage": "upload", "page_index": 0}
    json.dump(m, open(proc_dir / "manifest.json", "w"), ensure_ascii=False)
    print(arm, cid, "pages", len(pages))
print("done")
