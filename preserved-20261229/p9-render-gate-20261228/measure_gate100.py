#!/usr/bin/env python3
"""Gate >100 slice render/clean measurement (read-only code, no translation).

Renders existing translated text_objects onto existing clean images with the
repo code at --repo (profile kwargs per comic_format, size_bands, stitch core,
protected preserve regions, source boxes -- same wiring as
app/routers/render_commit.py, minus snapshot-font resolution: styles are empty
dicts so the default font face is measured; see summary caveats).

Baseline (pre-fix, committed tip extracted so parent WIP cannot leak in):
  git -C ~/workspace/translator-project-lama-20261228/wt archive ed3d3a619 app \
      | tar -x -C /tmp/gate100-baseline/repo-ed3d3a619
  ~/workspace/manga-main/.venv/bin/python measure_gate100.py \
      --repo /tmp/gate100-baseline/repo-ed3d3a619 --label baseline-ed3d3a619

After-fix rerun (same slice/object set, parent worktree):
  ~/workspace/manga-main/.venv/bin/python measure_gate100.py \
      --repo ~/workspace/translator-project-lama-20261228/wt --label after-fix

Outputs in --out: summary-<label>.json, rows-<label>.json (per-object),
pages-<label>.json, contact-<label>.jpg (worst outliers, re-rendered crops).
Selection: every page/slice with >=1 translated object (deterministic, no
cherry-pick); --max-pages-per-chapter N stride-samples instead.
"""
import argparse, collections, copy, json, math, os, statistics, subprocess, sys, time

CHAPTERS = [
    # (format, label, chapter_id, processed_dir)
    ("manga", "manga-62826b2f", "62826b2f", "~/workspace/manga-main/data/processed/62826b2f"),
    ("manga", "manga-7e9a22e3", "7e9a22e3", "~/workspace/manga-main/data/processed/7e9a22e3"),
    ("manga", "manga-8c74c0cd", "8c74c0cd", "~/workspace/manga-main/data/processed/8c74c0cd"),
    ("manga", "manga-d04b98ab", "d04b98ab", "~/workspace/manga-main/data/processed/d04b98ab"),
    ("webtoon", "genius1", "f21d345b", "~/workspace/vm-clean-timing-20261221/wt/data/processed/f21d345b"),
    ("webtoon", "genius2", "ce2e4778", "~/workspace/vm-clean-timing-20261221/wt/data/processed/ce2e4778"),
    ("webtoon", "genius3", "7eab24c2", "~/workspace/vm-clean-timing-20261221/wt/data/processed/7eab24c2"),
    ("webtoon", "genius4", "b41a284e", "~/workspace/vm-clean-timing-20261221/wt/data/processed/b41a284e"),
    ("webtoon", "murim1", "dec558e9", "~/workspace/chaos-review-wt/data/processed/dec558e9"),
    ("webtoon", "murim2", "c84a6abe", "~/workspace/chaos-review-wt/data/processed/c84a6abe"),
    ("webtoon", "murim3", "a5dfed09", "~/workspace/chaos-review-wt/data/processed/a5dfed09"),
    ("webtoon", "murim4", "2b351178", "~/workspace/chaos-review-wt/data/processed/2b351178"),
]
SKIP_GUARDS = {"skipped_collision", "below_readable_floor", "dedup_frame", "dedup_exact",
               "invalid_geometry", "screen_sliver_skipped", "no_visible_ink",
               "placement_outside_bounds", "uncleaned_source_box", "joined_in_bubble",
               "placement_unverified", "placement_ambiguous"}


def repo_state(repo):
    try:
        head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", repo, "status", "--porcelain"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        if head:
            return {"repo": repo, "git_head": head, "dirty_files": dirty.splitlines()[:20]}
    except Exception:
        pass
    return {"repo": repo, "git_head": None, "note": "not a git checkout (e.g. git-archive extract)"}


def box_of(d):
    if not d:
        return None
    return [int(d["x1"]), int(d["y1"]), int(d["x2"]), int(d["y2"])]


def center(b):
    return [(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0] if b else None


def overlap_area(a, b):
    if not a or not b:
        return 0
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def pct(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(q * len(s)))], 2)


def bubble_mask_array(bm, shape):
    """Rasterize bubble_mask (pixel_spans exact, else 24-band rows) to bool HxW crop-local.

    Returns (mask, bbox) where mask covers bbox clipped to shape, or (None, None).
    """
    import numpy as np
    if not bm or not bm.get("bbox"):
        return None, None
    x1, y1, x2, y2 = (int(v) for v in bm["bbox"])
    H, W = shape
    cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return None, None
    mask = np.zeros((cy2 - cy1, cx2 - cx1), dtype=bool)
    spans = bm.get("pixel_spans")
    if spans:
        for a, b, runs in spans:
            ya, yb = y1 + int(a), y1 + int(b)
            ya, yb = max(cy1, ya), min(cy2, yb)
            if yb <= ya:
                continue
            for p, q in runs:
                xa, xb = max(cx1, x1 + int(p)), min(cx2, x1 + int(q))
                if xb > xa:
                    mask[ya - cy1:yb - cy1, xa - cx1:xb - cx1] = True
    elif bm.get("rows"):
        rows = bm["rows"]
        h = max(1, y2 - y1)
        for i, runs in enumerate(rows):
            ya = y1 + (i * h) // len(rows)
            yb = y1 + ((i + 1) * h) // len(rows)
            ya, yb = max(cy1, ya), min(cy2, yb)
            if yb <= ya:
                continue
            for p, q in runs or []:
                xa, xb = max(cx1, x1 + int(p)), min(cx2, x1 + int(q))
                if xb > xa:
                    mask[ya - cy1:yb - cy1, xa - cx1:xb - cx1] = True
    else:
        return None, None
    return mask, [cx1, cy1, cx2, cy2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", default="/tmp/gate100-baseline")
    ap.add_argument("--chapters", default="", help="comma labels subset")
    ap.add_argument("--max-pages-per-chapter", type=int, default=0)
    ap.add_argument("--contact", type=int, default=24)
    args = ap.parse_args()
    repo = os.path.expanduser(args.repo)
    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, repo)
    os.chdir(repo)

    import numpy as np
    import cv2
    from PIL import Image, ImageDraw
    from app.schemas import RenderRequest
    import app.render.page_renderer as pr
    from app.render.size_bands import chapter_size_bands
    from app.pipelines import resolve_pipeline_profile
    from app.region_policy import page_preserve_regions, text_object_in_preserve_region

    captured = []
    real = pr.render_text_in_box

    def spy(image, text, box, *a, **k):
        res = real(image, text, box, *a, **k)
        st = k.get("stats") or {}
        fp = st.get("raster_footprint")
        captured.append({
            "text": text, "box": list(box), "size": st.get("size"),
            "ink_box": list(st["ink_box"]) if st.get("ink_box") else None,
            "footprint": fp, "angle_deg": k.get("angle_deg") or 0.0,
            "fill": k.get("fill"), "anchor_center": st.get("anchor_center"),
            "anchor_shift_px": st.get("anchor_shift_px"),
            "frame": list(st["frame"]) if st.get("frame") else None,
        })
        return res

    pr.render_text_in_box = spy

    def render_page(manifest, page, pi, bands, profile):
        objs = []
        for o in page.get("text_objects") or []:
            o = copy.deepcopy(o)
            if (o.get("translation") or "").strip():
                o["auto_translation"] = o["translation"]
            objs.append(o)
        active = [o for o in objs if isinstance(o, dict) and not o.get("source_missing")
                  and not text_object_in_preserve_region(page, o)]
        img = Image.open(page["clean"]).convert("RGB")
        core = page.get("stitch_core") or {}
        sy1 = int(core.get("source_y1") or 0)
        cy1 = int(core["core_source_y1"]) - sy1 if "core_source_y1" in core else 0
        cy2 = int(core["core_source_y2"]) - sy1 if "core_source_y2" in core else img.height
        orig = page.get("original")
        loader = None
        if orig and os.path.exists(orig):
            def loader(orig=orig, sz=img.size):
                im = Image.open(orig).convert("RGB")
                return im if im.size == sz else None
        sb = {str(b["id"]): b for b in page.get("boxes") or []
              if isinstance(b, dict) and b.get("id")}
        verdicts = []
        before = len(captured)
        n = pr.render_text_objects(
            img, RenderRequest(chapter_id=manifest["chapter_id"], page_index=pi, translations={}),
            active, *({} for _ in range(10)), verdicts=verdicts, size_bands=bands,
            core_y1=cy1, core_y2=cy2, source_image_loader=loader,
            protected_regions=page_preserve_regions(page), source_boxes=sb,
            **profile.render_kwargs())
        return img, objs, active, verdicts, captured[before:], n

    chapters = [c for c in CHAPTERS if not args.chapters or c[1] in args.chapters.split(",")]
    rows, page_rows, pair_rows, errors = [], [], [], []
    t0 = time.time()
    for fmt, label, cid, cdir in chapters:
        cdir = os.path.expanduser(cdir)
        manifest = json.load(open(os.path.join(cdir, "manifest.json")))
        profile = resolve_pipeline_profile(manifest)
        bands = chapter_size_bands(manifest["pages"])
        cand = [pi for pi, p in enumerate(manifest["pages"])
                if p.get("clean") and os.path.exists(p["clean"])
                and any((o.get("translation") or "").strip() for o in p.get("text_objects") or [])]
        if args.max_pages_per_chapter and len(cand) > args.max_pages_per_chapter:
            step = len(cand) / args.max_pages_per_chapter
            cand = [cand[int(i * step)] for i in range(args.max_pages_per_chapter)]
        for pi in cand:
            page = manifest["pages"][pi]
            prow = {"format": fmt, "chapter": label, "cid": cid, "page": pi,
                    "clean": page["clean"], "objects": len(page.get("text_objects") or []),
                    "translated": sum(1 for o in page.get("text_objects") or []
                                      if (o.get("translation") or "").strip())}
            try:
                img, objs, active, verdicts, caps, rendered_n = render_page(
                    manifest, page, pi, bands, profile)
            except Exception as e:
                prow["error"] = repr(e)[:300]
                errors.append(prow)
                page_rows.append(prow)
                continue
            clean_img = Image.open(page["clean"]).convert("RGB")
            clean_gray = np.asarray(clean_img.convert("L")).astype(np.int16)
            H, W = clean_gray.shape
            # union of all rendered ink (dilated) for ghost exclusion
            ink_union = np.zeros((H, W), dtype=bool)
            for cap in caps:
                fp = cap.get("footprint")
                if fp:
                    (fx1, fy1, fx2, fy2), arr = fp
                    arr = np.asarray(arr, dtype=bool)
                    xa, ya = max(0, fx1), max(0, fy1)
                    xb, yb = min(W, fx1 + arr.shape[1]), min(H, fy1 + arr.shape[0])
                    if xb > xa and yb > ya:
                        ink_union[ya:yb, xa:xb] |= arr[ya - fy1:yb - fy1, xa - fx1:xb - fx1]
            ink_dil = cv2.dilate(ink_union.astype(np.uint8),
                                 np.ones((7, 7), np.uint8)).astype(bool)
            orig_gray = None
            if page.get("original") and os.path.exists(page["original"]):
                oi = Image.open(page["original"]).convert("L")
                if oi.size == (W, H):
                    orig_gray = np.asarray(oi).astype(np.int16)

            byid = {o["id"]: o for o in objs}
            active_ids = {o["id"] for o in active}
            verdict_by_id = {}
            for v in verdicts:
                verdict_by_id.setdefault(v.get("id"), []).append(v)
            prow.update(rendered=rendered_n, verdicts=len(verdicts), captures=len(caps),
                        active=len(active))
            page_rows.append(prow)

            # capture assignment: each render_text_in_box capture belongs to at
            # most one object; painted guards first, never-painted guards none
            NEVER_PAINTED = {"dedup_frame", "dedup_exact", "uncleaned_source_box",
                             "no_visible_ink", "invalid_geometry", "screen_sliver_skipped",
                             "placement_unverified", "placement_ambiguous",
                             "placement_outside_bounds", "joined_in_bubble"}
            PAINTED = {"clear", "recomposed", "stacked", "shifted", "balloon_overset",
                       "low_render_contrast"}
            def guard_prio(o):
                vs = verdict_by_id.get(o["id"]) or []
                g = vs[0].get("guard") if vs else None
                return 0 if g in PAINTED else (2 if g in NEVER_PAINTED else 1)
            assignment, used_caps = {}, set()
            for o in sorted([o for o in objs if (o.get("translation") or "").strip()],
                            key=guard_prio):
                if guard_prio(o) == 2 or o["id"] not in active_ids:
                    continue
                text = (o.get("translation") or "").strip()
                reg = box_of(o.get("region"))
                vs = verdict_by_id.get(o["id"]) or []
                v = vs[0] if vs else {}
                best, best_key = None, None
                for ci, cap in enumerate(caps):
                    if ci in used_caps or cap["text"].strip() != text or not cap.get("ink_box"):
                        continue
                    # Verdict frame/size identify the painted attempt; region
                    # overlap alone picks unpainted anchored attempts that
                    # stacked/recomposed fallbacks replaced (genius2 p72:
                    # phantom 7,422px overlap, actual page clean).
                    key = (1 if v.get("frame") and cap.get("frame") == list(v["frame"]) else 0,
                           1 if v.get("size") and cap.get("size") == v.get("size") else 0,
                           overlap_area(cap["ink_box"], reg),
                           ci)
                    if best_key is None or key > best_key:
                        best, best_key, best_ci = cap, key, ci
                if best is not None:
                    assignment[o["id"]] = best
                    used_caps.add(best_ci)
            page_obj_rows = []
            for o in objs:
                text = (o.get("translation") or "").strip()
                if not text:
                    continue
                reg, lb = box_of(o.get("region")), box_of(o.get("letter_bounds"))
                bm = o.get("bubble_mask") or {}
                vs = verdict_by_id.get(o["id"]) or []
                v = vs[0] if vs else {}
                best = assignment.get(o["id"])
                ink = best["ink_box"] if best else None
                ic, rc, lc = center(ink), center(reg), center(lb)
                bc = [bm["cx"], bm["cy"]] if bm.get("cx") is not None else center(
                    list(bm["bbox"]) if bm.get("bbox") else None)
                size = v.get("size") or (best or {}).get("size")
                cap_px = o.get("source_cap_px")
                row = {
                    "format": fmt, "chapter": label, "cid": cid, "page": pi, "id": o["id"],
                    "role": o.get("typography_role"), "container": o.get("container"),
                    "vision_kind": o.get("vision_kind"), "text": text[:100],
                    "excluded": (None if o["id"] in active_ids else
                                 ("source_missing" if o.get("source_missing") else "preserve_region")),
                    "guard": v.get("guard"), "review": bool(v.get("review")),
                    "n_verdicts": len(vs), "size": size,
                    "preferred": v.get("preferred_size"), "lines": v.get("lines"),
                    "frame": v.get("frame"), "frame_source": v.get("frame_source"),
                    "lobe": v.get("lobe"), "fallbacks": v.get("fallbacks"),
                    "spills_letter_box": bool(v.get("spills_letter_box")),
                    "mask_overflow": bool(v.get("mask_overflow")),
                    "edge_clearance": v.get("edge_clearance"),
                    "region": reg, "letter": lb, "bubble_bbox": bm.get("bbox"),
                    "bubble_kind": bm.get("kind"), "verified_balloon": bool(o.get("verified_balloon")),
                    "source_cap_px": cap_px,
                    "cap_ratio": round(0.7 * size / cap_px, 3) if size and cap_px else None,
                    "angle_deg_obj": o.get("angle_deg") or 0,
                    "angle_deg_render": (best or {}).get("angle_deg"),
                    "ink_box": ink,
                    "ink_w": ink[2] - ink[0] if ink else None,
                    "ink_h": ink[3] - ink[1] if ink else None,
                    "region_w": reg[2] - reg[0] if reg else None,
                    "region_h": reg[3] - reg[1] if reg else None,
                    "letter_w": lb[2] - lb[0] if lb else None,
                    "letter_h": lb[3] - lb[1] if lb else None,
                    "offset_letter": [round(ic[0] - lc[0], 1), round(ic[1] - lc[1], 1)] if ic and lc else None,
                    "offset_region": [round(ic[0] - rc[0], 1), round(ic[1] - rc[1], 1)] if ic and rc else None,
                    "offset_bubble": [round(ic[0] - bc[0], 1), round(ic[1] - bc[1], 1)] if ic and bc else None,
                    "anchor_shift_px": (best or {}).get("anchor_shift_px"),
                    "ink_overlap_region": overlap_area(ink, reg) if ink else None,
                }
                if ink and lb:
                    row["ink_w_ratio_letter"] = round(row["ink_w"] / max(1, row["letter_w"]), 3)
                    row["ink_h_ratio_letter"] = round(row["ink_h"] / max(1, row["letter_h"]), 3)
                if ink and reg:
                    row["overflow_region_px"] = [max(0, reg[0] - ink[0]), max(0, reg[1] - ink[1]),
                                                 max(0, ink[2] - reg[2]), max(0, ink[3] - reg[3])]
                # ink outside bubble mask + ghost in bubble interior
                mask, mbbox = bubble_mask_array(bm, (H, W)) if bm.get("kind") == "bubble" else (None, None)
                fp = (best or {}).get("footprint")
                if mask is not None and fp:
                    (fx1, fy1, fx2, fy2), arr = fp
                    arr = np.asarray(arr, dtype=bool)
                    full = np.zeros((H, W), dtype=bool)
                    xa, ya = max(0, fx1), max(0, fy1)
                    xb, yb = min(W, fx1 + arr.shape[1]), min(H, fy1 + arr.shape[0])
                    if xb > xa and yb > ya:
                        full[ya:yb, xa:xb] = arr[ya - fy1:yb - fy1, xa - fx1:xb - fx1]
                    crop = full[mbbox[1]:mbbox[3], mbbox[0]:mbbox[2]]
                    outside = int((crop & ~mask).sum()) + int(full.sum() - crop.sum())
                    row["ink_px"] = int(full.sum())
                    row["ink_outside_bubble_px"] = outside
                    row["ink_outside_bubble_frac"] = round(outside / max(1, int(full.sum())), 4)
                    row["ink_outside_region_px"] = int(full.sum()) - int(
                        full[max(0, reg[1]):reg[3], max(0, reg[0]):reg[2]].sum()) if reg else None
                if mask is not None:
                    eroded = cv2.erode(mask.astype(np.uint8),
                                       np.ones((17, 17), np.uint8)).astype(bool)
                    sub = clean_gray[mbbox[1]:mbbox[3], mbbox[0]:mbbox[2]]
                    dil = ink_dil[mbbox[1]:mbbox[3], mbbox[0]:mbbox[2]]
                    interior = eroded & ~dil
                    med = float(np.median(sub[eroded])) if eroded.any() else 255
                    ghost = interior & ((sub < 100) if med >= 100 else (sub > 180))
                    row["ghost_bubble_px"] = int(ghost.sum())
                    row["ghost_bubble_frac"] = round(float(ghost.sum()) / max(1, int(interior.sum())), 4)
                    if ghost.any():
                        ncomp, _, stats, _ = cv2.connectedComponentsWithStats(
                            ghost.astype(np.uint8), connectivity=8)
                        row["ghost_bubble_max_comp"] = int(stats[1:, cv2.CC_STAT_AREA].max()) if ncomp > 1 else 0
                    else:
                        row["ghost_bubble_max_comp"] = 0
                    if orig_gray is not None:
                        osub = orig_gray[mbbox[1]:mbbox[3], mbbox[0]:mbbox[2]]
                        src_dark = eroded & (osub < 100)
                        if src_dark.sum() > 50:
                            row["ghost_source_dark_retained_frac"] = round(
                                float((src_dark & (sub < 100) & ~dil).sum()) / float(src_dark.sum()), 4)
                elif lb:
                    xa, ya = max(0, lb[0] + 4), max(0, lb[1] + 4)
                    xb, yb = min(W, lb[2] - 4), min(H, lb[3] - 4)
                    if xb > xa and yb > ya:
                        sub = clean_gray[ya:yb, xa:xb]
                        med = float(np.median(sub))
                        ghost = ~ink_dil[ya:yb, xa:xb] & ((sub < 100) if med >= 100 else (sub > 180))
                        row["ghost_letter_px"] = int(ghost.sum())
                        row["ghost_letter_frac"] = round(float(ghost.sum()) / ghost.size, 4)
                row["_cap"] = best
                page_obj_rows.append(row)
                rows.append(row)
            # pairwise ink overlap on page (footprint pixels)
            fps = [(r, r["_cap"]["footprint"]) for r in page_obj_rows
                   if r.get("_cap") and r["_cap"].get("footprint") and r.get("ink_box")]
            for i in range(len(fps)):
                for j in range(i + 1, len(fps)):
                    ra, rb = fps[i][0], fps[j][0]
                    if overlap_area(ra["ink_box"], rb["ink_box"]) == 0:
                        continue
                    (ax1, ay1, ax2, ay2), aarr = fps[i][1]
                    (bx1, by1, bx2, by2), barr = fps[j][1]
                    aarr = np.asarray(aarr, dtype=bool); barr = np.asarray(barr, dtype=bool)
                    xa, ya = max(ax1, bx1), max(ay1, by1)
                    xb, yb = min(ax1 + aarr.shape[1], bx1 + barr.shape[1]), min(ay1 + aarr.shape[0], by1 + barr.shape[0])
                    if xb <= xa or yb <= ya:
                        continue
                    inter = int((aarr[ya - ay1:yb - ay1, xa - ax1:xb - ax1] &
                                 barr[ya - by1:yb - by1, xa - bx1:xb - bx1]).sum())
                    if inter > 0:
                        pair_rows.append({"format": fmt, "chapter": label, "page": pi,
                                          "a": ra["id"], "b": rb["id"], "ink_overlap_px": inter,
                                          "text_a": ra["text"][:40], "text_b": rb["text"][:40]})
                        for r, other in ((ra, rb), (rb, ra)):
                            if inter > r.get("max_overlap_px", 0):
                                r["max_overlap_px"] = inter
                                r["max_overlap_partner"] = other["id"]
            for r in page_obj_rows:
                r.pop("_cap", None)
        print(label, "pages", len(cand), "rows", len(rows), "elapsed", round(time.time() - t0), flush=True)

    def agg(sel):
        sized = [r for r in sel if r["size"]]
        inked = [r for r in sel if r["ink_box"]]
        rel = [r for r in inked if (r["ink_overlap_region"] or 0) > 0]
        def off(key, pool):
            v = [abs(r[key][1]) for r in pool if r[key]]
            vx = [abs(r[key][0]) for r in pool if r[key]]
            return {"n": len(v), "abs_y_median": pct(v, .5), "abs_y_p90": pct(v, .9),
                    "abs_y_max": max(v) if v else None, "abs_y_gt50": sum(x > 50 for x in v),
                    "abs_x_median": pct(vx, .5), "abs_x_p90": pct(vx, .9)}
        return {
            "objects_translated": len(sel),
            "excluded": collections.Counter(r["excluded"] for r in sel if r["excluded"]),
            "guards": collections.Counter(r["guard"] or "NO_VERDICT" for r in sel),
            "sized": len(sized), "inked": len(inked),
            "missing_verdict": sum(1 for r in sel if not r["excluded"] and not r["guard"]),
            "skipped_guard": sum(1 for r in sel if r["guard"] in SKIP_GUARDS),
            "size_median": pct([r["size"] for r in sized], .5),
            "size_p10": pct([r["size"] for r in sized], .1),
            "size_p90": pct([r["size"] for r in sized], .9),
            "ant_size_le38": sum(1 for r in sized if r["size"] <= 38),
            "cap_ratio_lt075": sum(1 for r in sel if r["cap_ratio"] is not None and r["source_cap_px"] >= 30 and r["cap_ratio"] < .75),
            "cap_ratio_gt133": sum(1 for r in sel if r["cap_ratio"] is not None and r["source_cap_px"] >= 30 and r["cap_ratio"] > 1.33),
            "phinh_ink_h_gt16_letter_h": sum(1 for r in inked if r.get("ink_h_ratio_letter", 0) > 1.6),
            "ink_w_lt07_letter_w": sum(1 for r in inked if r.get("ink_w_ratio_letter", 9) < .7),
            "ink_h_lt07_letter_h": sum(1 for r in inked if r.get("ink_h_ratio_letter", 9) < .7),
            "overflow_region_any": sum(1 for r in inked if r.get("overflow_region_px") and max(r["overflow_region_px"]) > 0),
            "overflow_region_gt20px": sum(1 for r in inked if r.get("overflow_region_px") and max(r["overflow_region_px"]) > 20),
            "ink_outside_bubble_gt0": sum(1 for r in sel if (r.get("ink_outside_bubble_px") or 0) > 0),
            "ink_outside_bubble_gt50px": sum(1 for r in sel if (r.get("ink_outside_bubble_px") or 0) > 50),
            "ink_outside_bubble_frac_gt5pct": sum(1 for r in sel if (r.get("ink_outside_bubble_frac") or 0) > .05),
            "ghost_bubble_gt200px": sum(1 for r in sel if (r.get("ghost_bubble_px") or 0) > 200),
            "ghost_bubble_maxcomp_gt100": sum(1 for r in sel if (r.get("ghost_bubble_max_comp") or 0) > 100),
            "ghost_letter_frac_gt10pct_nonbubble": sum(1 for r in sel if (r.get("ghost_letter_frac") or 0) > .10),
            "rotated_obj": sum(1 for r in sel if abs(r["angle_deg_obj"] or 0) > 0.5),
            "rotated_render": sum(1 for r in sel if abs(r["angle_deg_render"] or 0) > 0.5),
            "overlap_obj_gt0": sum(1 for r in sel if (r.get("max_overlap_px") or 0) > 0),
            "offset_letter_reliable": off("offset_letter", rel),
            "offset_region_reliable": off("offset_region", rel),
            "offset_bubble_reliable": off("offset_bubble", rel),
        }

    def top(key, n=12, reverse=True, filt=None):
        pool = [r for r in rows if r.get(key) is not None and (filt(r) if filt else True)]
        pool.sort(key=lambda r: r[key], reverse=reverse)
        return [{"chapter": r["chapter"], "page": r["page"], "id": r["id"], key: r[key],
                 "guard": r["guard"], "size": r["size"], "role": r["role"],
                 "text": r["text"][:60]} for r in pool[:n]]

    summary = {
        "label": args.label, "code_state": repo_state(repo),
        "wall_s": round(time.time() - t0, 1),
        "selection": "all pages with >=1 translated object" if not args.max_pages_per_chapter
                     else f"stride max {args.max_pages_per_chapter}/chapter",
        "caveats": [
            "styles empty dicts: snapshot-font resolution skipped, default font face measured",
            "ghost_bubble: dark(<100)/light(>180) px in bubble mask eroded 8px, rendered ink dilated 3px excluded; screentone/art inside bubble can count",
            "ghost_letter (non-bubble): art contamination expected, separate stratum",
            "cap_ratio = 0.7*size/source_cap_px (legacy scan definition)",
            "capture assigned once per object (painted guards first, never-painted guards get no ink); trial-attempt captures can still misattribute among same-text objects",
        ],
        "pages": {f: {"selected": sum(1 for p in page_rows if p["format"] == f),
                      "errors": sum(1 for p in page_rows if p["format"] == f and p.get("error"))}
                  for f in ("manga", "webtoon")},
        "by_format": {f: agg([r for r in rows if r["format"] == f]) for f in ("manga", "webtoon")},
        "by_chapter": {c[1]: agg([r for r in rows if r["chapter"] == c[1]]) for c in chapters},
        "overlap_pairs": {"n": len(pair_rows),
                          "top": sorted(pair_rows, key=lambda p: -p["ink_overlap_px"])[:12]},
        "top": {
            "ghost_bubble_px": top("ghost_bubble_px"),
            "ghost_bubble_max_comp": top("ghost_bubble_max_comp"),
            "ink_outside_bubble_px": top("ink_outside_bubble_px"),
            "ink_h_ratio_letter": top("ink_h_ratio_letter"),
            "max_overlap_px": top("max_overlap_px"),
            "ant_smallest": top("size", reverse=False, filt=lambda r: r["size"]),
        },
        "errors": errors,
    }
    # offset outliers need derived key
    for r in rows:
        r["abs_offset_letter_y"] = abs(r["offset_letter"][1]) if r["offset_letter"] else None
    summary["top"]["abs_offset_letter_y"] = top("abs_offset_letter_y")

    json.dump(summary, open(os.path.join(out, f"summary-{args.label}.json"), "w"),
              ensure_ascii=False, indent=1, default=lambda x: dict(x) if isinstance(x, collections.Counter) else str(x))
    json.dump(rows, open(os.path.join(out, f"rows-{args.label}.json"), "w"), ensure_ascii=False)
    json.dump(page_rows, open(os.path.join(out, f"pages-{args.label}.json"), "w"), ensure_ascii=False)

    # contact sheet: worst outliers re-rendered, crop around region/bubble
    if args.contact:
        picks, seen = [], set()
        ranked = []
        for key, w in (("ghost_bubble_max_comp", 1), ("ink_outside_bubble_px", 1),
                       ("abs_offset_letter_y", 20), ("max_overlap_px", 1)):
            for r in sorted([r for r in rows if r.get(key)], key=lambda r: -r[key])[:20]:
                ranked.append((r[key] / w, key, r))
        for r in sorted([r for r in rows if r["size"]], key=lambda r: r["size"])[:6]:
            ranked.append((200 - r["size"], "ant_size", r))
        for r in rows:
            if r["guard"] in SKIP_GUARDS and not r["excluded"]:
                ranked.append((150, "skipped:" + str(r["guard"]), r))
        ranked.sort(key=lambda t: -t[0])
        per_format = max(1, args.contact // 2)
        counts = collections.Counter()
        for score, why, r in ranked:
            k = (r["chapter"], r["page"], r["id"])
            if k in seen or counts[r["format"]] >= per_format:
                continue
            seen.add(k)
            counts[r["format"]] += 1
            picks.append((why, r))
            if len(picks) >= args.contact:
                break
        by_chapter = {c[1]: c for c in chapters}
        cache = {}
        tiles = []
        for why, r in picks:
            fmt, label, cid, cdir = by_chapter[r["chapter"]]
            if label not in cache:
                m = json.load(open(os.path.join(os.path.expanduser(cdir), "manifest.json")))
                cache[label] = (m, chapter_size_bands(m["pages"]), resolve_pipeline_profile(m))
            m, bands, profile = cache[label]
            page = m["pages"][r["page"]]
            try:
                img, *_ = render_page(m, page, r["page"], bands, profile)
            except Exception:
                continue
            box = r["bubble_bbox"] or r["region"] or r["ink_box"]
            if not box:
                continue
            pad = 60
            crop = img.crop((max(0, box[0] - pad), max(0, box[1] - pad),
                             min(img.width, box[2] + pad), min(img.height, box[3] + pad)))
            d = ImageDraw.Draw(crop)
            for b, col in ((r["region"], "red"), (r["letter"], "blue"), (r["ink_box"], "lime")):
                if b:
                    d.rectangle([b[0] - box[0] + pad, b[1] - box[1] + pad,
                                 b[2] - box[0] + pad, b[3] - box[1] + pad], outline=col, width=3)
            crop.thumbnail((480, 480))
            tile = Image.new("RGB", (500, 540), "white")
            tile.paste(crop, ((500 - crop.width) // 2, 55))
            td = ImageDraw.Draw(tile)
            td.text((8, 6), f"{r['chapter']} p{r['page']} {why} guard={r['guard']} size={r['size']}", fill="black")
            td.text((8, 24), r["text"][:64], fill="black")
            td.text((8, 40), "red=region blue=letter green=ink", fill="gray")
            tiles.append(tile)
        if tiles:
            cols = 4
            sheet = Image.new("RGB", (cols * 500, math.ceil(len(tiles) / cols) * 540), "white")
            for i, t in enumerate(tiles):
                sheet.paste(t, ((i % cols) * 500, (i // cols) * 540))
            sheet.save(os.path.join(out, f"contact-{args.label}.jpg"), quality=82)
            summary["contact_picks"] = [{"chapter": r["chapter"], "page": r["page"], "id": r["id"],
                                         "why": why, "guard": r["guard"], "size": r["size"]}
                                        for why, r in picks]
            json.dump(summary, open(os.path.join(out, f"summary-{args.label}.json"), "w"),
                      ensure_ascii=False, indent=1,
                      default=lambda x: dict(x) if isinstance(x, collections.Counter) else str(x))
    print(json.dumps({"label": args.label, "pages": summary["pages"],
                      "manga_objects": summary["by_format"]["manga"]["objects_translated"],
                      "webtoon_objects": summary["by_format"]["webtoon"]["objects_translated"],
                      "wall_s": summary["wall_s"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
