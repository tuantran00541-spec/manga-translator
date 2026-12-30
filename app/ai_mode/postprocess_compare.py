"""One-look page comparison + flagged-page ranking for postprocess repair.

Split out of postprocess_tools (deslop long-file ratchet): everything the
inspect_page_comparison tool needs to build its Original|Clean|Rendered
composite and rank flagged pages lives here; postprocess_tools re-exports
these names for its existing callers.
"""
from __future__ import annotations

import base64
from collections import OrderedDict
import hashlib
import itertools
import json
import os
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import HTTPException

from app import config
from app.persistent_cache import content_key, file_sha256, get_store
from app.security import validate_managed_path


COMPARE_MIN_PANEL_W = 420
COMPARE_MAX_DIM = 1600
COMPARE_JPEG_QUALITY = 88
COMPARE_MAX_REGIONS = 3
COMPARE_HEADER_H = 24
COMPARE_PANEL_SEP = 4
# Guard band for the readability floor: packing math targets 422px panels
# after encoding so the encoder's integer truncation of the scaled width
# can never land a panel at 419px.
COMPARE_FLOOR_GUARD = 2


def _allowed_max_dim(panel_w: int) -> int:
    """Largest composite max-dimension whose COMPARE_MAX_DIM encode cap
    still leaves a panel of ``panel_w`` px at/above the readability floor.

    Encoding scales by COMPARE_MAX_DIM / max(W, H); requiring the scaled
    panel to stay >= COMPARE_MIN_PANEL_W + COMPARE_FLOOR_GUARD gives
    max(W, H) <= COMPARE_MAX_DIM * panel_w / (floor + guard). Composites
    are packed/tiled to respect this bound instead of letting the cap
    shrink stacked or long-slice panels past readability (review D8:
    3 stacked regions encoded to 293px panels, a 6000px slice to 212px).
    """
    return int(COMPARE_MAX_DIM * panel_w / (COMPARE_MIN_PANEL_W + COMPARE_FLOOR_GUARD))

_CROP_SEQ = itertools.count(1)

# --- P2-9: content-addressed compare cache ---------------------------------
# Composites are deterministic given (page image bytes, revisions, regions,
# pad, layout constants, encoder settings), so they are cached on disk under
# the shared cache dir and reused across inspects, retries, resumes, and
# reruns. The cache is separate from the per-job _agent_crops temp dir:
# prune_agent_crops(keep_latest=0) at job completion must not delete it.
# Bump COMPARE_CODE_VERSION whenever the builder's pixel output changes in a
# way the layout constants below do not already capture.
COMPARE_CACHE_VERSION = 1
COMPARE_CODE_VERSION = "compare-builder-v1"
_COMPARE_CACHE_MAX_BYTES = 512 * 1024 * 1024
_COMPARE_CACHE_TTL_S = 30 * 24 * 3600.0


def _compare_store():
    return get_store(
        "compare",
        max_bytes_env="MANGA_COMPARE_CACHE_MAX_BYTES",
        default_max_bytes=_COMPARE_CACHE_MAX_BYTES,
        ttl_env="MANGA_COMPARE_CACHE_TTL_S",
        default_ttl_s=_COMPARE_CACHE_TTL_S,
    )


def build_compare_cache_key(
    *,
    original_sha256: str,
    clean_sha256: str,
    rendered_sha256: str,
    clean_revision: int,
    render_revision: int,
    rendered_clean_revision: int,
    regions: list[dict[str, int]],
    pad: int,
) -> tuple[str, dict[str, Any]]:
    """Content address for one comparison build, with its key metadata.

    The key covers the page image content hashes (original/clean/rendered
    bytes), the clean/render revisions, the exact regions and pad, every
    layout constant that shapes the composite, the encoder settings, and
    the cache/code versions — any change to any of them is a miss.
    """
    meta: dict[str, Any] = {
        "cache_version": COMPARE_CACHE_VERSION,
        "code_version": COMPARE_CODE_VERSION,
        "original_sha256": str(original_sha256 or "absent"),
        "clean_sha256": str(clean_sha256 or "absent"),
        "rendered_sha256": str(rendered_sha256 or "absent"),
        "clean_revision": int(clean_revision or 0),
        "render_revision": int(render_revision or 0),
        "rendered_clean_revision": int(rendered_clean_revision or 0),
        "regions": [
            [int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])] for r in regions
        ],
        "pad": int(pad),
        "layout": {
            "COMPARE_MIN_PANEL_W": COMPARE_MIN_PANEL_W,
            "COMPARE_MAX_DIM": COMPARE_MAX_DIM,
            "COMPARE_HEADER_H": COMPARE_HEADER_H,
            "COMPARE_PANEL_SEP": COMPARE_PANEL_SEP,
            "COMPARE_FLOOR_GUARD": COMPARE_FLOOR_GUARD,
            "COMPARE_MAX_REGIONS": COMPARE_MAX_REGIONS,
        },
        "encoder": {
            "composite_format": "png",
            "jpeg_quality": COMPARE_JPEG_QUALITY,
            "max_dim": COMPARE_MAX_DIM,
            "png_threshold_px": 640 * 480,
        },
    }
    return content_key(meta), meta


def _page_image_path(chapter_id: str, page_index: int, page: dict, role: str) -> Path | None:
    """On-disk path _load_page_image_safe would read for ``role`` (or None)."""

    def _path_key(key: str, root_dir: Path) -> Path | None:
        p = page.get(key)
        if not isinstance(p, str) or not p.strip():
            return None
        try:
            mp = validate_managed_path(p, root_dir / chapter_id)
            return mp if mp.is_file() else None
        except HTTPException:
            return None

    if role == "original":
        return _path_key("original", config.RAW_DIR)
    if role == "clean":
        return _path_key("clean", config.PROCESSED_DIR) or _path_key("cleaned", config.PROCESSED_DIR)
    if role == "rendered":
        found = _path_key("rendered", config.PROCESSED_DIR)
        if found is not None:
            return found
        cand = config.OUTPUT_DIR / chapter_id / f"page_{page_index:03d}.png"
        return cand if cand.is_file() else None
    return None


def _compare_cache_key_for_page(
    chapter_id: str, page_index: int, page: dict, regions: list[dict[str, int]], pad: int,
) -> tuple[str, dict[str, Any]] | None:
    """Cache key for this build, or None when content cannot be hashed.

    Hashing failure (unreadable file) disables caching for the call rather
    than risking a key that does not reflect the pixels.
    """
    hashes: dict[str, str] = {}
    for role in ("original", "clean", "rendered"):
        path = _page_image_path(chapter_id, page_index, page, role)
        if path is None:
            hashes[role] = "absent"
            continue
        digest = file_sha256(path)
        if digest is None:
            return None
        hashes[role] = digest
    if all(v == "absent" for v in hashes.values()):
        return None
    return build_compare_cache_key(
        original_sha256=hashes["original"],
        clean_sha256=hashes["clean"],
        rendered_sha256=hashes["rendered"],
        clean_revision=int(page.get("clean_revision") or 0),
        render_revision=int(page.get("render_revision") or 0),
        rendered_clean_revision=int(page.get("rendered_clean_revision") or 0),
        regions=regions,
        pad=pad,
    )


def _normalize_regions(raw_regions, single_region=None, *, max_regions: int = 40) -> list[dict[str, int]]:
    items = raw_regions
    if items is None and isinstance(single_region, dict):
        items = [single_region]
    if not isinstance(items, list) or not items:
        raise ValueError("regions must be a non-empty list of {x1, y1, x2, y2}")
    if len(items) > max_regions:
        raise ValueError(f"at most {max_regions} regions per call")
    out: list[dict[str, int]] = []
    for r in items:
        if not isinstance(r, dict):
            raise ValueError("each region must be an object {x1, y1, x2, y2}")
        missing = [k for k in ("x1", "y1", "x2", "y2") if r.get(k) is None]
        if missing:
            raise ValueError(
                f"region is missing required field(s): {', '.join(missing)} "
                f"(need all of x1, y1, x2, y2; got {sorted(r)})"
            )
        for k in ("x1", "y1", "x2", "y2"):
            if isinstance(r[k], bool):
                raise ValueError(f"region.{k} must be an integer, not bool")
        x1, y1, x2, y2 = int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"invalid empty region ({x1},{y1},{x2},{y2})")
        out.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return out


def _union_regions(regions: list[dict[str, Any]]) -> dict[str, int] | None:
    xs1, ys1, xs2, ys2 = [], [], [], []
    for r in regions:
        if not isinstance(r, dict):
            continue
        try:
            for k in ("x1", "y1", "x2", "y2"):
                if isinstance(r[k], bool):
                    raise ValueError(f"region.{k} must be an integer, not bool")
            x1, y1, x2, y2 = int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])
        except (KeyError, TypeError, ValueError):
            continue
        if x2 > x1 and y2 > y1:
            xs1.append(x1)
            ys1.append(y1)
            xs2.append(x2)
            ys2.append(y2)
    if not xs1:
        return None
    return {"x1": min(xs1), "y1": min(ys1), "x2": max(xs2), "y2": max(ys2)}


def _load_page_image_safe(chapter_id: str, page_index: int, page: dict, role: str) -> np.ndarray | None:
    from app.image_io import read_image

    def _read_key(key: str, root_dir: Path) -> np.ndarray | None:
        p = page.get(key)
        if not isinstance(p, str) or not p.strip():
            return None
        try:
            mp = validate_managed_path(p, root_dir / chapter_id)
            return read_image(mp) if mp.is_file() else None
        except HTTPException:
            return None

    if role == "original":
        return _read_key("original", config.RAW_DIR)
    if role == "clean":
        im = _read_key("clean", config.PROCESSED_DIR)
        return im if im is not None else _read_key("cleaned", config.PROCESSED_DIR)
    if role == "rendered":
        im = _read_key("rendered", config.PROCESSED_DIR)
        if im is not None:
            return im
        cand = config.OUTPUT_DIR / chapter_id / f"page_{page_index:03d}.png"
        return read_image(cand) if cand.is_file() else None
    return None


def _resolve_target_region(page: dict, args: dict) -> dict[str, int]:
    if isinstance(args.get("region"), dict):
        return _normalize_regions(None, args["region"], max_regions=1)[0]
    obj_id = str(args.get("obj_id") or "").strip()
    if obj_id:
        for obj in page.get("text_objects") or []:
            if isinstance(obj, dict) and str(obj.get("id") or "") == obj_id and isinstance(obj.get("region"), dict):
                return _normalize_regions(None, obj["region"], max_regions=1)[0]
        raise ValueError(f"text object {obj_id!r} not found")
    if args.get("box_index") is not None:
        bi = int(args["box_index"])
        boxes = page.get("boxes") or []
        if not 0 <= bi < len(boxes) or not isinstance(boxes[bi], dict):
            raise ValueError(f"box_index {bi} out of range")
        b = boxes[bi]
        return _normalize_regions(None, {"x1": b["x1"], "y1": b["y1"], "x2": b["x2"], "y2": b["y2"]}, max_regions=1)[0]
    raise ValueError("provide region {x1,y1,x2,y2}, obj_id, or box_index")


def _rect_iou(a: dict, b: dict) -> float:
    try:
        ax1, ay1, ax2, ay2 = int(a["x1"]), int(a["y1"]), int(a["x2"]), int(a["y2"])
        bx1, by1, bx2, by2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
    except (KeyError, TypeError, ValueError):
        return 0.0
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    union = max(1, (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)
    return inter / union


def _page_flag_item(page: dict) -> dict[str, Any]:
    """Flag reasons/regions for one page, via the shared flag collector."""
    items = _flagged_repair_pages({"pages": [page]}, include_unflagged=True)
    return items[0] if items else {"reasons": ["visual_audit"], "focus_region": None}


def _comparison_regions(
    page: dict, item: dict, args: dict,
) -> tuple[list[dict[str, int]], int, list[dict[str, int]]]:
    """Regions one comparison look must cover, with cap accounting.

    An explicit focus (region/obj_id/box_index) yields exactly that region.
    Otherwise flagged defect sites are collected highest-severity first
    (render-skipped objects, render failures, residue, unverified/deferred),
    deduplicated, and capped at COMPARE_MAX_REGIONS — the old tool showed
    one union crop of all sites downscaled past readability, which is what
    forced the model into repeated zoom inspects.

    Returns (shown, total_regions, omitted): total counts every distinct
    flagged region found and omitted lists the regions the cap dropped, so
    callers report them instead of silently hiding defects (review
    2026-12-21 P1-2: the residue-first order dropped a render-skipped
    object behind 3 residues while the prompt claimed every flagged
    region was shown).
    """
    if isinstance(args.get("region"), dict) or args.get("obj_id") or args.get("box_index") is not None:
        return [_resolve_target_region(page, args)], 1, []
    regions: list[dict[str, int]] = []

    def _add(reg: Any) -> None:
        if not isinstance(reg, dict):
            return
        try:
            norm = _normalize_regions(None, reg, max_regions=1)[0]
        except Exception:
            return
        if any(_rect_iou(norm, r) >= 0.5 for r in regions):
            return
        regions.append(norm)

    skipped = set(str(x) for x in (item.get("render_skipped_objects") or []))
    for obj in page.get("text_objects") or []:
        if isinstance(obj, dict) and str(obj.get("id") or "") in skipped:
            _add(obj.get("region"))
    for reg in item.get("render_failure_regions") or []:
        _add(reg)
    for reg in item.get("residue_regions") or []:
        _add(reg)
    for reg in (item.get("unverified_regions") or []) + (item.get("deferred_regions") or []):
        _add(reg)
    if not regions:
        focus = item.get("focus_region")
        if isinstance(focus, dict):
            _add(focus)
    if not regions:
        w, h = int(page.get("width") or 0), int(page.get("height") or 0)
        if w > 0 and h > 0:
            regions.append({"x1": 0, "y1": 0, "x2": w, "y2": h})
    return regions[:COMPARE_MAX_REGIONS], len(regions), regions[COMPARE_MAX_REGIONS:]


def _region_context(page: dict, item: dict, region: dict[str, int]) -> dict[str, Any]:
    """Decision context for one compared region: flags, objects, boxes."""
    flags: list[str] = []
    if any(isinstance(r, dict) and _rect_iou(region, r) > 0 for r in (item.get("residue_regions") or [])):
        flags.append("residue_regions: leftover source ink may remain — clean_region")
    if any(isinstance(r, dict) and _rect_iou(region, r) > 0 for r in (item.get("render_failure_regions") or [])):
        flags.append("render_failure: rendered text failed here — preserve_region or edit_text_layout")
    skipped = set(str(x) for x in (item.get("render_skipped_objects") or []))
    objects: list[dict[str, Any]] = []
    for obj in page.get("text_objects") or []:
        if not isinstance(obj, dict) or obj.get("joined_into") or obj.get("overlap_dropped"):
            continue
        oreg = obj.get("region")
        if not isinstance(oreg, dict) or _rect_iou(region, oreg) <= 0:
            continue
        oid = str(obj.get("id") or "")
        objects.append({
            "id": oid,
            "region": oreg,
            "ocr_text": str(obj.get("ocr_text") or "")[:80],
            "translation": str(obj.get("translation") or "")[:160],
            "typography_role": obj.get("typography_role"),
            "render_skipped": oid in skipped,
        })
        if oid in skipped:
            flags.append(f"render_skipped_objects: {oid} not rendered — edit_text_layout")
        if not str(obj.get("translation") or "").strip() and str(obj.get("ocr_text") or "").strip():
            flags.append(f"missing_translation: {oid} has source text but no translation — edit_text_layout")
    boxes: list[dict[str, Any]] = []
    for i, b in enumerate(page.get("boxes") or []):
        if not isinstance(b, dict) or b.get("removed") or b.get("overlap_context_only"):
            continue
        breg = {"x1": b.get("x1"), "y1": b.get("y1"), "x2": b.get("x2"), "y2": b.get("y2")}
        if all(isinstance(v, (int, float)) for v in breg.values()) and _rect_iou(region, breg) > 0:
            boxes.append({"index": i, **breg, "safe_to_inpaint": bool(b.get("safe_to_inpaint"))})
    return {"region": region, "flags": flags, "objects": objects, "boxes": boxes}


def _build_page_comparison_uncached(
    chapter_id: str,
    page_index: int,
    page: dict,
    regions: list[dict[str, int]],
    *,
    pad: int,
    name_token: str | None = None,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Comparison image(s): a row per region (tall regions tiled into
    vertical bands), Original|Clean|Rendered panels at readable scale.

    Panels are upscaled to COMPARE_MIN_PANEL_W, and rows are packed into
    as many composites as needed so the COMPARE_MAX_DIM encode cap can
    never shrink a panel below that floor (see _allowed_max_dim). One
    call may therefore return several composites; together they cover
    every region/band exactly once. Returns (composites, crop_box) with
    each composite {path, size, panel_w, crop_box, regions}."""
    from app.image_io import write_image

    orig = _load_page_image_safe(chapter_id, page_index, page, "original")
    clean = _load_page_image_safe(chapter_id, page_index, page, "clean")
    rend = _load_page_image_safe(chapter_id, page_index, page, "rendered")
    ref = orig if orig is not None else (clean if clean is not None else rend)
    if ref is None:
        raise ValueError("no page images found on disk")
    h, w = ref.shape[:2]

    def _norm(im):
        if im is None:
            return None
        if im.shape[:2] != (h, w):
            im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        return im

    avail = [(label, _norm(im)) for label, im in
             (("Original", orig), ("Clean", clean), ("Rendered", rend))]
    avail = [(label, im) for label, im in avail if im is not None]
    if not avail:
        raise ValueError("no available images to compare")

    def _panel(im, cx1, cy1, cx2, cy2, label):
        c = im[cy1:cy2, cx1:cx2].copy()
        if c.shape[1] < COMPARE_MIN_PANEL_W:
            s = COMPARE_MIN_PANEL_W / c.shape[1]
            c = cv2.resize(c, (COMPARE_MIN_PANEL_W, max(1, int(c.shape[0] * s))), interpolation=cv2.INTER_CUBIC)
        hdr = np.full((COMPARE_HEADER_H, c.shape[1], 3), (32, 36, 44), dtype=np.uint8)
        cv2.putText(hdr, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
        return np.vstack([hdr, c])

    rows: list[dict[str, Any]] = []
    union: dict[str, int] | None = None
    for ri, region in enumerate(regions, start=1):
        cx1, cy1 = max(0, region["x1"] - pad), max(0, region["y1"] - pad)
        cx2, cy2 = min(w, region["x2"] + pad), min(h, region["y2"] + pad)
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        union = _union_regions([union, {"x1": cx1, "y1": cy1, "x2": cx2, "y2": cy2}]) if union else {"x1": cx1, "y1": cy1, "x2": cx2, "y2": cy2}
        crop_w, crop_h = cx2 - cx1, cy2 - cy1
        panel_w = max(crop_w, COMPARE_MIN_PANEL_W)
        scale_up = panel_w / crop_w
        # Tile tall crops so one row alone already respects the floor:
        # panel height int(band_h * scale_up) + header must stay within
        # the allowed max dimension for this panel width.
        max_band_h = max(1, int((_allowed_max_dim(panel_w) - COMPARE_HEADER_H) / scale_up))
        bands = [(y, min(cy2, y + max_band_h)) for y in range(cy1, cy2, max_band_h)]
        for bi, (by1, by2) in enumerate(bands, start=1):
            suffix = f".{bi}" if len(bands) > 1 else ""
            panels = [_panel(im, cx1, by1, cx2, by2, f"R{ri}{suffix} {label}") for label, im in avail]
            row_h = max(p.shape[0] for p in panels)
            normed = []
            for p in panels:
                if p.shape[0] < row_h:
                    p = np.vstack([p, np.full((row_h - p.shape[0], p.shape[1], 3), (32, 36, 44), dtype=np.uint8)])
                normed.append(p)
            sep = np.full((row_h, COMPARE_PANEL_SEP, 3), (120, 120, 120), dtype=np.uint8)
            row = normed[0]
            for p in normed[1:]:
                row = np.hstack([row, sep, p])
            rows.append({
                "img": row, "panel_w": panel_w, "region": ri,
                "crop_box": [cx1, by1, cx2, by2],
            })
    if not rows or union is None:
        raise ValueError("no available images to compare")

    # Pack rows into composites: a composite is valid only while its
    # max dimension respects the floor for its narrowest panel.
    groups: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_w = cur_h = 0
    cur_min_panel = 0
    for row in rows:
        rw, rh = int(row["img"].shape[1]), int(row["img"].shape[0])
        if cur:
            cand_w = max(cur_w, rw)
            cand_h = cur_h + COMPARE_PANEL_SEP + rh
            cand_min = min(cur_min_panel, int(row["panel_w"]))
            if max(cand_w, cand_h) <= _allowed_max_dim(cand_min):
                cur.append(row)
                cur_w, cur_h, cur_min_panel = cand_w, cand_h, cand_min
                continue
            groups.append(cur)
        cur = [row]
        cur_w, cur_h, cur_min_panel = rw, rh, int(row["panel_w"])
    if cur:
        groups.append(cur)

    crops_dir = config.PROCESSED_DIR / chapter_id / "_agent_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    composites: list[dict[str, Any]] = []
    for gi, group in enumerate(groups, start=1):
        row_w = max(int(r["img"].shape[1]) for r in group)
        stacked = []
        for r in group:
            img = r["img"]
            if img.shape[1] < row_w:
                img = np.hstack([img, np.full((img.shape[0], row_w - img.shape[1], 3), (32, 36, 44), dtype=np.uint8)])
            stacked.append(img)
        out_img = stacked[0]
        for img in stacked[1:]:
            out_img = np.vstack([out_img, np.full((COMPARE_PANEL_SEP, row_w, 3), (120, 120, 120), dtype=np.uint8), img])
        g_union: dict[str, int] | None = None
        for r in group:
            b = r["crop_box"]
            g_union = _union_regions([g_union, {"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]}]) if g_union else {"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]}
        assert g_union is not None
        if name_token:
            # Deterministic name: identical content+regions always land on
            # the same path with identical bytes (cache materialization
            # uses the same scheme).
            out_path = crops_dir / f"p{page_index:03d}_compare_{name_token}_{gi}.png"
        else:
            digest = hashlib.sha1(
                f"{page_index}:compare:{g_union['x1']},{g_union['y1']},{g_union['x2']},{g_union['y2']}:{gi}/{len(groups)}".encode()
            ).hexdigest()[:8]
            seq = next(_CROP_SEQ)
            out_path = crops_dir / f"p{page_index:03d}_compare_{digest}_{seq}.png"
        write_image(out_path, out_img)
        composites.append({
            "path": out_path,
            "size": [int(out_img.shape[1]), int(out_img.shape[0])],
            "panel_w": min(int(r["panel_w"]) for r in group),
            "crop_box": [g_union["x1"], g_union["y1"], g_union["x2"], g_union["y2"]],
            "regions": sorted({int(r["region"]) for r in group}),
        })
    prune_agent_crops(chapter_id, keep_latest=max(24, len(composites) * 2))
    crop_box = [union["x1"], union["y1"], union["x2"], union["y2"]]
    return composites, crop_box


def _materialize_cached_comparison(
    store, key: str, chapter_id: str, page_index: int,
) -> tuple[list[dict[str, Any]], list[int]] | None:
    """Rebuild the composite list from cached bytes, or None on any gap."""
    raw = store.get(key)
    if raw is None:
        return None
    try:
        manifest = json.loads(raw.decode("utf-8"))
        entries = manifest["composites"]
        crop_box = [int(v) for v in manifest["crop_box"]]
    except (ValueError, UnicodeDecodeError, KeyError, TypeError):
        return None
    crops_dir = config.PROCESSED_DIR / chapter_id / "_agent_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    composites: list[dict[str, Any]] = []
    for i, entry in enumerate(entries, start=1):
        data = store.get(str(entry.get("subkey") or ""))
        if data is None:
            return None
        out_path = crops_dir / f"p{page_index:03d}_compare_{key[:12]}_{i}.png"
        if file_sha256(out_path) != entry.get("sha256"):
            tmp = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
            try:
                tmp.write_bytes(data)
                os.replace(tmp, out_path)
            finally:
                tmp.unlink(missing_ok=True)
        composites.append({
            "path": out_path,
            "size": [int(entry["size"][0]), int(entry["size"][1])],
            "panel_w": int(entry["panel_w"]),
            "crop_box": [int(v) for v in entry["crop_box"]],
            "regions": [int(v) for v in entry["regions"]],
        })
    if not composites:
        return None
    return composites, crop_box


def _store_comparison(
    store, key: str, meta: dict[str, Any],
    composites: list[dict[str, Any]], crop_box: list[int],
) -> None:
    """Persist a freshly built comparison (composite PNGs + manifest)."""
    entries: list[dict[str, Any]] = []
    for i, comp in enumerate(composites, start=1):
        try:
            data = Path(comp["path"]).read_bytes()
        except OSError:
            return
        subkey = content_key({
            "compare_key": key,
            "part": i,
            "crop_box": comp["crop_box"],
            "regions": comp["regions"],
            "size": comp["size"],
            "panel_w": comp["panel_w"],
        })
        if not store.put(subkey, data, {"kind": "compare_composite", "compare_key": key}):
            return
        entries.append({
            "subkey": subkey,
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": comp["size"],
            "panel_w": comp["panel_w"],
            "crop_box": comp["crop_box"],
            "regions": comp["regions"],
        })
    manifest = {"crop_box": crop_box, "composites": entries}
    store.put(
        key,
        json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode("utf-8"),
        {"kind": "compare_manifest", **meta},
    )


def _build_page_comparison(
    chapter_id: str,
    page_index: int,
    page: dict,
    regions: list[dict[str, int]],
    *,
    pad: int,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Comparison composites, served from the content-addressed cache when
    the page content, revisions, regions, and layout are unchanged.

    A hit skips image decode, panel building, and PNG encode entirely and
    returns byte-identical composites, which also keeps provider-side
    image caching stable. Cache trouble of any kind falls back to a fresh
    build; the cache never changes what the model sees.
    """
    store = _compare_store()
    keyed = None
    if store is not None:
        try:
            keyed = _compare_cache_key_for_page(chapter_id, page_index, page, regions, pad)
        except Exception:
            keyed = None
    if store is not None and keyed is not None:
        key, meta = keyed
        try:
            hit = _materialize_cached_comparison(store, key, chapter_id, page_index)
        except Exception:
            hit = None
        if hit is not None:
            composites, crop_box = hit
            prune_agent_crops(chapter_id, keep_latest=max(24, len(composites) * 2))
            return composites, crop_box
        composites, crop_box = _build_page_comparison_uncached(
            chapter_id, page_index, page, regions, pad=pad, name_token=key[:12],
        )
        try:
            _store_comparison(store, key, meta, composites, crop_box)
        except Exception:
            pass
        return composites, crop_box
    return _build_page_comparison_uncached(chapter_id, page_index, page, regions, pad=pad)


def prune_agent_crops(chapter_id: str, *, keep_latest: int = 0) -> None:
    """Prune temporary _agent_crops PNGs (keep_latest=0 removes all on finish).

    Only the per-job temp dir is pruned. The shared content-addressed
    compare cache under the cache dir is deliberately untouched so a
    rerun after job completion still hits it (P2-9).
    """
    crops_dir = config.PROCESSED_DIR / chapter_id / "_agent_crops"
    if not crops_dir.is_dir():
        return
    try:
        files = sorted(crops_dir.glob("*.png"), key=lambda p: p.stat().st_mtime_ns)
        drop = files if keep_latest <= 0 else files[:-keep_latest]
        for path in drop:
            path.unlink(missing_ok=True)
        if keep_latest <= 0:
            try:
                crops_dir.rmdir()
            except OSError:
                pass
    except OSError:
        pass


# --- P2-9: data-URL memo ----------------------------------------------------
# Encoding (decode + resize + PNG/JPEG + base64) repeats on every inspect,
# retry, and resume of the same composite. Memoize by file content hash +
# encoder parameters in a bounded LRU; identical inputs return the identical
# string, so provider-side image caching sees stable bytes.
_DATA_URL_MEMO_MAX_ENTRIES = 48
_DATA_URL_MEMO_MAX_CHARS = 48 * 1024 * 1024
_data_url_memo: "OrderedDict[tuple[str, int, int, int | None], str]" = OrderedDict()
_data_url_memo_chars = 0
_data_url_memo_lock = threading.Lock()


def _memo_get(key: tuple[str, int, int, int | None]) -> str | None:
    with _data_url_memo_lock:
        hit = _data_url_memo.get(key)
        if hit is not None:
            _data_url_memo.move_to_end(key)
        return hit


def _memo_put(key: tuple[str, int, int, int | None], value: str) -> None:
    global _data_url_memo_chars
    with _data_url_memo_lock:
        old = _data_url_memo.pop(key, None)
        if old is not None:
            _data_url_memo_chars -= len(old)
        _data_url_memo[key] = value
        _data_url_memo_chars += len(value)
        while (
            len(_data_url_memo) > _DATA_URL_MEMO_MAX_ENTRIES
            or _data_url_memo_chars > _DATA_URL_MEMO_MAX_CHARS
        ) and len(_data_url_memo) > 1:
            _k, evicted = _data_url_memo.popitem(last=False)
            _data_url_memo_chars -= len(evicted)


def _file_to_data_url(
    path: Path,
    max_dim: int = COMPARE_MAX_DIM,
    jpeg_quality: int = COMPARE_JPEG_QUALITY,
    panel_w: int | None = None,
) -> str | None:
    """Encode a comparison composite for the model.

    Fidelity is set by the 2026-12-21 probe (defect judgment per encoding
    level), not guessed: panels arrive already upscaled to readable width,
    so the cap here only bounds total payload; small composites stay
    lossless PNG so tiny glyphs don't suffer JPEG ringing.

    The builder packs composites so the cap alone respects the panel
    floor; ``panel_w`` is a second guard for any other caller: the scale
    is floored so encoding can never push a panel below
    COMPARE_MIN_PANEL_W (a taller payload beats unreadable glyphs).
    """
    if not path.is_file():
        return None
    digest = file_sha256(path)
    memo_key = (digest, int(max_dim), int(jpeg_quality), panel_w) if digest else None
    if memo_key is not None:
        hit = _memo_get(memo_key)
        if hit is not None:
            return hit
    im = cv2.imread(str(path))
    if im is None:
        return None
    h, w = im.shape[:2]
    if max(h, w) > max_dim:
        s = max_dim / float(max(h, w))
        if panel_w:
            s = max(s, min(1.0, (COMPARE_MIN_PANEL_W + COMPARE_FLOOR_GUARD) / float(panel_w)))
        if s < 1.0:
            im = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
            h, w = im.shape[:2]
    if h * w <= 640 * 480:
        ok, buf = cv2.imencode(".png", im)
        mime = "image/png"
    else:
        ok, buf = cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        mime = "image/jpeg"
    if not ok:
        return None
    url = f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    if memo_key is not None:
        _memo_put(memo_key, url)
    return url


# Multi-part comparisons (tall stacks / long slices split for the panel
# readability floor) attach several images per inspect call. Policy
# (review 2026-12-21 P2-10): every part is sent, up to this per-batch cap
# (the documented 20-images-per-request provider limit), identically on
# turn 1, inspect turns, and verify crops; beyond the cap the batch is
# partial and the unsent parts are named. Measured 2026-12-21 on textured
# content: a 12-part tall comparison averages ~290KB/part, so a full
# 20-part batch is ~5.8MB raw (~7.7MB base64), far under the 32MB body cap.
_MAX_IMAGES_PER_TURN = 20


def _comparison_image_parts(result: dict[str, Any], label: str) -> list[tuple[str, str, int]]:
    """Encode every composite part of an inspect result.

    Returns (label, data_url, part_index) per encoded part, part_index
    being the part's position in crop_paths order. A comparison can span
    several composites (panel readability floor); all parts must reach the
    model or whole regions go unseen. Falls back to the single-path fields
    for results built before multi-part support.
    """
    paths = result.get("_crop_abs_paths") or (
        [result["_crop_abs_path"]] if result.get("_crop_abs_path") else []
    )
    panel_ws = result.get("_panel_ws") or [None] * len(paths)
    parts: list[tuple[str, str, int]] = []
    for i, (path, panel_w) in enumerate(zip(paths, panel_ws)):
        durl = _file_to_data_url(Path(path), panel_w=panel_w)
        if durl:
            suffix = f" (part {i + 1}/{len(paths)})" if len(paths) > 1 else ""
            parts.append((f"{label}{suffix}", durl, i))
    return parts


def _batch_comparison_images(
    pending: list[tuple[str, str, dict[str, Any] | None, int]],
) -> tuple[list[tuple[str, str]], list[str]]:
    """Apply the one image-batch policy to a turn's comparison parts.

    ``pending`` entries are (label, data_url, owner_result, part_index) in
    presentation order. Every part is shown up to _MAX_IMAGES_PER_TURN;
    beyond the cap the batch is partial. Returns (shown, unsent_labels)
    and annotates each owner result with image_parts_sent /
    image_parts_partial / unsent_image_parts / unsent_crop_paths so the
    tool JSON the model reads names exactly what it did not see (review
    2026-12-21 P2-10: inspect turns silently kept the 6 oldest parts
    while the text claimed "newest", and turn 1 had no cap at all).
    """
    shown: list[tuple[str, str]] = []
    unsent_labels: list[str] = []
    sent_indices: dict[int, set[int]] = {}
    unsent_entries: dict[int, list[tuple[str, int]]] = {}
    for idx, (label, durl, owner, part_index) in enumerate(pending):
        if idx < _MAX_IMAGES_PER_TURN:
            shown.append((label, durl))
            if owner is not None:
                sent_indices.setdefault(id(owner), set()).add(part_index)
        else:
            unsent_labels.append(label)
            if owner is not None:
                unsent_entries.setdefault(id(owner), []).append((label, part_index))
    seen_owners: set[int] = set()
    for _label, _durl, owner, _part_index in pending:
        if owner is None or id(owner) in seen_owners:
            continue
        seen_owners.add(id(owner))
        sent = sent_indices.get(id(owner), set())
        crop_paths = owner.get("crop_paths")
        unsent_parts = [label for label, _i in unsent_entries.get(id(owner), [])]
        if isinstance(crop_paths, list) and crop_paths:
            # Any crop path not among the sent indices is unsent — batch-cap
            # overflow and encode failures alike.
            unsent_idx = [i for i in range(len(crop_paths)) if i not in sent]
            owner["unsent_crop_paths"] = [crop_paths[i] for i in unsent_idx]
            named_idx = {i for _label, i in unsent_entries.get(id(owner), [])}
            unsent_parts += [
                f"(part {i + 1}/{len(crop_paths)})"
                for i in unsent_idx if i not in named_idx
            ]
            owner["image_parts_partial"] = bool(unsent_idx)
        else:
            owner["image_parts_partial"] = bool(unsent_parts)
        owner["image_parts_sent"] = len(sent)
        owner["unsent_image_parts"] = unsent_parts
    return shown, unsent_labels


def _partial_image_notice(shown_count: int, total_count: int, unsent_labels: list[str]) -> str:
    """Model-facing notice for a capped image batch: counts + unsent names."""
    return (
        f"(Partial image batch: showing {shown_count}/{total_count} comparison parts "
        f"in order; unsent parts: {'; '.join(unsent_labels)}. "
        "Inspect unsent regions with a focused inspect_page_comparison region call "
        "before deciding.)"
    )


def _flagged_repair_pages(manifest: dict, *, include_unflagged: bool = False) -> list[dict[str, Any]]:
    """Collect active pages for repair/visual audit, ranked by severity (0 AI tokens)."""
    flagged: list[dict[str, Any]] = []
    for idx, page in enumerate(manifest.get("pages") or []):
        if not isinstance(page, dict) or page.get("skipped") or page.get("process_required"):
            continue
        preserves = [p for p in (page.get("preserve_regions") or []) if isinstance(p, dict)]
        reasons: list[str] = []
        residue = [
            r for r in (page.get("residue_regions") or [])
            if isinstance(r, dict) and not any(_rect_iou(r, p) >= 0.25 for p in preserves)
        ]
        skipped_objs = [str(x) for x in (page.get("render_skipped_objects") or []) if x]
        issues_map = page.get("render_layout_issue_types") if isinstance(page.get("render_layout_issue_types"), dict) else {}
        uncleaned_objs = [
            str(oid) for oid, guard in issues_map.items()
            if guard == "uncleaned_source_box" and str(oid) not in skipped_objs
        ]
        render_failures = [
            dict(rv["region"])
            for rv in (page.get("auto_restore_reviews") or [])
            if isinstance(rv, dict) and rv.get("reason") == "render_failure" and isinstance(rv.get("region"), dict)
        ]
        det_issues = list(page.get("detection_issues") or [])
        if residue:
            reasons.append(f"residue_regions={len(residue)}")
        if skipped_objs:
            reasons.append(f"render_skipped_objects={len(skipped_objs)}")
        if uncleaned_objs:
            reasons.append(f"uncleaned_source_box={len(uncleaned_objs)}")
        if render_failures:
            reasons.append(f"render_failure_restores={len(render_failures)}")
        if det_issues:
            reasons.append(f"detection_issues={len(det_issues)}")
        active_objs = [
            o for o in (page.get("text_objects") or [])
            if isinstance(o, dict) and not o.get("joined_into") and not o.get("overlap_dropped")
        ]
        cleaned_box_ids = {
            str(b.get("id") or "")
            for b in (page.get("boxes") or [])
            if isinstance(b, dict) and b.get("id") and not b.get("removed") and b.get("safe_to_inpaint")
        }
        missing_ocr_objs = [
            o for o in active_objs
            if not o.get("source_missing")
            and not o.get("seam_owner")
            and not str(o.get("ocr_text") or "").strip()
            and not str(o.get("translation") or "").strip()
            and str(o.get("editorial_disposition") or "").strip().lower() not in {"duplicate", "non_story", "noise", "preserve"}
            and not (
                o.get("translation_attempted")
                and str(o.get("vision_kind") or "").strip().lower() in {"uploader_ad"}
                and not o.get("verified_balloon")
            )
            and (
                bool(o.get("verified_balloon"))
                or bool({str(x) for x in (o.get("source_boxes") or [])} & cleaned_box_ids)
            )
            and not any(
                isinstance(o.get("region"), dict) and _rect_iou(o["region"], p) >= 0.25
                for p in preserves
            )
        ]
        if missing_ocr_objs:
            reasons.append(f"missing_ocr_objects={len(missing_ocr_objs)}")
        missing_trans_objs = [
            o for o in active_objs
            if not o.get("source_missing")
            and not o.get("seam_owner")
            and str(o.get("translation_input_text") or o.get("source_read") or o.get("ocr_text") or "").strip()
            and not str(o.get("translation") or "").strip()
            and str(o.get("vision_kind") or "").strip().lower() not in {"uploader_ad", "title", "skip"}
            and (
                str(o.get("editorial_disposition") or "").strip().lower() not in {"duplicate", "non_story", "noise", "preserve"}
                or (
                    str(o.get("vision_kind") or "").strip().lower() == "sfx"
                    and str(o.get("editorial_disposition") or "").strip().lower() == "preserve"
                    and not o.get("human_reviewed")
                )
            )
        ]
        if missing_trans_objs:
            reasons.append(f"missing_translation={len(missing_trans_objs)}")
        if not reasons:
            if not include_unflagged:
                continue
            reasons.append("visual_audit")

        active_boxes = [
            b for b in (page.get("boxes") or [])
            if isinstance(b, dict) and not b.get("removed") and not b.get("overlap_context_only")
        ]
        det_weight = 3 if (active_boxes or active_objs) else 1
        severity = (
            len(skipped_objs) * 20
            + len(render_failures) * 15
            + len(missing_ocr_objs) * 12
            + (len(residue) + len(uncleaned_objs)) * 10
            + len(det_issues) * det_weight
        )

        skipped_regions = [
            dict(obj["region"])
            for obj in active_objs
            if str(obj.get("id") or "") in (skipped_objs + uncleaned_objs) and isinstance(obj.get("region"), dict)
        ]
        missing_ocr_regions = [
            dict(obj["region"])
            for obj in missing_ocr_objs
            if isinstance(obj.get("region"), dict)
        ]
        unverified_coords = [
            {"x1": int(r["x1"]), "y1": int(r["y1"]), "x2": int(r["x2"]), "y2": int(r["y2"])}
            for r in (page.get("unverified_regions") or [])
            if isinstance(r, dict) and all(k in r for k in ("x1", "y1", "x2", "y2"))
        ]
        deferred_coords = [
            {"x1": int(r["x1"]), "y1": int(r["y1"]), "x2": int(r["x2"]), "y2": int(r["y2"])}
            for r in (page.get("deferred_regions") or [])
            if isinstance(r, dict) and all(k in r for k in ("x1", "y1", "x2", "y2"))
        ]
        focus_region = (
            _union_regions(residue)
            or _union_regions(skipped_regions + render_failures + missing_ocr_regions)
            or _union_regions(unverified_coords + deferred_coords)
            or _union_regions(active_boxes or active_objs)
        )
        if focus_region is None:
            w, h = int(page.get("width") or 0), int(page.get("height") or 0)
            if w > 0 and h > 0:
                focus_region = {"x1": 0, "y1": 0, "x2": w, "y2": h}

        flagged.append({
            "page_index": idx,
            "severity": severity,
            "reasons": reasons,
            "residue_regions": residue[:10],
            "render_skipped_objects": skipped_objs[:10],
            "render_failure_regions": render_failures[:10],
            "detection_issues": det_issues[:10],
            "unverified_regions": unverified_coords[:10],
            "deferred_regions": deferred_coords[:10],
            "focus_region": focus_region,
        })
    flagged.sort(key=lambda item: (-int(item.get("severity") or 0), int(item["page_index"])))
    return flagged


def _decision_required_text(pi: int, item: dict, detail: str) -> str:
    return (
        f"Decision required: page {pi} has open flags "
        f"({', '.join(item.get('reasons') or [])}) {detail} "
        "The comparison image shows the flagged regions it covers with their translations; "
        "any omitted regions are listed in the inspect result (omitted_region_list) and still count as open flags. "
        "Call the matching repair tool now (`clean_region`, `preserve_region`, `edit_box`, `edit_text_layout`, or `skip_pages`), "
        "or reply `NO_DEFECTS_VERIFIED` only if the comparison truly has zero defects. "
        "Inspecting again is not available on this turn."
    )


def _prune_old_verify_images(messages: list[dict[str, Any]], *, keep_latest: int = 2) -> None:
    """Keep Turn 1 initial compare image intact and compact older verification images & bulky tool JSONs."""
    verify_indices = [
        idx for idx in range(2, len(messages))
        if messages[idx].get("role") == "user"
        and isinstance(messages[idx].get("content"), list)
        and any(isinstance(p, dict) and p.get("type") == "image_url" for p in messages[idx]["content"])
    ]
    if len(verify_indices) > keep_latest:
        for idx in verify_indices[:-keep_latest]:
            text_labels = [
                p.get("text", "")
                for p in messages[idx]["content"]
                if isinstance(p, dict) and p.get("type") == "text"
            ]
            summary = " | ".join(t for t in text_labels if t) or "Ảnh kiểm chứng trước"
            messages[idx]["content"] = f"[Ảnh kiểm chứng lượt trước đã thu gọn: {summary[:180]}]"

    tool_indices = [idx for idx in range(2, len(messages)) if messages[idx].get("role") == "tool"]
    keep_tool_tail = max(4, keep_latest * 3)
    if len(tool_indices) > keep_tool_tail:
        for idx in tool_indices[:-keep_tool_tail]:
            raw = str(messages[idx].get("content") or "")
            if len(raw) <= 220:
                continue
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    compact = {
                        k: parsed[k]
                        for k in ("ok", "tool", "page_index", "changed", "error", "render_changed_pixels")
                        if k in parsed
                    }
                    messages[idx]["content"] = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
                    continue
            except Exception:
                pass
            messages[idx]["content"] = raw[:180] + "...[truncated]"
