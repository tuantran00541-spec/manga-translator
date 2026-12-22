from __future__ import annotations

import numpy as np


def page_preserve_regions(page: dict | None) -> list[dict]:
    if not isinstance(page, dict):
        return []
    value = page.get("preserve_regions")
    if isinstance(value, list):
        return value
    legacy = page.get("excluded_regions")
    return legacy if isinstance(legacy, list) else []


def overlap_share(a, b) -> float:
    try:
        ax1, ay1, ax2, ay2 = (float(a[k]) for k in ("x1", "y1", "x2", "y2")) if isinstance(a, dict) else map(float, a[:4])
        bx1, by1, bx2, by2 = (float(b[k]) for k in ("x1", "y1", "x2", "y2")) if isinstance(b, dict) else map(float, b[:4])
    except (KeyError, TypeError, ValueError):
        return 0.0
    ix, iy = min(ax2, bx2) - max(ax1, bx1), min(ay2, by2) - max(ay1, by1)
    if ix <= 0 or iy <= 0:
        return 0.0
    return ix * iy / max(1.0, min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1)))


_PRESERVE_MIN_SHARE = 0.5


def geometry_center_in_regions(geometry: dict | None, regions) -> bool:
    if not isinstance(geometry, dict) or not regions:
        return False
    try:
        x1, y1, x2, y2 = (float(geometry[k]) for k in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError):
        return False
    if x2 <= x1 or y2 <= y1:
        return False
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    for region in regions:
        if not isinstance(region, dict):
            continue
        try:
            rx1, ry1, rx2, ry2 = (float(region[k]) for k in ("x1", "y1", "x2", "y2"))
        except (KeyError, TypeError, ValueError):
            continue
        if rx2 > rx1 and ry2 > ry1 and rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
            return True
    return False


def geometry_in_preserve_regions(page: dict, geometry: dict | None) -> bool:
    """A geometry is preserved only when one region holds the majority of its area.

    The previous centre-point test let a small preserve region swallow long,
    slanted or multi-line objects whose lettering was mostly outside the region,
    silently skipping translation, rendering and editorial checks for them.
    """
    regions = page_preserve_regions(page)
    if not isinstance(geometry, dict) or not regions:
        return False
    try:
        gx1, gy1, gx2, gy2 = (float(geometry[k]) for k in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError):
        return False
    if gx2 <= gx1 or gy2 <= gy1:
        return False
    area = (gx2 - gx1) * (gy2 - gy1)
    for region in regions:
        if not isinstance(region, dict):
            continue
        try:
            rx1, ry1, rx2, ry2 = (float(region[k]) for k in ("x1", "y1", "x2", "y2"))
        except (KeyError, TypeError, ValueError):
            continue
        if rx2 <= rx1 or ry2 <= ry1:
            continue
        ix = min(gx2, rx2) - max(gx1, rx1)
        iy = min(gy2, ry2) - max(gy1, ry1)
        if ix > 0 and iy > 0 and (ix * iy) / area >= _PRESERVE_MIN_SHARE:
            return True
    return False


DIALOGUE_VISION_KINDS = frozenset({"speech", "dialogue", "narration", "thought", "shout", "system", "ui", "fragment"})


def is_active_speech_object(obj: dict) -> bool:
    """A text object that must be translated/rendered, not preserved as art.

    Preserve regions exist for non-speech artwork (titles, drawn SFX).
    An object with dialogue evidence — a dialogue vision kind or a
    non-empty translation — and no preserve disposition of its own is
    active speech: preserve geometry must never suppress it. Bubble
    evidence (verified balloon / bubble container) counts too (B4,
    night dig 4B): an sfx word lettered inside a balloon is dialogue
    content, and postprocess preserve regions swallowed 6/11 stress-4
    bubble sfx because this guard could not see them.
    """
    if not isinstance(obj, dict):
        return False
    if str(obj.get("editorial_disposition") or "").strip().lower() == "preserve":
        return False
    if str(obj.get("translation") or "").strip():
        return True
    if obj.get("verified_balloon") or str(
            obj.get("container") or "").strip().lower() in ("bubble", "spiky"):
        return True
    return str(obj.get("vision_kind") or "").strip().lower() in DIALOGUE_VISION_KINDS


def preserve_region_speech_conflicts(page: dict, region: dict) -> list[str]:
    """Ids of active speech objects a candidate preserve region would swallow.

    Objects already recorded as unletterable (render blockers / skipped
    at render) are exempt: preserving their source pixels is the
    intended restore outcome for text that cannot be lettered.
    """
    if not isinstance(page, dict):
        return []
    unletterable = {
        str(entry.get("object_id"))
        for entry in page.get("render_blockers") or []
        if isinstance(entry, dict) and entry.get("object_id")
    } | {str(oid) for oid in page.get("render_skipped_objects") or []}
    conflicts: list[str] = []
    for obj in page.get("text_objects") or []:
        if not isinstance(obj, dict) or not obj.get("id"):
            continue
        if str(obj["id"]) in unletterable:
            continue
        if is_active_speech_object(obj) and geometry_in_preserve_regions(
                {"preserve_regions": [region]}, obj.get("region")):
            conflicts.append(str(obj["id"]))
    return conflicts


def text_object_in_preserve_region(page: dict, obj: dict) -> bool:
    # Pure geometry: preserve regions restore raw pixels, so rendering
    # or seam-mirroring an object inside one would double-paint. Active
    # speech inside a preserve region is a conflict to surface as a
    # blocker (page_finish_blockers), not to render over the art.
    return geometry_in_preserve_regions(page, obj.get("region") if isinstance(obj, dict) else None)


def seam_preserve_plan(manifest: dict, page_index: int, regions: list[dict]) -> dict[int, list[dict]]:
    pages = manifest.get("pages") or []
    if not 0 <= page_index < len(pages):
        return {}
    plan: dict[int, list[dict]] = {}

    def add(idx: int, region: dict) -> None:
        if not 0 <= idx < len(pages):
            return
        page = pages[idx]
        if not isinstance(page, dict) or page.get("skipped") or page.get("process_required") or not page.get("clean"):
            return
        if geometry_in_preserve_regions(page, region):
            return
        bucket = plan.setdefault(idx, [])
        if region not in bucket:
            bucket.append(region)

    for region in regions:
        if isinstance(region, dict):
            add(page_index, dict(region))
    seeds = [
        obj for obj in pages[page_index].get("text_objects") or []
        if isinstance(obj, dict) and geometry_in_preserve_regions({"preserve_regions": regions}, obj.get("region"))
    ]
    seed_ids = {str(obj.get("id")) for obj in seeds}
    for obj in seeds:
        owner = obj.get("seam_owner")
        if not isinstance(owner, dict) or not isinstance(owner.get("page"), int):
            continue
        for target in pages[owner["page"]].get("text_objects") or []:
            if isinstance(target, dict) and str(target.get("id")) == str(owner.get("id")):
                if isinstance(target.get("region"), dict):
                    add(owner["page"], dict(target["region"]))
    for idx, page in enumerate(pages):
        if idx == page_index or not isinstance(page, dict):
            continue
        for obj in page.get("text_objects") or []:
            owner = obj.get("seam_owner") if isinstance(obj, dict) else None
            if (isinstance(owner, dict) and owner.get("page") == page_index
                    and str(owner.get("id")) in seed_ids and isinstance(obj.get("region"), dict)):
                add(idx, dict(obj["region"]))
    return plan


def subtract_regions_from_mask(mask: np.ndarray | None, regions) -> np.ndarray | None:
    if mask is None:
        return None
    result = np.ascontiguousarray(mask.copy())
    h, w = result.shape[:2]
    for region in regions or []:
        if not isinstance(region, dict):
            continue
        try:
            x1 = max(0, min(w, int(region["x1"])))
            y1 = max(0, min(h, int(region["y1"])))
            x2 = max(0, min(w, int(region["x2"])))
            y2 = max(0, min(h, int(region["y2"])))
        except (KeyError, TypeError, ValueError):
            continue
        if x2 > x1 and y2 > y1:
            result[y1:y2, x1:x2] = 0
    return result
