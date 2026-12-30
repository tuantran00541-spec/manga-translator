from __future__ import annotations

import re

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

# Strict non-story credit/watermark reads (Academy ch1 trace 2026-12-30).
# The loose waterfall watermark regex matches ordinary story words ("zero",
# "night", "void", "thunder"), so gates must not use it to exempt dialogue.
# This classifier only fires when the WHOLE read is a scanlator domain /
# brand, a Discord invite, a staff-credit line ("TL | NAME"), or a
# "read at ... fastest releases" promo -- text that is never story dialogue
# even when detector geometry puts it inside a bubble outline.
_SCANLATOR_BRANDS = (
    "asura|reaper|flame|luminous|void|omega|astral|leviatan|zero|kunmanga|"
    "toonily|manhuaplus|newtoki|thunder|vortex|rizz|demonic|night|hive"
)
_STRICT_WATERMARK_RES = (
    # brand + scans/comics/toons, optional TLD/path: ASURASCANS.COM, Asura Scans
    re.compile(
        rf"^(?:{_SCANLATOR_BRANDS})[\s_-]*(?:scans?|comics?|toons?)"
        r"(?:\.[a-z]{2,6})?(?:/\S*)?$", re.I),
    # any <name>scans/comics/toons domain: reaperscans.com, fooscans.net
    re.compile(r"^[a-z0-9-]+(?:scans?|comics?|toons?)\.[a-z]{2,6}(?:/\S*)?$", re.I),
    re.compile(r"^(?:https?://)?(?:www\.)?mangadex\.org(?:/\S*)?$", re.I),
    re.compile(r"^(?:https?://)?discord\.gg/\S+$", re.I),
    # invite sentence carrying a discord/short-domain link
    re.compile(r"^join\b.*\bdiscord\b.*(?:discord\.gg/|/discord\b)", re.I),
)
_CREDIT_ROLE_RE = re.compile(
    r"^(?:TL|PR|RD|TS|QC|CL|ED|RAW|CLEAN(?:ER)?|REDRAW(?:ER)?|TYPESET(?:TER)?|"
    r"TRANSLAT(?:OR|ION)|PROOFREAD(?:ER)?|EDITOR|STAFF)\s*[|:]\s*\S.*$",
    re.I,
)
_READ_AT_PROMO_RE = re.compile(
    r"^(?:read\s+at(?:\s+\S+){0,4}\s+)?for\s+the\s+fastest\s+releases?\b.*$"
    r"|^read\s+at(?:\s+\S+){0,4}\s+for\s+the\s+fastest\s+releases?\b.*$", re.I)


def is_non_story_credit_text(text: str) -> bool:
    """True only for whole-read scanlator watermark / staff-credit text."""
    cleaned = " ".join(str(text or "").split()).strip(" .")
    if not cleaned or len(cleaned) > 96:
        return False
    if cleaned.lower() == "read at":
        return True
    if _CREDIT_ROLE_RE.match(cleaned) or _READ_AT_PROMO_RE.match(cleaned):
        return True
    compact = re.sub(r"\s+", "", cleaned)
    return any(pattern.match(cleaned) or pattern.match(compact)
               for pattern in _STRICT_WATERMARK_RES)


def object_non_story_credit_text(obj: dict) -> bool:
    """Strict watermark/credit evidence on a manifest object read."""
    if not isinstance(obj, dict):
        return False
    return any(
        is_non_story_credit_text(str(obj.get(key) or ""))
        for key in ("source_read", "ocr_text", "translation_input_text")
    )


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
    # A strict watermark/credit read is non-story even when detector
    # geometry assigned it a bubble outline (ASURASCANS.COM at slice
    # bottoms, Academy ch1) or a promo line got translated: bubble
    # evidence/translation must not resurrect it as dialogue. A bubble
    # with no such read still blocks (worst-12).
    if object_non_story_credit_text(obj):
        return False
    if str(obj.get("translation") or "").strip():
        return True
    if obj.get("verified_balloon") or str(
            obj.get("container") or "").strip().lower() in ("bubble", "spiky"):
        return True
    kind = str(obj.get("vision_kind") or "").strip().lower()
    if kind == "fragment":
        # A fragment is active speech only with skipped-ink/bubble
        # evidence; plain fragment lettering is credit/art text.
        return bool(obj.get("i_t3_skipped_ink") or obj.get("i_t3_skipped_bubble"))
    return kind in DIALOGUE_VISION_KINDS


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
    from app.preserve_ink import clear_preserve_from_mask

    result = np.ascontiguousarray(mask.copy())
    return clear_preserve_from_mask(result, 0, 0, regions)
