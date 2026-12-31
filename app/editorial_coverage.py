"""Chapter coverage recording and join/seam/overlap accounting helpers."""
from __future__ import annotations

from app.editorial_dispositions import (
    EDITORIAL_DROP_DISPOSITIONS,
    _norm,
    _object_is_story_like,
    _reviewed_disposition,
    is_story_candidate,
)
from app.region_policy import (
    geometry_in_preserve_regions,
    overlap_share,
    text_object_in_preserve_region,
)
from app.text_objects import source_box_ids


def _rect_or_none(region) -> list[int] | None:
    if not isinstance(region, dict):
        return None
    try:
        return [int(region[k]) for k in ("x1", "y1", "x2", "y2")]
    except (KeyError, TypeError, ValueError):
        return None


def _rect_covers(inside: list[int], covering: list[int], min_share: float) -> bool:
    ix = min(inside[2], covering[2]) - max(inside[0], covering[0])
    iy = min(inside[3], covering[3]) - max(inside[1], covering[1])
    if ix <= 0 or iy <= 0:
        return False
    own = max(1, (inside[2] - inside[0]) * (inside[3] - inside[1]))
    return (ix * iy) / own >= min_share


def _zero_box_issue_unresolved(page: dict, objects: list[dict] | None = None) -> bool:
    """True when content_heavy_zero_box is still active and unresolved on a page."""
    issues = page.get("detection_issues") or ()
    if "content_heavy_zero_box" not in issues:
        return False
    has_active_box = any(
        isinstance(box, dict) and not box.get("removed")
        for box in (page.get("boxes") or ())
    )
    if has_active_box:
        return False
    objs = objects if objects is not None else (page.get("text_objects") or ())
    has_active_obj = any(
        isinstance(obj, dict)
        and not obj.get("source_missing")
        and not obj.get("joined_into")
        and not obj.get("overlap_dropped")
        and not obj.get("seam_owner")
        for obj in objs
    )
    if has_active_obj:
        return False
    if any(isinstance(r, dict) for r in (page.get("preserve_regions") or ())):
        return False
    render_revision = int(page.get("render_revision") or 0)
    if (
        page.get("rendered")
        and render_revision > 0
        and int(page.get("final_review_approved_render_revision") or 0) == render_revision
    ):
        return False
    return True


def record_chapter_coverage(manifest: dict, report: dict) -> None:
    if "chapter_unchecked_slices" not in report and "chapter_unresolved_discovery" not in report:
        return
    unchecked = report.get("chapter_unchecked_slices") or []
    missed = report.get("chapter_unresolved_discovery") or {}
    if not isinstance(unchecked, list) or not isinstance(missed, dict):
        return
    manifest["chapter_coverage_recorded"] = True
    keys = ("x1", "y1", "x2", "y2")
    for number, page in enumerate(manifest.get("pages") or [], 1):
        if not isinstance(page, dict) or page.get("skipped"):
            continue
        if "chapter_unchecked_slices" in report:
            zero_box_unresolved = _zero_box_issue_unresolved(page)
            page["chapter_coverage_checked"] = (number not in unchecked) and (not zero_box_unresolved)
        for raw in missed.get(str(number)) or []:
            if not isinstance(raw, (tuple, list)) or len(raw) != 4 or any(type(v) is not int for v in raw):
                continue
            if raw[2] <= raw[0] or raw[3] <= raw[1]:
                continue
            region = dict(zip(keys, raw))
            regions = page.setdefault("chapter_discovered_regions", [])
            if region not in regions:
                regions.append(region)


def _unresolved_chapter_regions(page: dict, objects: list[dict], refs_by_box: dict[str, list[dict]]):
    approved = [
        _rect_or_none(obj.get("source_region") or obj.get("region"))
        for obj in objects
        if not (obj.get("source_missing") or obj.get("joined_into") or obj.get("overlap_dropped")
                or obj.get("seam_owner"))
        and (str(obj.get("translation") or "").strip()
             or _reviewed_disposition({}, [obj]) in EDITORIAL_DROP_DISPOSITIONS)
    ]
    approved.extend(
        _rect_or_none(box) for box in page.get("boxes") or [] if isinstance(box, dict)
        and _reviewed_disposition(box, refs_by_box.get(str(box.get("id")), [])) in EDITORIAL_DROP_DISPOSITIONS
    )
    for region in page.get("chapter_discovered_regions") or []:
        rect = _rect_or_none(region)
        if rect and not geometry_in_preserve_regions(page, region) and not any(
                area and _rect_covers(rect, area, .8) for area in approved):
            yield region


def _join_accounted_for(objects: list[dict], obj: dict, page: dict) -> str | None:
    """Verify a joined object's content is actually carried by its join target.

    The target merely existing is not proof: the merge that set ``joined_into``
    must have moved both the source boxes and the geometry into the target,
    otherwise the joined line's text silently disappears from the chapter.
    """
    target = next(
        (other for other in objects if str(other.get("id")) == str(obj.get("joined_into"))),
        None,
    )
    if target is None:
        return "join target is missing"
    if (target is obj or target.get("source_missing") or target.get("overlap_dropped")
            or target.get("seam_owner") or target.get("joined_into")
            or text_object_in_preserve_region(page, target)
            or _reviewed_disposition({}, [target]) in EDITORIAL_DROP_DISPOSITIONS):
        return "join target is itself inactive"
    refs = source_box_ids(obj)
    if refs and not refs.issubset(source_box_ids(target)):
        return "join target does not carry the joined object's source boxes"
    source = " ".join(_norm(obj.get("ocr_text") or obj.get("source_read")).split())
    target_sources = [
        " ".join(_norm(val).split())
        for val in (target.get("ocr_text"), target.get("source_read"))
        if _norm(val)
    ]
    if source and (not target_sources or not any(source in ts for ts in target_sources)):
        return "join target does not carry the joined source text"
    own_rect, target_rect = _rect_or_none(obj.get("region")), _rect_or_none(target.get("region"))
    if own_rect is not None and (target_rect is None or not _rect_covers(own_rect, target_rect, 0.9)):
        return "join target does not cover the joined region"
    if not str(target.get("translation") or "").strip():
        return "join target has no translation"
    return None


def _seam_mirror_accounted_for(pages: list, obj: dict) -> str | None:
    """A seam mirror is only accounted for by an independent, live canonical owner."""
    owner_ref = obj.get("seam_owner")
    if not isinstance(owner_ref, dict):
        return "seam mirror has no owner reference"
    owner_page = owner_ref.get("page")
    owner_id = str(owner_ref.get("id") or "")
    if not isinstance(owner_page, int) or not 0 <= owner_page < len(pages) or not owner_id:
        return "seam mirror owner reference is out of range"
    owner_page_dict = pages[owner_page]
    if not isinstance(owner_page_dict, dict) or owner_page_dict.get("skipped") or owner_page_dict.get("process_required"):
        return "seam mirror owner page is inactive"
    owner = next(
        (other for other in (owner_page_dict.get("text_objects") or [])
         if isinstance(other, dict) and str(other.get("id")) == owner_id),
        None,
    )
    if owner is None:
        return "seam mirror owner is missing"
    if (text_object_in_preserve_region(owner_page_dict, owner)
            or _reviewed_disposition({}, [owner]) in EDITORIAL_DROP_DISPOSITIONS
            or str(owner.get("vision_kind") or "").lower() in {"sfx", "uploader_ad", "fragment"}):
        return None
    if (owner.get("seam_owner") or owner.get("source_missing") or owner.get("overlap_dropped")
            or owner.get("joined_into")):
        return "seam mirror owner is itself inactive"
    value = str(owner.get("translation") or "").strip()
    mirror_value = str(obj.get("translation") or "").strip()
    if not value:
        # A story owner already has its own mandatory untranslated blocker;
        # do not count the same unresolved content twice.
        candidate_ids = {str(box.get("id")) for box in owner_page_dict.get("boxes") or []
                         if isinstance(box, dict) and box.get("id") and is_story_candidate(box)}
        if _object_is_story_like(owner, candidate_ids):
            return None
        return "seam mirror owner has no translation"
    if mirror_value and value != mirror_value:
        return "seam mirror conflicts with the current owner translation"
    # A blank automatic mirror is valid: the global renderer paints its owner
    # exactly once in source coordinates and distributes the pixels to both slices.
    return None


def _overlap_drop_accounted_for(objects: list[dict], obj: dict, page: dict) -> str | None:
    """A dropped duplicate must keep a surviving keeper covering its region."""
    from app.ai_mode.seams import _translations_duplicate

    own_rect = _rect_or_none(obj.get("letter_bounds") or obj.get("region"))
    own_text = str(obj.get("overlap_dropped_translation") or obj.get("auto_translation") or "").strip()
    keeper_id = str(obj.get("overlap_keeper_id") or "")
    if not own_text:
        return "dropped duplicate has no preserved translation evidence"
    for other in objects:
        if (not isinstance(other, dict) or other is obj
                or str(other.get("id")) == str(obj.get("id"))
                or other.get("source_missing") or other.get("joined_into")
                or other.get("overlap_dropped") or other.get("seam_owner")):
            continue
        if (keeper_id and str(other.get("id")) != keeper_id
                or text_object_in_preserve_region(page, other)
                or _reviewed_disposition({}, [other]) in EDITORIAL_DROP_DISPOSITIONS):
            continue
        value = str(other.get("translation") or "").strip()
        if not value:
            continue
        other_rect = _rect_or_none(other.get("letter_bounds") or other.get("region"))
        if (own_rect is not None and other_rect is not None and _rect_covers(own_rect, other_rect, 0.4)
                and (_norm(value) == _norm(own_text)
                     or (len(own_text) <= len(value) and _translations_duplicate(own_text, value)))):
            return None
    return "dropped duplicate has no surviving keeper that accounts for its content"

