from __future__ import annotations

import hashlib

from app.parameters import EDITORIAL_STORY_CANDIDATE_CONFIDENCE
from app.region_policy import (
    geometry_in_preserve_regions,
    object_non_story_credit_text,
    overlap_share,
    text_object_in_preserve_region,
)
from app.text_objects import UNTRANSLATED_DISPOSITION, ensure_page_text_objects, source_box_ids


EDITORIAL_DISPOSITIONS = frozenset(
    {"promote", "duplicate", "non_story", "noise", "preserve"}
)
EDITORIAL_DROP_DISPOSITIONS = frozenset(
    {"duplicate", "non_story", "noise", "preserve"}
)
CLEANUP_DISPOSITIONS = frozenset(
    {"manual_cleaned", "preserve_source", "false_positive", "covered_by_duplicate"}
)
STORY_SEMANTIC_TYPES = frozenset(
    {
        "speech_bubble",
        "dialogue",
        "free_text",
        "narration",
        "caption",
        "text",
        "system",
        "system_text",
        "title",
        "sfx",
    }
)
STORY_CLASS_NAMES = frozenset(
    {"text_comic", "text_free", "speech_bubble", "dialogue"}
)


def _norm(value) -> str:
    return str(value or "").strip().lower()


def _confidence(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def script_review_fingerprint(obj: dict) -> str:
    source = str(obj.get("ocr_text") or "")
    translation = str(obj.get("translation") or "")
    payload = f"{source}\0{translation}"
    if "source_read_conflict" in obj:
        payload += f"\0{obj.get('source_read') or ''}\0{obj['source_read_conflict']}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def script_review_is_current(obj: dict) -> bool:
    return bool(
        obj.get("script_reviewed")
        and str(obj.get("script_review_fingerprint") or "")
        == script_review_fingerprint(obj)
    )


def apply_script_review(page: dict, object_id: str, *, reviewed: bool) -> bool:
    obj = next(
        (
            item
            for item in (page.get("text_objects") or [])
            if isinstance(item, dict) and str(item.get("id") or "") == str(object_id)
        ),
        None,
    )
    if obj is None or obj.get("source_missing"):
        raise ValueError(f"Active text object not found: {object_id}")
    if reviewed:
        fingerprint = script_review_fingerprint(obj)
        changed = bool(
            obj.get("script_reviewed") is not True
            or obj.get("script_review_fingerprint") != fingerprint
        )
        obj["script_reviewed"] = True
        obj["script_review_fingerprint"] = fingerprint
        return changed
    changed = False
    if obj.pop("script_reviewed", None) is not None:
        changed = True
    if obj.pop("script_review_fingerprint", None) is not None:
        changed = True
    return changed


def apply_final_review(page: dict, *, approved: bool) -> bool:
    if approved:
        render_revision = int(page.get("render_revision") or 0)
        if render_revision <= 0 or not page.get("rendered"):
            raise ValueError("Page must be rendered before final approval")
        changed = (
            int(page.get("final_review_approved_render_revision") or 0)
            != render_revision
        )
        page["final_review_approved_render_revision"] = render_revision
        if page.get("chapter_coverage_checked") is False:
            changed |= page.get("chapter_coverage_approved_render_revision") != render_revision
            page["chapter_coverage_approved_render_revision"] = render_revision
        return changed
    coverage_revoked = page.pop("chapter_coverage_approved_render_revision", None) is not None
    return page.pop("final_review_approved_render_revision", None) is not None or coverage_revoked


def is_story_candidate(box: dict | None) -> bool:
    if not isinstance(box, dict):
        return False
    if box.get("manual") or _norm(box.get("origin")) == "manual":
        return False
    if box.get("overlap_context_only"):
        return False
    if _confidence(box.get("confidence")) < EDITORIAL_STORY_CANDIDATE_CONFIDENCE:
        return False

    semantic = _norm(box.get("semantic_type"))
    class_name = _norm(box.get("class_name"))
    role = _norm(box.get("source_role"))
    model = _norm(box.get("source_model"))
    return bool(
        semantic in STORY_SEMANTIC_TYPES
        or class_name in STORY_CLASS_NAMES
        or role == "text_segmenter"
        or "text_segmenter" in model
    )


def _reviewed_disposition(box: dict, refs: list[dict]) -> str | None:
    for item in [box, *refs]:
        if not isinstance(item, dict):
            continue
        disposition = _norm(item.get("editorial_disposition"))
        reviewed = bool(item.get("editorial_reviewed") or item.get("human_reviewed"))
        if disposition in EDITORIAL_DISPOSITIONS and reviewed:
            return disposition
    return None


def _cleanup_disposition(box: dict, refs: list[dict]) -> str | None:
    for item in [box, *refs]:
        if not isinstance(item, dict):
            continue
        disposition = _norm(item.get("cleanup_disposition"))
        reviewed = bool(item.get("cleanup_reviewed") or item.get("human_reviewed"))
        if disposition in CLEANUP_DISPOSITIONS and reviewed:
            return disposition
    return None


def _object_is_story_like(obj: dict, candidate_ids: set[str]) -> bool:
    if obj.get("verified_balloon") or _norm(obj.get("container")) in ("bubble", "spiky"):
        return True
    if _norm(obj.get("vision_kind")) == "sfx" and not object_non_story_credit_text(obj):
        return True
    semantic = _norm(obj.get("semantic_type"))
    if semantic in STORY_SEMANTIC_TYPES:
        return True
    return bool(source_box_ids(obj) & candidate_ids)


def _blocker(
    kind: str,
    page_index: int,
    *,
    box: dict | None = None,
    obj: dict | None = None,
    reason: str | None = None,
) -> dict:
    item = {"kind": kind, "page_index": int(page_index)}
    if isinstance(box, dict):
        if box.get("id"):
            item["box_id"] = str(box["id"])
        item["region"] = {
            key: box.get(key) for key in ("x1", "y1", "x2", "y2")
        }
        item["confidence"] = _confidence(box.get("confidence"))
        item["semantic_type"] = box.get("semantic_type")
        item["deferred_reason"] = box.get("deferred_reason")
    if isinstance(obj, dict) and obj.get("id"):
        item["object_id"] = str(obj["id"])
    if reason:
        item["reason"] = reason
    return item


def _append_blocker(blockers: list[dict], seen: set[tuple], item: dict) -> None:
    key = (
        item.get("kind"),
        item.get("page_index"),
        item.get("box_id"),
        item.get("object_id"),
        item.get("reason"),
        tuple((item.get("region") or {}).values()) if item["kind"] == "chapter_discovered_text" else None,
    )
    if key not in seen:
        seen.add(key)
        blockers.append(item)


def apply_review_disposition(
    page: dict,
    box_id: str,
    *,
    editorial_disposition: str | None = None,
    cleanup_disposition: str | None = None,
) -> bool:
    boxes = page.get("boxes") or []
    box = next(
        (
            item
            for item in boxes
            if isinstance(item, dict) and str(item.get("id") or "") == str(box_id)
        ),
        None,
    )
    if box is None:
        raise ValueError(f"Detector box not found: {box_id}")

    refs = [
        obj
        for obj in (page.get("text_objects") or [])
        if isinstance(obj, dict) and str(box_id) in source_box_ids(obj)
    ]
    changed = False

    if editorial_disposition is not None:
        disposition = _norm(editorial_disposition)
        if disposition == "unresolved":
            for item in [box, *refs]:
                if item.pop("editorial_disposition", None) is not None:
                    changed = True
                if item.pop("editorial_reviewed", None) is not None:
                    changed = True
        elif disposition not in EDITORIAL_DISPOSITIONS:
            raise ValueError(f"Invalid editorial disposition: {editorial_disposition}")
        elif disposition == "preserve" and any(
            str(obj.get("vision_kind") or "").strip().lower()
            in {"speech", "dialogue", "narration", "thought", "shout", "system", "ui", "fragment"}
            or str(obj.get("translation") or "").strip()
            or obj.get("verified_balloon")
            for obj in refs
        ):
            raise ValueError(
                "preserve disposition conflicts with speech object(s) on this box; "
                "translate or review them instead"
            )
        else:
            if box.get("editorial_disposition") != disposition:
                box["editorial_disposition"] = disposition
                changed = True
            if box.get("editorial_reviewed") is not True:
                box["editorial_reviewed"] = True
                changed = True
            box["human_reviewed"] = True

            if disposition == "promote":
                if box.get("ocr_eligible") is not True:
                    box["ocr_eligible"] = True
                    changed = True
                for key in ("human_review_drop", "human_review_origin", "story_role"):
                    if box.pop(key, None) is not None:
                        changed = True
                if box.pop("removed", None) is not None:
                    changed = True
                _, object_changed = ensure_page_text_objects(page)
                changed = object_changed or changed
                refs = [
                    obj
                    for obj in (page.get("text_objects") or [])
                    if isinstance(obj, dict) and str(box_id) in source_box_ids(obj)
                ]
                for obj in refs:
                    if obj.pop("source_missing", None) is not None:
                        changed = True
                    if obj.get("editorial_disposition") != "promote":
                        obj["editorial_disposition"] = "promote"
                        changed = True
                    obj["editorial_reviewed"] = True
                    obj["human_reviewed"] = True
                    if _norm(obj.get("reason")) == "human_review_non_story_duplicate_or_noise":
                        obj.pop("reason", None)
                        changed = True
            else:
                if box.get("ocr_eligible") is not False:
                    box["ocr_eligible"] = False
                    changed = True
                box["human_review_drop"] = True
                for obj in refs:
                    if obj.get("source_missing") is not True:
                        obj["source_missing"] = True
                        changed = True
                    if obj.get("editorial_disposition") != disposition:
                        obj["editorial_disposition"] = disposition
                        changed = True
                    obj["editorial_reviewed"] = True
                    obj["human_reviewed"] = True

                implied_cleanup = {
                    "duplicate": "covered_by_duplicate",
                    "non_story": "false_positive",
                    "noise": "false_positive",
                    "preserve": "preserve_source",
                }[disposition]
                if box.get("cleanup_disposition") != implied_cleanup:
                    box["cleanup_disposition"] = implied_cleanup
                    changed = True
                if box.pop("cleanup_review_clean_revision", None) is not None:
                    changed = True
                box["cleanup_reviewed"] = True

    if cleanup_disposition is not None:
        disposition = _norm(cleanup_disposition)
        if disposition == "unresolved":
            for item in [box, *refs]:
                if item.pop("cleanup_disposition", None) is not None:
                    changed = True
                if item.pop("cleanup_reviewed", None) is not None:
                    changed = True
                if item.pop("cleanup_review_clean_revision", None) is not None:
                    changed = True
        elif disposition not in CLEANUP_DISPOSITIONS:
            raise ValueError(f"Invalid cleanup disposition: {cleanup_disposition}")
        else:
            if box.get("cleanup_disposition") != disposition:
                box["cleanup_disposition"] = disposition
                changed = True
            if box.get("cleanup_reviewed") is not True:
                box["cleanup_reviewed"] = True
                changed = True
            if disposition == "manual_cleaned":
                clean_revision = int(page.get("clean_revision") or 0)
                if box.get("cleanup_review_clean_revision") != clean_revision:
                    box["cleanup_review_clean_revision"] = clean_revision
                    changed = True
            elif box.pop("cleanup_review_clean_revision", None) is not None:
                changed = True

    return changed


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


def editorial_preflight(
    manifest: dict,
    *,
    require_final_approval: bool = False,
) -> dict:
    blockers: list[dict] = []
    blocker_keys: set[tuple] = set()
    high_risk_regions: list[dict] = []
    story_candidate_count = 0
    resolved_candidate_count = 0
    script_review_required = bool(manifest.get("script_review_required"))
    final_review_required = bool(manifest.get("final_review_required"))

    pages = manifest.get("pages") or []
    for page_index, page in enumerate(pages):
        if not isinstance(page, dict) or page.get("skipped"):
            continue

        objects = [
            obj for obj in (page.get("text_objects") or []) if isinstance(obj, dict)
        ]
        for recovery in page.get("auto_restore_reviews") or []:
            if not isinstance(recovery, dict) or not geometry_in_preserve_regions(page, recovery.get("region")):
                continue
            if str(recovery.get("reason") or "") == "kept_art":
                continue
            ids = set(map(str, recovery.get("object_ids") or []))
            matched = [obj for obj in objects if str(obj.get("id")) in ids]
            if (ids and ids == {str(obj.get("id")) for obj in matched}
                    and all(obj.get("human_reviewed") and _norm(obj.get("editorial_disposition")) == "preserve"
                            for obj in matched)):
                continue
            _append_blocker(blockers, blocker_keys,
                            _blocker("auto_restore_unreviewed", page_index,
                                     obj=matched[0] if matched else None,
                                     reason="automatic raw restoration requires correction or explicit human preservation"))
        refs_by_box: dict[str, list[dict]] = {}
        for obj in objects:
            for box_id in source_box_ids(obj):
                refs_by_box.setdefault(box_id, []).append(obj)

        # One coverage blocker per page: a zero-box page is unchecked
        # BECAUSE it has zero boxes (record_chapter_coverage folds it
        # into chapter_coverage_checked=False), so emitting both kinds
        # double-counts one page (Academy ch1: 5 pages counted twice).
        zero_box_unresolved = _zero_box_issue_unresolved(page, objects)
        if zero_box_unresolved:
            _append_blocker(
                blockers,
                blocker_keys,
                _blocker(
                    "content_heavy_zero_box",
                    page_index,
                    reason="content-heavy page detected zero text boxes; "
                           "coverage unchecked, requires review for missed source text",
                ),
            )
        elif page.get("chapter_coverage_checked") is False and not (
                page.get("rendered") and page.get("render_revision")
                and page.get("chapter_coverage_approved_render_revision") == page["render_revision"]):
            _append_blocker(blockers, blocker_keys, _blocker(
                "chapter_coverage_unchecked", page_index, reason="review this slice for missed source text"))
        for region in _unresolved_chapter_regions(page, objects, refs_by_box):
            _append_blocker(blockers, blocker_keys, _blocker(
                "chapter_discovered_text", page_index, box=region,
                reason="unboxed source region needs lettering or an explicit editorial disposition"))

        cleaned_box_ids = {
            str(box.get("id"))
            for box in (page.get("boxes") or [])
            if isinstance(box, dict)
            and box.get("id")
            and not box.get("removed")
        }
        candidates = [
            box
            for box in (page.get("boxes") or [])
            if isinstance(box, dict) and is_story_candidate(box)
        ]
        candidate_ids = {
            str(box.get("id"))
            for box in candidates
            if box.get("id")
        }
        cleanup_resolved: dict[str, bool] = {}

        for box in candidates:
            story_candidate_count += 1
            box_id = str(box.get("id") or "")
            refs = refs_by_box.get(box_id, [])
            live_refs = [obj for obj in refs if not obj.get("source_missing")]
            in_preserve = geometry_in_preserve_regions(page, box)
            disposition = _reviewed_disposition(box, refs)

            accounted = bool(
                in_preserve
                or disposition in EDITORIAL_DROP_DISPOSITIONS
                or live_refs
            )
            if accounted:
                resolved_candidate_count += 1
            else:
                if disposition == "promote":
                    kind = "promote_missing_object"
                    reason = "explicit promote has no live text object"
                elif refs and all(obj.get("source_missing") for obj in refs):
                    kind = "implicit_drop_without_disposition"
                    reason = "source_missing/planner drop is not an editorial disposition"
                else:
                    kind = "unaccounted_story_candidate"
                    reason = "detector story candidate has no live object or reviewed disposition"
                _append_blocker(
                    blockers,
                    blocker_keys,
                    _blocker(kind, page_index, box=box, reason=reason),
                )

            cleanup = _cleanup_disposition(box, refs)
            cleanup_ok = bool(
                in_preserve
                or disposition in EDITORIAL_DROP_DISPOSITIONS
                or cleanup in CLEANUP_DISPOSITIONS
            )
            if cleanup == "manual_cleaned":
                current_clean_revision = int(page.get("clean_revision") or 0)
                reviewed_clean_revision = box.get("cleanup_review_clean_revision")
                cleanup_ok = bool(
                    cleanup_ok
                    and (
                        (
                            current_clean_revision <= 0
                            and reviewed_clean_revision is None
                        )
                        or (
                            reviewed_clean_revision is not None
                            and int(reviewed_clean_revision)
                            == current_clean_revision
                        )
                    )
                )
            if box_id:
                cleanup_resolved[box_id] = cleanup_ok

            cleanup_risk = bool(
                box.get("deferred_reason")
                or (box.get("needs_review") and not box.get("safe_to_inpaint"))
            )
            if cleanup_risk:
                high_risk_regions.append(
                    {
                        "page_index": page_index,
                        "box_id": box_id or None,
                        "region": {
                            key: box.get(key) for key in ("x1", "y1", "x2", "y2")
                        },
                        "confidence": _confidence(box.get("confidence")),
                        "semantic_type": box.get("semantic_type"),
                        "deferred_reason": box.get("deferred_reason"),
                        "cleanup_resolved": cleanup_ok,
                        "cleanup_disposition": cleanup,
                    }
                )
                if not cleanup_ok:
                    _append_blocker(
                        blockers,
                        blocker_keys,
                        _blocker(
                            "unresolved_cleanup_review",
                            page_index,
                            box=box,
                            reason="review-only story text requires explicit cleanup disposition",
                        ),
                    )

        checked_objects: set[str] = set()
        for obj in objects:
            # B4 (night dig 4B): preserve geometry resolves art, never
            # story-like bubble content — a swallowed bubble sfx keeps
            # its untranslated_object blocker.
            if obj.get("source_missing") or (
                text_object_in_preserve_region(page, obj)
                and not _object_is_story_like(obj, candidate_ids)
            ):
                continue
            # Strict watermark/credit read: non-story even in bubble
            # geometry; never an untranslated dialogue (Academy ch1).
            if object_non_story_credit_text(obj) and not str(
                    obj.get("translation") or "").strip():
                continue
            if obj.get("joined_into"):
                # The target existing proves nothing about the joined content:
                # verify the join actually carried the source boxes and text.
                unaccounted = _join_accounted_for(objects, obj, page)
                if unaccounted is None:
                    continue
                _append_blocker(
                    blockers,
                    blocker_keys,
                    _blocker(
                        "join_content_unaccounted",
                        page_index,
                        obj=obj,
                        reason=f"skipped joined object is not traceable: {unaccounted}",
                    ),
                )
                continue
            if obj.get("seam_owner"):
                # A mirror is only safe while its canonical owner is live and independent.
                unaccounted = _seam_mirror_accounted_for(pages, obj)
                if unaccounted is None:
                    continue
                _append_blocker(
                    blockers,
                    blocker_keys,
                    _blocker(
                        "seam_mirror_unaccounted",
                        page_index,
                        obj=obj,
                        reason=f"skipped seam mirror is not traceable: {unaccounted}",
                    ),
                )
                continue
            if obj.get("overlap_dropped"):
                # The duplicate was dropped in favour of a keeper: the keeper must
                # still exist and cover the dropped content.
                unaccounted = _overlap_drop_accounted_for(objects, obj, page)
                if unaccounted is None:
                    continue
                _append_blocker(
                    blockers,
                    blocker_keys,
                    _blocker(
                        "overlap_drop_unaccounted",
                        page_index,
                        obj=obj,
                        reason=f"skipped duplicate is not traceable: {unaccounted}",
                    ),
                )
                continue
            oid = str(obj.get("id") or "")
            if oid and oid in checked_objects:
                continue
            # A non-empty string is not proof that the requested language was produced.
            disposition = _reviewed_disposition({}, [obj])
            # Drawn SFX is reader content: a stale auto-preserve stamp without
            # human_reviewed must not exempt blank SFX here while finish_blockers blocks it.
            is_unreviewed_sfx_preserve = (
                disposition == "preserve"
                and _norm(obj.get("vision_kind")) == "sfx"
                and not obj.get("human_reviewed")
                and not object_non_story_credit_text(obj)
                and not str(obj.get("translation") or "").strip()
            )
            if disposition in EDITORIAL_DROP_DISPOSITIONS and not is_unreviewed_sfx_preserve:
                continue
            if obj.get("translation_language_issue") and not script_review_is_current(obj):
                from app.translation.vision import _filter_foreign_lines
                value = str(obj.get("translation") or "").strip()
                source = str(obj.get("source_read") or obj.get("ocr_text") or "")
                if value and _filter_foreign_lines(value, source).strip() != value:
                    _append_blocker(blockers, blocker_keys,
                                    _blocker("translation_language_unreviewed", page_index, obj=obj,
                                             reason="translation failed target-language validation"))
            if obj.get("partially_missing") and not script_review_is_current(obj):
                _append_blocker(blockers, blocker_keys, _blocker("partial_source_missing", page_index, obj=obj,
                                reason="one or more source fragments are missing; verify the complete utterance"))
            cleaned_missing_ocr = (
                bool(source_box_ids(obj) & cleaned_box_ids)
                and not str(obj.get("ocr_text") or "").strip()
                and not str(obj.get("translation") or "").strip()
                and not (
                    obj.get("translation_attempted")
                    and _norm(obj.get("vision_kind")) in {"uploader_ad"}
                    and not obj.get("verified_balloon")
                    and _norm(obj.get("container")) not in {"bubble", "spiky"}
                )
            )
            if not _object_is_story_like(obj, candidate_ids) and not cleaned_missing_ocr:
                continue
            if oid:
                checked_objects.add(oid)

            if (_norm(obj.get("editorial_disposition")) == UNTRANSLATED_DISPOSITION
                    and not str(obj.get("translation") or "").strip()):
                _append_blocker(
                    blockers,
                    blocker_keys,
                    _blocker(
                        "untranslated_object",
                        page_index,
                        obj=obj,
                        reason="text object was never translated (e.g. the slice ran out of budget); translate it or set a reviewed disposition before export",
                    ),
                )
                continue

            source_text = str(obj.get("ocr_text") or "").strip()
            translation = str(obj.get("translation") or "").strip()
            if "source_read_conflict" in obj and not script_review_is_current(obj):
                _append_blocker(blockers, blocker_keys, _blocker(
                    "source_read_conflict", page_index, obj=obj,
                    reason="OCR and vision source readings disagree; verify the source and translation"))
            if not source_text and not translation:
                _append_blocker(
                    blockers,
                    blocker_keys,
                    _blocker(
                        "story_object_missing_ocr",
                        page_index,
                        obj=obj,
                        reason="active story object has neither OCR source nor translation",
                    ),
                )
            elif source_text and not translation:
                _append_blocker(
                    blockers,
                    blocker_keys,
                    _blocker(
                        "untranslated_story_object",
                        page_index,
                        obj=obj,
                        reason="active story object has source text but no translation",
                    ),
                )
            elif source_text and translation:
                has_script_marker = bool(
                    obj.get("script_reviewed")
                    or obj.get("script_review_fingerprint")
                )
                if script_review_required or has_script_marker:
                    if not obj.get("script_reviewed"):
                        _append_blocker(
                            blockers,
                            blocker_keys,
                            _blocker(
                                "script_unreviewed",
                                page_index,
                                obj=obj,
                                reason="story translation has not been explicitly reviewed",
                            ),
                        )
                    elif not script_review_is_current(obj):
                        _append_blocker(
                            blockers,
                            blocker_keys,
                            _blocker(
                                "script_review_stale",
                                page_index,
                                obj=obj,
                                reason="OCR source or translation changed after script review",
                            ),
                        )

        if require_final_approval and final_review_required:
            render_revision = int(page.get("render_revision") or 0)
            approved_revision = int(
                page.get("final_review_approved_render_revision") or 0
            )
            if render_revision <= 0 or approved_revision != render_revision:
                _append_blocker(
                    blockers,
                    blocker_keys,
                    _blocker(
                        "final_review_stale",
                        page_index,
                        reason="final approval is missing or does not match the current render revision",
                    ),
                )

        # Residue joins its detector box by box_id first: annulus
        # (outside-box) regions sit NEXT TO their box, so an overlap join
        # can never match them -- that is how 49/53 Academy ch1 residue
        # blockers shipped confidence=0.0/semantic=null under a
        # "high-confidence" reason, collapsed to one per page. Aggregate
        # in-box + annulus entries of one box into one blocker carrying
        # the box's real confidence/semantic and the owning object.
        boxes_by_id = {
            str(box.get("id")): box
            for box in (page.get("boxes") or [])
            if isinstance(box, dict) and box.get("id")
        }
        residue_by_box: dict[str, dict] = {}
        residue_unboxed: list[dict] = []
        for region in page.get("residue_regions") or []:
            if not isinstance(region, dict) or (not is_story_candidate(region) and not region.get("reason")):
                continue
            if geometry_in_preserve_regions(page, region):
                continue
            match = boxes_by_id.get(str(region.get("box_id") or ""))
            if match is None:
                overlap_match = max(
                    candidates,
                    key=lambda box: overlap_share(region, box),
                    default=None,
                )
                if overlap_match is not None and overlap_share(region, overlap_match) >= 0.25:
                    match = overlap_match
            if match is None or not match.get("id"):
                residue_unboxed.append(region)
                continue
            bucket = residue_by_box.setdefault(
                str(match["id"]), {"box": match, "regions": []})
            bucket["regions"].append(region)
        for match_id, bucket in residue_by_box.items():
            match = bucket["box"]
            regions = bucket["regions"]
            refs = refs_by_box.get(match_id, [])
            cleanup = _cleanup_disposition(match, refs)
            resolved = bool(
                cleanup_resolved.get(match_id)
                or cleanup in CLEANUP_DISPOSITIONS
                # Preserved art (SFX/logo kept on purpose) is not residue;
                # a non_story watermark's residue is an erasure smear and
                # stays visible.
                or _reviewed_disposition(match, refs) == "preserve"
                or geometry_in_preserve_regions(page, match)
            )
            owner = next(
                (obj for obj in refs
                 if not obj.get("source_missing") and not obj.get("seam_owner")),
                refs[0] if refs else None,
            )
            high_risk_regions.append(
                {
                    "page_index": page_index,
                    "box_id": match_id,
                    "region": {
                        key: regions[0].get(key) for key in ("x1", "y1", "x2", "y2")
                    },
                    "confidence": _confidence(match.get("confidence")),
                    "semantic_type": match.get("semantic_type"),
                    "deferred_reason": "post_inpaint_text_residue",
                    "cleanup_resolved": resolved,
                    "cleanup_disposition": cleanup,
                }
            )
            if not resolved:
                item = _blocker(
                    "post_inpaint_text_residue",
                    page_index,
                    box=match,
                    obj=owner,
                    reason="retained source ink remains unresolved after clean",
                )
                item["region"] = {
                    key: regions[0].get(key) for key in ("x1", "y1", "x2", "y2")
                }
                item["residue_entries"] = len(regions)
                item["residue_reasons"] = sorted(
                    {str(r.get("reason") or "") for r in regions if r.get("reason")})
                _append_blocker(blockers, blocker_keys, item)
        for region in residue_unboxed:
            high_risk_regions.append(
                {
                    "page_index": page_index,
                    "box_id": None,
                    "region": {
                        key: region.get(key) for key in ("x1", "y1", "x2", "y2")
                    },
                    "confidence": None,
                    "semantic_type": region.get("semantic_type"),
                    "deferred_reason": "post_inpaint_text_residue",
                    "cleanup_resolved": False,
                    "cleanup_disposition": None,
                }
            )
            item = _blocker(
                "post_inpaint_text_residue",
                page_index,
                box=region,
                reason="post-clean residue remains unresolved (no detector box)",
            )
            # Unknown confidence is None, never a fabricated 0.0.
            item["confidence"] = None
            item.pop("box_id", None)
            _append_blocker(blockers, blocker_keys, item)

    return {
        "status": "PASS" if not blockers else "BLOCKED",
        "ok": not blockers,
        "story_candidate_count": story_candidate_count,
        "resolved_story_candidate_count": resolved_candidate_count,
        "blocker_count": len(blockers),
        "untranslated_count": sum(
            blocker.get("kind") in ("untranslated_story_object", "untranslated_object")
            for blocker in blockers
        ),
        "high_risk_region_count": len(high_risk_regions),
        "high_risk_regions": high_risk_regions,
        "script_review_required": script_review_required,
        "final_review_required": final_review_required,
        "blockers": blockers,
    }
