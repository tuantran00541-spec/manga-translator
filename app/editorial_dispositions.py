from __future__ import annotations

import hashlib

from app.parameters import EDITORIAL_STORY_CANDIDATE_CONFIDENCE
from app.region_policy import object_non_story_credit_text
from app.text_objects import ensure_page_text_objects, source_box_ids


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
    if _norm(obj.get("editorial_disposition")) == "preserve" and obj.get("editorial_reviewed"):
        return False
    if _norm(obj.get("vision_kind")) in ("sfx", "title") and not str(obj.get("translation") or "").strip():
        return False
    if obj.get("verified_balloon") or _norm(obj.get("container")) in ("bubble", "spiky"):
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

