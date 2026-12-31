"""Finish-gate blockers, render-fit blocker recording, and processing-state fingerprints."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

from app.config import OUTPUT_DIR, PROCESSED_DIR
from app.logging_config import logger
from app.security import validate_managed_path


RENDER_FIT_FAILURE_GUARDS = frozenset({
    "balloon_overset",
    "placement_overset",
    "below_readable_floor",
    "below_source_floor",
    "skipped_collision",
    "placement_outside_bounds",
    "no_visible_ink",
    "low_render_contrast",
    "placement_unverified",
    "invalid_geometry",
    "uncleaned_source_box",
})


def collect_render_fit_blockers(
    skipped_objects,
    layout_issue_types,
) -> list[dict]:
    """Single-source I-R3 blocker collector across render_commit, AI mode, and export."""
    issues = layout_issue_types or {}
    seen: set[str] = set()
    blockers: list[dict] = []
    for oid in skipped_objects or []:
        oid_s = str(oid)
        if not oid_s or oid_s in seen:
            continue
        seen.add(oid_s)
        blockers.append({
            "object_id": oid_s,
            "reason": str(issues.get(oid_s) or "render_fit_failed"),
        })
    for oid, issue in issues.items():
        oid_s = str(oid)
        if not oid_s or oid_s in seen:
            continue
        if str(issue) in RENDER_FIT_FAILURE_GUARDS:
            seen.add(oid_s)
            blockers.append({"object_id": oid_s, "reason": str(issue)})
    return blockers


def record_render_fit_blockers(
    page: dict,
    blockers: list[dict],
    *,
    page_index: int | None = None,
) -> list[dict]:
    """I-R3: record placement-fit failures as blockers on the page.

    Each blocker is ``{object_id, reason, region?}``. The page keeps a
    ``render_blockers`` list (one entry per object, latest reason wins),
    each object carries ``render_blocker`` + ``needs_review``, and the
    page is flagged for review. Source pixels are never restored here.
    """
    by_id: dict[str, dict] = {}
    for entry in page.get("render_blockers") or []:
        if isinstance(entry, dict) and entry.get("object_id"):
            by_id[str(entry["object_id"])] = entry
    objects = {
        str(obj.get("id")): obj
        for obj in page.get("text_objects") or []
        if isinstance(obj, dict) and obj.get("id")
    }
    recorded: list[dict] = []
    for blocker in blockers or []:
        if not isinstance(blocker, dict):
            continue
        object_id = str(blocker.get("object_id") or blocker.get("id") or "")
        if not object_id:
            continue
        reason = str(blocker.get("reason") or "render_fit_failed")
        entry = {
            "object_id": object_id,
            "reason": reason,
            "kind": "render_fit",
        }
        if page_index is not None:
            entry["page_index"] = int(page_index)
        region = blocker.get("region")
        obj = objects.get(object_id)
        if not isinstance(region, dict) and obj is not None:
            region = obj.get("region")
        if isinstance(region, dict):
            entry["region"] = {
                k: int(region[k]) for k in ("x1", "y1", "x2", "y2") if k in region
            }
        by_id[object_id] = entry
        recorded.append(entry)
        if obj is not None:
            obj["render_blocker"] = reason
            obj["needs_review"] = True
    if by_id:
        page["render_blockers"] = [by_id[key] for key in sorted(by_id)]
        page["needs_review"] = True
    return recorded


def clear_render_fit_blockers(page: dict, object_ids=None) -> None:
    """Clear I-R3 blockers (all, or only ``object_ids``) after a clean fit."""
    if object_ids is None:
        page.pop("render_blockers", None)
        for obj in page.get("text_objects") or []:
            if isinstance(obj, dict):
                obj.pop("render_blocker", None)
        return
    clear = {str(oid) for oid in object_ids}
    kept = [
        entry for entry in page.get("render_blockers") or []
        if isinstance(entry, dict) and str(entry.get("object_id")) not in clear
    ]
    if kept:
        page["render_blockers"] = kept
    else:
        page.pop("render_blockers", None)
    for obj in page.get("text_objects") or []:
        if isinstance(obj, dict) and str(obj.get("id")) in clear:
            obj.pop("render_blocker", None)


def _is_inactive_object(obj: dict) -> bool:
    """Objects that render nothing themselves; every completeness loop
    must skip the same set or a joined/dropped object's stale fields
    block a page its owner already covers."""
    return bool(
        obj.get("source_missing")
        or obj.get("joined_into")
        or obj.get("overlap_dropped")
        or obj.get("seam_owner")
        or obj.get("removed")
    )


def page_finish_blockers(
    page: dict,
    page_index: int,
    *,
    rendered_current=None,
    target_lang: str | None = None,
) -> list[dict]:
    """I-J1 blockers for one page: stale/unrendered render or fit blockers."""
    blockers: list[dict] = []
    if not isinstance(page, dict) or page.get("skipped"):
        return blockers
    clean_revision = int(page.get("clean_revision") or 0)
    render_revision = int(page.get("render_revision") or 0)
    rendered_clean = page.get("rendered_clean_revision")
    if not page.get("rendered"):
        blockers.append({
            "kind": "render_stale",
            "page_index": int(page_index),
            "reason": "rendered_false",
            "clean_revision": clean_revision,
            "render_revision": render_revision,
        })
    elif rendered_clean is not None and clean_revision > int(rendered_clean or 0):
        blockers.append({
            "kind": "render_stale",
            "page_index": int(page_index),
            "reason": "clean_newer_than_render",
            "clean_revision": clean_revision,
            "render_revision": render_revision,
            "rendered_clean_revision": int(rendered_clean or 0),
        })
    elif clean_revision > render_revision and (
        rendered_current is None or not rendered_current(page_index, page)
    ):
        blockers.append({
            "kind": "render_stale",
            "page_index": int(page_index),
            "reason": "clean_newer_than_render",
            "clean_revision": clean_revision,
            "render_revision": render_revision,
        })
    elif rendered_current is not None and not rendered_current(page_index, page):
        blockers.append({
            "kind": "render_stale",
            "page_index": int(page_index),
            "reason": "render_signature_stale",
            "clean_revision": clean_revision,
            "render_revision": render_revision,
        })
    if page.get("process_required"):
        blockers.append({
            "kind": "process_required",
            "page_index": int(page_index),
            "reason": "page_not_processed",
        })
    for entry in page.get("render_blockers") or []:
        if isinstance(entry, dict):
            blockers.append({
                "kind": "render_fit",
                "page_index": int(page_index),
                "object_id": entry.get("object_id"),
                "reason": entry.get("reason") or "render_fit_failed",
            })
    if not page.get("render_blockers"):
        for oid in page.get("render_skipped_objects") or []:
            blockers.append({
                "kind": "render_fit",
                "page_index": int(page_index),
                "object_id": str(oid),
                "reason": "render_skipped",
            })
    # Preserve conflict: an active speech object inside a preserve
    # region renders nothing (raw pixels restored) and is invisible to
    # every completeness guard. Surface it as a blocker instead of a
    # silent blank (night dig 2A P8; BB1 p146 witness).
    from app.region_policy import geometry_in_preserve_regions, is_active_speech_object

    from app.bubble_evidence import has_bubble_evidence as _has_bubble

    for obj in page.get("text_objects") or []:
        if not isinstance(obj, dict) or not obj.get("id"):
            continue
        # Preserved credit fragments are the intended preserve outcome,
        # not swallowed speech (Academy ch1 p96 staff credits).
        if (str(obj.get("vision_kind") or "").strip().lower() == "fragment"
                and not _has_bubble(obj)
                and not obj.get("i_t3_skipped_bubble")
                and not str(obj.get("translation") or "").strip()):
            continue
        if is_active_speech_object(obj) and geometry_in_preserve_regions(page, obj.get("region")):
            blockers.append({
                "kind": "preserve_conflict",
                "page_index": int(page_index),
                "object_id": str(obj["id"]),
                "reason": "speech_object_inside_preserve_region",
            })

    # I-T3: dialogue bubble objects with source ink/text must never finish silently untranslated.
    # Worst-12 trace (2026-12-29): stored auto-stamps (hallucination_blocked /
    # non_story disposition) exempted verified-bubble dialogue whose source
    # clean had already erased, shipping blank bubbles with zero blockers.
    # Re-derive from bubble evidence instead of trusting the stamp: only a
    # human-reviewed disposition exempts a bubble-evidence object.
    from app.bubble_evidence import has_bubble_evidence, has_source_ink

    from app.region_policy import object_non_story_credit_text

    for obj in page.get("text_objects") or []:
        if not isinstance(obj, dict) or _is_inactive_object(obj):
            continue
        # Strict watermark/credit read (ASURASCANS.COM, TL | NAME): never
        # dialogue, even inside bubble geometry (Academy ch1: 17 fake
        # untranslated). A bubble with no such read still blocks below.
        if object_non_story_credit_text(obj):
            continue
        bubble_evidence = has_bubble_evidence(obj)
        disposition = str(obj.get("editorial_disposition") or "").strip().lower()
        # Blank SFX is missing reader content, not artwork (Academy ch5:
        # 21/30 SFX auto-preserved blank, zero blockers). Only a human-
        # reviewed preserve exempts; the old policy's self-signed
        # editorial_reviewed stamp does not. Strict credit reads were
        # already exempted above.
        if (
            str(obj.get("vision_kind") or "").strip().lower() == "sfx"
            and not obj.get("human_reviewed")
            and not str(obj.get("translation") or "").strip()
            and (
                str(obj.get("source_read") or obj.get("ocr_text") or "").strip()
                or has_source_ink(obj, str(obj.get("ocr_text") or ""))
                or bubble_evidence
            )
        ):
            blockers.append({
                "kind": "dialogue_missing_translation",
                "page_index": int(page_index),
                "object_id": str(obj.get("id") or ""),
                "reason": "SFX has source text/ink but empty translation",
            })
            continue
        auto_exempt = bool(obj.get("hallucination_blocked")) or disposition in {
            "duplicate", "non_story", "noise", "preserve",
        }
        if auto_exempt and (not bubble_evidence or obj.get("human_reviewed")):
            continue
        is_bubble = bubble_evidence
        cur_vk = str(obj.get("vision_kind") or "").strip().lower()
        # Fragment stays dialogue-visible: a misclassified fragment with
        # source ink must block (I-T3+). Only preserved fragment lettering
        # (staff credits inside a preserve region, pixels visible) and
        # strict credit reads (above) are exempt.
        is_dialogue = cur_vk in {"speech", "dialogue", "thought", "shout", "narration", "system", "ui", "fragment"}
        if (cur_vk == "fragment" and not is_bubble
                and not obj.get("i_t3_skipped_bubble")
                and str(obj.get("review_reason") or "") != "missing_translation"
                and geometry_in_preserve_regions(page, obj.get("region"))):
            continue
        # B3a: a readable chapter title flagged title_untranslated stays
        # visible until a human dispositions it, but it is a lettering
        # POLICY decision, not missing dialogue (Academy ch1 title logos
        # counted as dialogue loss). Ledger severity: policy_pending.
        is_title_untranslated = bool(obj.get("title_untranslated"))
        if not is_bubble and not is_dialogue and not is_title_untranslated:
            continue
        has_source = bool(
            obj.get("verified_balloon")
            or has_source_ink(obj, str(obj.get("ocr_text") or ""))
            or obj.get("i_t3_skipped_bubble")
            or obj.get("i_t3_skipped_ink")
            or is_title_untranslated
        )
        if has_source and not str(obj.get("translation") or "").strip():
            blockers.append({
                "kind": ("title_policy_pending" if is_title_untranslated
                         else "dialogue_missing_translation"),
                "page_index": int(page_index),
                "object_id": str(obj.get("id") or ""),
                "reason": (
                    "readable chapter title kept as source art pending a "
                    "lettering policy decision (B3a)"
                    if is_title_untranslated
                    else "bubble dialogue has source text/ink but empty translation (I-T3)"
                ),
            })

    # Worst-12 trace: a non-empty translation is not proof of the target
    # language. Old data carried a Chinese translation for a vi chapter
    # with no translation_language_issue flag, and every gate trusted the
    # flag. Re-derive with the same leak check used at write time -- but
    # only when the target language is actually known (per-object or
    # chapter field / explicit caller). Defaulting unknown to "vi"
    # false-blocked old English chapters created before the chapter
    # field existed; a stored language-issue flag (written against the
    # real settings at translation time) still blocks either way.
    from app.translation.vision import is_untranslated_leak

    for obj in page.get("text_objects") or []:
        if not isinstance(obj, dict) or _is_inactive_object(obj):
            continue
        if obj.get("human_reviewed"):
            continue
        translation = str(obj.get("translation") or "").strip()
        if not translation:
            continue
        effective_lang = str(
            obj.get("translation_target_lang") or target_lang or ""
        ).strip().lower() or None
        stored_issue = bool(obj.get("translation_language_issue")) and (
            effective_lang is None or effective_lang in {"vi", "vie", "vietnamese"}
        )
        if stored_issue or (
            effective_lang is not None
            and is_untranslated_leak(
                translation,
                str(obj.get("source_read") or obj.get("ocr_text") or ""),
                target_lang=effective_lang,
            )
        ):
            blockers.append({
                "kind": "translation_language",
                "page_index": int(page_index),
                "object_id": str(obj.get("id") or ""),
                "reason": "translation failed target-language validation (re-derived)",
            })

    # Worst-12 trace: retained source ink under an object that HAS a
    # translation renders as garble (new glyphs painted over leftover
    # source glyphs). Blank SFX residue also blocks (SFX is reader
    # content since the Academy ch5 flip) unless a human reviewed the
    # preserve; other blank objects' residue stays artwork.
    from app.text_objects import source_box_ids

    objects_by_suffix = {}
    for obj in page.get("text_objects") or []:
        if isinstance(obj, dict) and obj.get("id"):
            oid = str(obj["id"])
            objects_by_suffix[oid] = obj
            objects_by_suffix[oid.removeprefix("text_")] = obj
            for sbid in source_box_ids(obj):
                objects_by_suffix[sbid] = obj
                objects_by_suffix[sbid.removeprefix("box_")] = obj
    # One blocker per object: the in-box entry and the annulus
    # (outside-box) entry of the same box are one retained-ink problem,
    # not two (Academy ch1: 82 entries for 65 objects, 17 exact dupes).
    retained_by_object: dict[str, dict] = {}
    for entry in page.get("residue_regions") or []:
        if not isinstance(entry, dict):
            continue
        if not str(entry.get("reason") or "").startswith("retained_source_ink"):
            continue
        box_id = str(entry.get("box_id") or "")
        obj = objects_by_suffix.get(box_id) or objects_by_suffix.get(
            box_id.removeprefix("box_")
        )
        if obj is None:
            continue
        if not str(obj.get("translation") or "").strip():
            if not (
                str(obj.get("vision_kind") or "").strip().lower() == "sfx"
                and not obj.get("human_reviewed")
            ):
                continue
        if obj.get("human_reviewed"):
            continue
        oid = str(obj.get("id") or "")
        blocker = retained_by_object.get(oid)
        if blocker is None:
            blocker = {
                "kind": "retained_source_ink",
                "page_index": int(page_index),
                "object_id": oid,
                "reason": "retained source ink under rendered translation",
                "residue_entries": 0,
                "residue_reasons": [],
            }
            retained_by_object[oid] = blocker
            blockers.append(blocker)
        blocker["residue_entries"] += 1
        reason = str(entry.get("reason") or "")
        if reason not in blocker["residue_reasons"]:
            blocker["residue_reasons"].append(reason)
    return blockers


def finish_blockers(
    manifest: dict,
    *,
    expected_page_count: int | None = None,
    rendered_current=None,
) -> list[dict]:
    """I-J1: every reason this chapter must not finish clean."""
    pages = manifest.get("pages") or []
    active_count = sum(1 for p in pages if isinstance(p, dict) and not p.get("skipped"))
    blockers: list[dict] = []
    if expected_page_count is not None and int(expected_page_count) not in (len(pages), active_count):
        blockers.append({
            "kind": "stage_count_mismatch",
            "page_index": -1,
            "reason": f"stage_count={int(expected_page_count)} manifest_count={len(pages)} active_count={active_count}",
        })
    # Unknown (pre-field chapter) stays unknown: page_finish_blockers
    # skips the re-derived language check instead of assuming "vi".
    target_lang = str(manifest.get("translation_target_lang") or "").strip() or None
    for page_index, page in enumerate(pages):
        blockers.extend(
            page_finish_blockers(
                page, page_index,
                rendered_current=rendered_current, target_lang=target_lang,
            )
        )
    return blockers


def enforce_finish_gate(
    manifest: dict,
    *,
    rerender=None,
    expected_page_count: int | None = None,
    rendered_current=None,
) -> list[dict]:
    """I-J1 gate: re-render stale pages once, then report what still blocks.

    ``rerender(page_index)`` re-renders one page against the live manifest
    (it must reload/mutate the on-disk manifest itself); after the single
    retry round the caller reloads the manifest and re-checks. Returns the
    blockers computed before any retry when no rerender is supplied, and
    the stale page indices are exposed via the returned blockers.
    """
    blockers = finish_blockers(
        manifest,
        expected_page_count=expected_page_count,
        rendered_current=rendered_current,
    )
    if rerender is None:
        return blockers
    stale_pages = sorted({
        int(b["page_index"]) for b in blockers
        if b.get("kind") == "render_stale" and int(b.get("page_index", -1)) >= 0
    })
    for page_index in stale_pages:
        try:
            rerender(page_index)
        except Exception as exc:
            logger.warning(
                "I-J1 finish-gate re-render failed for page {}: {}", page_index, exc
            )
    return blockers


def _get_manual_mask_state(
    processed_dir: Path, img_path: Path, *, force_lama: bool = False
) -> tuple[bool, int, int]:
    if not img_path.name:
        return (False, 0, 0)
    prefix = "manual_lama_mask" if force_lama else "manual_mask"
    mask_path = processed_dir / f"{prefix}_{img_path.name}"
    try:
        st = mask_path.stat()
        return (True, st.st_mtime_ns, st.st_size)
    except OSError:
        return (False, 0, 0)


def capture_processing_state(manifest: dict, page_index: int, processed_dir: Path) -> dict | None:
    pages = manifest.get("pages", [])
    if page_index < 0 or page_index >= len(pages):
        return None
    page = pages[page_index]
    img_path = Path(page.get("original", ""))
    return {
        "original": page.get("original"),
        "clean_revision": page.get("clean_revision", 0),
        "skipped": page.get("skipped", False),
        "process_required": bool(page.get("process_required", False)),
        "preserve_regions": copy.deepcopy(page.get("preserve_regions", [])),
        "boxes": copy.deepcopy(page.get("boxes", [])),
        "manual_mask": page.get("manual_mask"),
        "manual_lama_mask": page.get("manual_lama_mask"),
        "disk_mask_state": _get_manual_mask_state(processed_dir, img_path),
        "disk_lama_mask_state": _get_manual_mask_state(
            processed_dir, img_path, force_lama=True
        ),
    }


def is_processing_state_current(
    manifest: dict, page_index: int, snapshot: dict | None, processed_dir: Path
) -> bool:
    if snapshot is None:
        return False
    current = capture_processing_state(manifest, page_index, processed_dir)
    return current == snapshot


def stale_clean_by_fingerprint(manifest: dict, current_fingerprint: str) -> list[int]:
    """Return page indices whose recorded clean_pipeline_fingerprint differs from current."""
    stale: list[int] = []
    for idx, page in enumerate(manifest.get("pages") or []):
        if not isinstance(page, dict) or page.get("skipped") or not page.get("clean"):
            continue
        recorded = str(page.get("clean_pipeline_fingerprint") or "").strip()
        if recorded and recorded != current_fingerprint:
            stale.append(idx)
    return stale

