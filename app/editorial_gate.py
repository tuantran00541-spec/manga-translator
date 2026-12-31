"""Editorial preflight gate (re-exports dispositions and coverage helpers)."""
from __future__ import annotations

from app.editorial_coverage import (
    _join_accounted_for,
    _overlap_drop_accounted_for,
    _rect_covers,
    _rect_or_none,
    _seam_mirror_accounted_for,
    _unresolved_chapter_regions,
    _zero_box_issue_unresolved,
    record_chapter_coverage,
)
from app.editorial_dispositions import (
    CLEANUP_DISPOSITIONS,
    EDITORIAL_DISPOSITIONS,
    EDITORIAL_DROP_DISPOSITIONS,
    STORY_CLASS_NAMES,
    STORY_SEMANTIC_TYPES,
    _append_blocker,
    _blocker,
    _cleanup_disposition,
    _confidence,
    _norm,
    _object_is_story_like,
    _reviewed_disposition,
    apply_final_review,
    apply_review_disposition,
    apply_script_review,
    is_story_candidate,
    script_review_fingerprint,
    script_review_is_current,
)
from app.region_policy import (
    geometry_in_preserve_regions,
    object_non_story_credit_text,
    overlap_share,
    text_object_in_preserve_region,
)
from app.text_objects import UNTRANSLATED_DISPOSITION, ensure_page_text_objects, source_box_ids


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

