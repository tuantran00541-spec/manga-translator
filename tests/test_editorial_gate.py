from app.editorial_gate import (
    apply_final_review,
    apply_review_disposition,
    apply_script_review,
    editorial_preflight,
    is_story_candidate,
    record_chapter_coverage,
)


ROOT_BOX_ID = "box_5232e98aed3a4e1b"


def _root_box(**overrides):
    box = {
        "id": ROOT_BOX_ID,
        "origin": "detector",
        "x1": 0,
        "y1": 4193,
        "x2": 900,
        "y2": 4537,
        "confidence": 0.9258392453193665,
        "source_model": "kiuyha-tuned-1023.onnx",
        "source_role": "text_segmenter",
        "class_name": "text_comic",
        "semantic_type": "free_text",
        "safe_to_inpaint": False,
        "ocr_eligible": True,
        "needs_review": True,
        "deferred_reason": "box_width_limit",
    }
    box.update(overrides)
    return box


def _object(**overrides):
    obj = {
        "id": "text_5232e98aed3a4e1b",
        "source_boxes": [ROOT_BOX_ID],
        "semantic_type": "free_text",
        "region": {"x1": 0, "y1": 4193, "x2": 900, "y2": 4537},
        "ocr_text": "THE STRONGEST\nFIGHTERS FROM SIXTEEN\nWORLDS ARRIVE.",
        "translation": "NHỮNG CƯỜNG GIẢ MẠNH NHẤT\nTỪ MƯỜI SÁU THẾ GIỚI\nTỤ HỘI.",
        "source_missing": False,
    }
    obj.update(overrides)
    return obj


def _manifest(box=None, objects=None):
    return {
        "pages": [
            {
                "boxes": [box or _root_box()],
                "text_objects": list(objects or []),
                "preserve_regions": [],
                "skipped": False,
            }
        ]
    }


def _kinds(preflight):
    return {item["kind"] for item in preflight["blockers"]}


def test_real_p004_detector_candidate_is_high_risk_story_text():
    assert is_story_candidate(_root_box())


def test_unchecked_coverage_and_multiple_unboxed_regions_block_until_resolved():
    page = {"boxes": [], "text_objects": [], "rendered": True, "render_revision": 1}
    manifest = {"pages": [page]}
    record_chapter_coverage(manifest, {"chapter_unchecked_slices": [1],
        "chapter_unresolved_discovery": {"1": [[0, 0, 10, 10], [20, 20, 30, 30]]}})
    assert editorial_preflight(manifest)["blocker_count"] == 3

    assert apply_final_review(page, approved=True)
    assert editorial_preflight(manifest)["blocker_count"] == 2
    page["text_objects"].append(_object(source_boxes=[], semantic_type="text",
        region={"x1": 0, "y1": 0, "x2": 10, "y2": 10}))
    assert editorial_preflight(manifest)["blocker_count"] == 1
    page["preserve_regions"] = [{"x1": 20, "y1": 20, "x2": 30, "y2": 30}]
    assert editorial_preflight(manifest)["ok"]
    page["render_revision"] += 1
    assert _kinds(editorial_preflight(manifest)) == {"chapter_coverage_unchecked"}


def test_vision_ocr_conflict_requires_current_script_review():
    obj = _object(source_read="Vision text", source_read_conflict="OCR text")
    manifest = _manifest(_root_box(safe_to_inpaint=True, needs_review=False, deferred_reason=None), [obj])
    assert _kinds(editorial_preflight(manifest)) == {"source_read_conflict"}
    assert apply_script_review(manifest["pages"][0], obj["id"], reviewed=True)
    assert editorial_preflight(manifest)["ok"]
    obj["source_read"] = "Another reading"
    assert "source_read_conflict" in _kinds(editorial_preflight(manifest))


def test_real_p004_cannot_disappear_between_detector_and_final_gate():
    preflight = editorial_preflight(_manifest())

    assert preflight["status"] == "BLOCKED"
    assert preflight["story_candidate_count"] == 1
    assert "unaccounted_story_candidate" in _kinds(preflight)
    assert "unresolved_cleanup_review" in _kinds(preflight)
    assert preflight["high_risk_regions"][0]["box_id"] == ROOT_BOX_ID


def test_planner_skip_tombstone_is_not_a_human_editorial_disposition():
    box = _root_box(
        ocr_eligible=False,
        human_review_drop=True,
        human_reviewed=True,
        story_role="human_review_non_story_duplicate_or_noise",
    )
    tombstone = _object(
        ocr_text="",
        translation="",
        source_missing=True,
        origin="human_review_drop",
        human_reviewed=True,
        reason="human_review_non_story_duplicate_or_noise",
    )

    preflight = editorial_preflight(_manifest(box, [tombstone]))

    assert "implicit_drop_without_disposition" in _kinds(preflight)
    assert preflight["resolved_story_candidate_count"] == 0


def test_promoted_real_story_still_requires_cleanup_resolution():
    preflight = editorial_preflight(_manifest(objects=[_object()]))

    assert "unaccounted_story_candidate" not in _kinds(preflight)
    assert "untranslated_story_object" not in _kinds(preflight)
    assert "unresolved_cleanup_review" in _kinds(preflight)


def test_manual_cleaned_promoted_story_passes_end_to_end_preflight():
    box = _root_box(cleanup_disposition="manual_cleaned", cleanup_reviewed=True)
    preflight = editorial_preflight(_manifest(box, [_object()]))

    assert preflight["status"] == "PASS"
    assert preflight["blocker_count"] == 0
    assert preflight["resolved_story_candidate_count"] == 1


def test_explicit_non_story_disposition_is_auditable_and_resolved():
    manifest = _manifest(objects=[_object()])
    page = manifest["pages"][0]

    assert apply_review_disposition(
        page, ROOT_BOX_ID, editorial_disposition="non_story"
    )
    preflight = editorial_preflight(manifest)

    box = page["boxes"][0]
    obj = page["text_objects"][0]
    assert box["editorial_disposition"] == "non_story"
    assert box["cleanup_disposition"] == "false_positive"
    assert obj["source_missing"] is True
    assert preflight["status"] == "PASS"


def test_promote_reverses_legacy_planner_drop_without_granting_erase_authority():
    box = _root_box(
        ocr_eligible=False,
        human_review_drop=True,
        story_role="human_review_non_story_duplicate_or_noise",
    )
    tombstone = _object(source_missing=True, ocr_text="", translation="")
    manifest = _manifest(box, [tombstone])
    page = manifest["pages"][0]

    apply_review_disposition(page, ROOT_BOX_ID, editorial_disposition="promote")

    assert box["ocr_eligible"] is True
    assert box["safe_to_inpaint"] is False
    assert not box.get("human_review_drop")
    assert page["text_objects"][0].get("source_missing") is not True


def test_active_story_source_without_translation_blocks_final_export_preflight():
    box = _root_box(
        safe_to_inpaint=True,
        needs_review=False,
        deferred_reason=None,
    )
    obj = _object(translation="")

    preflight = editorial_preflight(_manifest(box, [obj]))

    assert "untranslated_story_object" in _kinds(preflight)


def test_overlap_dropped_duplicate_does_not_block_final_export_preflight():
    box = _root_box(
        safe_to_inpaint=True,
        needs_review=False,
        deferred_reason=None,
    )
    keeper = _object(translation="Ta sẽ không tha cho ngươi.")
    dropped = _object(
        id="text_dropped",
        translation="",
        overlap_dropped=True,
        auto_translation="Ta sẽ không tha cho ngươi.",
    )

    preflight = editorial_preflight(_manifest(box, [keeper, dropped]))

    assert preflight["status"] == "PASS"
    assert preflight["blocker_count"] == 0


def test_an_overlap_drop_without_a_surviving_keeper_blocks_the_preflight():
    box = _root_box(
        safe_to_inpaint=True,
        needs_review=False,
        deferred_reason=None,
    )
    dropped = _object(translation="", overlap_dropped=True)

    preflight = editorial_preflight(_manifest(box, [dropped]))

    assert "overlap_drop_unaccounted" in _kinds(preflight)


def test_a_joined_object_whose_target_lost_its_content_blocks_the_preflight():
    box = _root_box(
        safe_to_inpaint=True,
        needs_review=False,
        deferred_reason=None,
    )
    keeper = _object(translation="Chào mừng trở lại.")
    joined = _object(
        id="text_joined",
        joined_into="text_5232e98aed3a4e1b",
        source_boxes=["box_joined_source"],
        ocr_text="half a line",
        translation="",
    )

    preflight = editorial_preflight(_manifest(box, [keeper, joined]))

    assert "join_content_unaccounted" in _kinds(preflight)


def test_a_seam_mirror_without_a_live_owner_blocks_the_preflight():
    box = _root_box(
        safe_to_inpaint=True,
        needs_review=False,
        deferred_reason=None,
    )
    mirror = _object(
        id="text_mirror",
        seam_owner={"page": 0, "id": "text_gone"},
        translation="",
    )

    preflight = editorial_preflight(_manifest(box, [mirror]))

    assert "seam_mirror_unaccounted" in _kinds(preflight)


def test_a_seam_mirror_with_a_live_independent_owner_passes_the_preflight():
    box = _root_box(
        safe_to_inpaint=True,
        needs_review=False,
        deferred_reason=None,
    )
    owner = _object(id="text_owner", translation="Xin chào")
    mirror = _object(
        id="text_mirror",
        seam_owner={"page": 0, "id": "text_owner"},
        translation="Xin chào",
    )

    preflight = editorial_preflight(_manifest(box, [owner, mirror]))

    assert preflight["status"] == "PASS"
    assert preflight["blocker_count"] == 0


def test_preserve_region_is_an_explicit_resolution_surface():
    manifest = _manifest()
    manifest["pages"][0]["preserve_regions"] = [
        {"x1": 0, "y1": 4100, "x2": 900, "y2": 4540}
    ]

    preflight = editorial_preflight(manifest)

    assert preflight["status"] == "PASS"
    assert preflight["resolved_story_candidate_count"] == 1


def test_promote_repairs_missing_object_even_when_disposition_was_already_saved():
    box = _root_box(
        editorial_disposition="promote",
        editorial_reviewed=True,
        human_reviewed=True,
    )
    manifest = _manifest(box, [])
    page = manifest["pages"][0]

    changed = apply_review_disposition(
        page, ROOT_BOX_ID, editorial_disposition="promote"
    )

    assert changed is True
    assert len(page["text_objects"]) == 1
    assert page["text_objects"][0]["source_boxes"] == [ROOT_BOX_ID]


def test_manual_cleanup_resolution_expires_when_clean_revision_changes():
    box = _root_box()
    manifest = _manifest(box, [_object()])
    page = manifest["pages"][0]
    page["clean_revision"] = 3

    apply_review_disposition(
        page, ROOT_BOX_ID, cleanup_disposition="manual_cleaned"
    )
    assert editorial_preflight(manifest)["status"] == "PASS"

    page["clean_revision"] = 4
    preflight = editorial_preflight(manifest)
    assert "unresolved_cleanup_review" in _kinds(preflight)


def test_script_review_fingerprint_expires_after_translation_edit():
    box = _root_box(
        safe_to_inpaint=True,
        needs_review=False,
        deferred_reason=None,
    )
    manifest = _manifest(box, [_object()])
    manifest["script_review_required"] = True
    page = manifest["pages"][0]

    apply_script_review(
        page,
        "text_5232e98aed3a4e1b",
        reviewed=True,
    )
    assert editorial_preflight(manifest)["status"] == "PASS"

    page["text_objects"][0]["translation"] += "!"
    preflight = editorial_preflight(manifest)
    assert "script_review_stale" in _kinds(preflight)


def test_script_review_required_blocks_unreviewed_story_translation():
    box = _root_box(
        safe_to_inpaint=True,
        needs_review=False,
        deferred_reason=None,
    )
    manifest = _manifest(box, [_object()])
    manifest["script_review_required"] = True

    preflight = editorial_preflight(manifest)

    assert "script_unreviewed" in _kinds(preflight)


def test_final_review_is_bound_to_render_revision_and_only_blocks_export_stage():
    box = _root_box(
        safe_to_inpaint=True,
        needs_review=False,
        deferred_reason=None,
    )
    manifest = _manifest(box, [_object()])
    manifest["final_review_required"] = True
    page = manifest["pages"][0]
    page["rendered"] = True
    page["render_revision"] = 2

    assert editorial_preflight(manifest)["status"] == "PASS"
    assert "final_review_stale" in _kinds(
        editorial_preflight(manifest, require_final_approval=True)
    )

    apply_final_review(page, approved=True)
    assert editorial_preflight(
        manifest, require_final_approval=True
    )["status"] == "PASS"

    page["render_revision"] = 3
    preflight = editorial_preflight(
        manifest, require_final_approval=True
    )
    assert "final_review_stale" in _kinds(preflight)


def test_a_blank_the_reviewer_marked_non_story_does_not_block_export():
    box = _root_box(cleanup_disposition="manual_cleaned", cleanup_reviewed=True)
    blank = _object(ocr_text="", translation="", editorial_disposition="non_story", editorial_reviewed=True)
    assert "story_object_missing_ocr" not in _kinds(editorial_preflight(_manifest(box, [blank])))
    unreviewed = _object(ocr_text="", translation="")
    assert "story_object_missing_ocr" in _kinds(editorial_preflight(_manifest(box, [unreviewed])))


def test_legacy_untranslated_marker_does_not_block_after_translation():
    box = _root_box(cleanup_disposition="manual_cleaned", cleanup_reviewed=True)
    obj = _object(editorial_disposition="untranslated", translation="Bản dịch đã có")
    preflight = editorial_preflight(_manifest(box, [obj]))
    assert "untranslated_object" not in _kinds(preflight)
    assert obj["editorial_disposition"] == "untranslated"


def test_untranslated_marker_still_blocks_empty_translation():
    box = _root_box(cleanup_disposition="manual_cleaned", cleanup_reviewed=True)
    obj = _object(editorial_disposition="untranslated", translation=" ")
    assert "untranslated_object" in _kinds(editorial_preflight(_manifest(box, [obj])))


def test_translation_state_cleanup_does_not_clear_unrelated_dispositions():
    from app.text_objects import clear_resolved_untranslated

    blank = {"translation": "  ", "editorial_disposition": "untranslated"}
    reviewed = {"translation": "Bản dịch", "editorial_disposition": "non_story", "editorial_reviewed": True}
    assert not clear_resolved_untranslated(blank)
    assert blank["editorial_disposition"] == "untranslated"
    assert not clear_resolved_untranslated(reviewed)
    assert reviewed["editorial_disposition"] == "non_story"


def test_content_heavy_zero_box_page_cannot_self_clear_or_pass_preflight():
    page = {
        "boxes": [],
        "text_objects": [],
        "detection_issues": ["content_heavy_zero_box"],
        "rendered": True,
        "render_revision": 1,
    }
    manifest = {"pages": [page]}
    # Even when chapter_unchecked_slices is empty (0 boxes produced 0 waterfall items),
    # record_chapter_coverage must NOT clear chapter_coverage_checked for a content_heavy_zero_box page.
    record_chapter_coverage(manifest, {"chapter_unchecked_slices": []})
    assert page["chapter_coverage_checked"] is False
    kinds = _kinds(editorial_preflight(manifest))
    # One coverage blocker per page: zero-box implies unchecked, emitting
    # both kinds double-counted the page (Academy ch1 trace).
    assert kinds == {"content_heavy_zero_box"}

    # Resolving via final approval clears both gates at current render_revision.
    assert apply_final_review(page, approved=True)
    assert editorial_preflight(manifest)["ok"] is True


def test_cleaned_non_story_typed_box_with_empty_ocr_and_translation_blocks_export():
    # O-2: even if semantic_type/confidence prevented is_story_candidate, a safe_to_inpaint box
    # whose ink was erased with neither OCR source nor translation must not pass silently.
    cleaned_box = _root_box(
        confidence=0.15,
        semantic_type="unknown",
        class_name="unknown",
        source_role="unknown",
        source_model="unknown",
        safe_to_inpaint=True,
        needs_review=False,
        deferred_reason=None,
    )
    blank_obj = _object(
        semantic_type="unknown",
        ocr_text="",
        translation="",
    )
    assert "story_object_missing_ocr" in _kinds(editorial_preflight(_manifest(cleaned_box, [blank_obj])))

    # Academy ch5 flip: SFX is reader content; a cleaned SFX box with
    # no read and no translation blocks like any missing content.
    sfx_blank = _object(
        semantic_type="unknown",
        ocr_text="",
        translation="",
        translation_attempted=True,
        vision_kind="sfx",
        verified_balloon=False,
    )
    assert "story_object_missing_ocr" in _kinds(editorial_preflight(_manifest(cleaned_box, [sfx_blank])))


def test_bubble_sfx_inside_preserve_region_still_blocks_editorial():
    """B4 (night dig 4B): preserve geometry must not blind the editorial
    gate to a bubble sfx — 6/11 stress-4 bubble sfx lost their
    untranslated_object blocker this way."""
    box = _root_box(safe_to_inpaint=True, needs_review=False, deferred_reason=None)
    bubble_sfx = _object(
        vision_kind="sfx",
        container="bubble",
        verified_balloon=True,
        ocr_text="",
        source_read="SPLASH",
        translation="",
        editorial_disposition="untranslated",
        i_t3_skipped_bubble=True,
    )
    manifest = _manifest(box, [bubble_sfx])
    manifest["pages"][0]["preserve_regions"] = [
        {"x1": 0, "y1": 4100, "x2": 900, "y2": 4540}
    ]
    assert "untranslated_object" in _kinds(editorial_preflight(manifest))
