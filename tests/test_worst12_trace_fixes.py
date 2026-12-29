"""Worst-12 Decision2 trace fixes (2026-12-29).

Each test reproduces a defect that shipped silently after 7c1fadac2:
verified-bubble dialogue stamped watermark/non_story with empty
translation, a Chinese translation for a Vietnamese target with no
language flag, and retained source ink under a rendered translation.
"""
from app.manifest_utils import page_finish_blockers


def _page(objects, **page_kw):
    page = {
        "rendered": True,
        "clean_revision": 1,
        "render_revision": 1,
        "rendered_clean_revision": 1,
        "text_objects": objects,
    }
    page.update(page_kw)
    return page


def _kinds(page, target_lang=None):
    return [b["kind"] for b in page_finish_blockers(page, 0, target_lang=target_lang)]


def test_verified_bubble_watermark_stamp_does_not_exempt_empty_dialogue():
    # genius2 p27/p11: verified balloon, clean erased the source, empty
    # translation, auto-stamped skip/watermark/non_story.
    obj = {
        "id": "text_lobe",
        "verified_balloon": True,
        "container": "box",
        "vision_kind": "skip",
        "translation": "",
        "source_cap_px": 45,
        "hallucination_blocked": "watermark",
        "editorial_disposition": "non_story",
        "editorial_reviewed": True,
    }
    assert "dialogue_missing_translation" in _kinds(_page([obj]))


def test_human_reviewed_preserve_still_exempts_verified_bubble():
    obj = {
        "id": "text_lobe",
        "verified_balloon": True,
        "container": "bubble",
        "translation": "",
        "source_cap_px": 45,
        "editorial_disposition": "preserve",
        "human_reviewed": True,
    }
    assert "dialogue_missing_translation" not in _kinds(_page([obj]))


def test_non_bubble_watermark_stamp_still_exempt():
    obj = {
        "id": "text_wm",
        "container": "box",
        "vision_kind": "skip",
        "translation": "",
        "hallucination_blocked": "watermark",
        "editorial_disposition": "non_story",
    }
    assert _kinds(_page([obj])) == []


def test_chinese_translation_for_vi_target_blocks_without_flag():
    # genius1 p5: translation stored in Chinese, target vi, no
    # translation_language_issue flag (old data) -> gate must re-derive.
    obj = {
        "id": "text_zh",
        "verified_balloon": True,
        "container": "bubble",
        "translation": "万岁新晋者!",
        "source_read": "LONG LIVE THE NEW ASCENDANT!",
    }
    assert "translation_language" in _kinds(_page([obj]), target_lang="vi")


def test_vietnamese_translation_no_language_blocker():
    obj = {
        "id": "text_vi",
        "verified_balloon": True,
        "container": "bubble",
        "translation": "Vạn tuế tân tấn giả!",
        "source_read": "LONG LIVE THE NEW ASCENDANT!",
    }
    assert "translation_language" not in _kinds(_page([obj]), target_lang="vi")


def test_retained_source_ink_under_rendered_translation_blocks():
    # genius1 p27: residue retained_source_ink on a box whose object has
    # a translation -> render paints over leftover glyphs (garble).
    obj = {
        "id": "text_garble",
        "translation": "??!",
        "source_read": "??!",
        "region": {"x1": 278, "y1": 1420, "x2": 465, "y2": 1563},
    }
    page = _page(
        [obj],
        residue_regions=[{
            "x1": 278, "y1": 1420, "x2": 465, "y2": 1563,
            "box_id": "box_garble",
            "reason": "retained_source_ink",
        }],
    )
    assert "retained_source_ink" in _kinds(page)


def test_residue_sfx_preserve_without_translation_does_not_block():
    obj = {
        "id": "text_sfx",
        "translation": "",
        "editorial_disposition": "preserve",
        "human_reviewed": True,
        "region": {"x1": 0, "y1": 0, "x2": 100, "y2": 100},
    }
    page = _page(
        [obj],
        residue_regions=[{
            "x1": 0, "y1": 0, "x2": 100, "y2": 100,
            "box_id": "box_sfx",
            "reason": "retained_source_ink",
        }],
    )
    assert "retained_source_ink" not in _kinds(page)


def test_ant_size_below_half_preferred_flagged_in_verdict_fields():
    # genius3 p38 sliver: size 15 vs preferred 68 painted guard=clear.
    from app.render._page_renderer_helpers import _stats_verdict_fields

    fields = _stats_verdict_fields(
        {"size": 15, "preferred_size": 68, "contained": True}, (0, 0, 44, 84), 0
    )
    assert fields.get("ant_text") is True
    assert fields.get("review") is True


def test_contained_false_verdict_fields_carry_review():
    from app.render._page_renderer_helpers import _stats_verdict_fields

    fields = _stats_verdict_fields(
        {"size": 18, "preferred_size": 37, "contained": False}, (0, 0, 60, 45), 0
    )
    assert fields.get("mask_overflow") is True
    assert fields.get("review") is True


def test_verify_cleanup_flags_ink_outside_truncated_box():
    # murim3 p29 / manga p5: box cuts through glyphs, ink outside the box
    # retained on clean; verify only looked inside the box.
    import numpy as np

    from app.inpaint.cleanup_verification import verify_cleanup

    raw = np.full((200, 400, 3), 255, np.uint8)
    clean = raw.copy()
    # Glyph block x150-320 (box ends x200), y60-140.
    raw[60:140, 150:320] = 0
    clean[60:140, 200:320] = 0  # outside-box part retained, inside erased
    seed = np.zeros((160, 180), np.uint8)
    seed[40:120, 130:180] = 255  # touches right edge of box (x20..200)
    page = {"boxes": [{
        "id": "box_trunc", "x1": 20, "y1": 20, "x2": 200, "y2": 180,
        "_letters_array": seed,
    }]}
    verify_cleanup(page, raw, clean)
    assert page["cleanup_verified"] is False
    assert any(
        str(r.get("reason", "")).startswith("retained_source_ink")
        for r in page["residue_regions"]
    )


def test_verify_cleanup_clean_page_no_annulus_false_positive():
    import numpy as np

    from app.inpaint.cleanup_verification import verify_cleanup

    raw = np.full((200, 400, 3), 255, np.uint8)
    clean = raw.copy()
    raw[60:140, 60:140] = 0  # fully inside box, fully erased
    seed = np.zeros((160, 180), np.uint8)
    seed[40:120, 40:120] = 255
    page = {"boxes": [{
        "id": "box_ok", "x1": 20, "y1": 20, "x2": 200, "y2": 180,
        "_letters_array": seed,
    }]}
    verify_cleanup(page, raw, clean)
    assert page["residue_regions"] == []
    assert page["cleanup_verified"] is True
