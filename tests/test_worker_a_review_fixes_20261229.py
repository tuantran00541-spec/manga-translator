"""Worker A review fixes (2026-12-29): annulus cleanup verify on
non-white backgrounds, anchored-composition drift cap, and unknown
target-language handling in finish blockers.
"""
import math

import numpy as np
from PIL import Image

from app.inpaint.cleanup_verification import verify_cleanup
from app.manifest_utils import finish_blockers, page_finish_blockers
from app.render.composition import _drift_cap_px, _search_offset_px, compose_text
from app.render.font_metrics import get_font_path


def _verify(raw, clean, seed, mask=None):
    box = {"id": "box_a", "x1": 20, "y1": 20, "x2": 200, "y2": 180,
           "_letters_array": seed}
    if mask is not None:
        box["_mask_array"] = mask
    page = {"boxes": [box]}
    verify_cleanup(page, raw, clean)
    return page


def _seed_touching_right():
    seed = np.zeros((160, 180), np.uint8)
    seed[40:120, 40:180] = 255
    return seed


def test_annulus_white_bubble_on_gray_background_erased_is_verified():
    # White bubble interior, gray-150 art outside the box, glyphs erased.
    # The old annulus measured outside ink against the inside white fill,
    # so the gray background itself read as retained ink.
    raw = np.full((200, 400, 3), 150, np.uint8)
    clean = raw.copy()
    raw[20:180, 20:200] = 255
    clean[20:180, 20:200] = 255
    raw[60:140, 60:200] = 0
    page = _verify(raw, clean, _seed_touching_right())
    assert page["residue_regions"] == []
    assert page["cleanup_verified"] is True


def test_annulus_screentone_outside_erased_inside_is_verified():
    raw = np.full((200, 400, 3), 255, np.uint8)
    clean = raw.copy()
    for y in range(0, 200, 6):
        for x in range(200, 400, 6):
            raw[y:y + 3, x:x + 3] = 30  # dark dots, tone near seed ink
            clean[y:y + 3, x:x + 3] = 30
    raw[60:140, 60:200] = 0
    page = _verify(raw, clean, _seed_touching_right())
    assert page["residue_regions"] == []
    assert page["cleanup_verified"] is True


def test_annulus_true_glyph_crossing_edge_still_detected():
    raw = np.full((200, 400, 3), 255, np.uint8)
    clean = raw.copy()
    raw[60:140, 150:320] = 0
    clean[60:140, 200:320] = 0  # outside part retained, inside erased
    seed = np.zeros((160, 180), np.uint8)
    seed[40:120, 130:180] = 255
    page = _verify(raw, clean, seed)
    assert page["cleanup_verified"] is False
    assert any(r["reason"] == "retained_source_ink_outside_box"
               for r in page["residue_regions"])


def test_annulus_letters_short_of_edge_true_crossing_detected():
    # murim3 shape: letters stop 15px short of the cut, glyph continues.
    raw = np.full((200, 400, 3), 255, np.uint8)
    clean = raw.copy()
    raw[60:140, 60:320] = 0
    clean[60:140, 200:320] = 0
    seed = np.zeros((160, 180), np.uint8)
    seed[40:120, 40:165] = 255  # ends at x185, box ends x200
    page = _verify(raw, clean, seed)
    assert page["cleanup_verified"] is False
    assert any(r["reason"] == "retained_source_ink_outside_box"
               for r in page["residue_regions"])


def test_annulus_mask_only_touch_does_not_flag_gray_background():
    # Inpaint mask dilated to the edge is not letters evidence.
    raw = np.full((200, 400, 3), 150, np.uint8)
    clean = raw.copy()
    raw[20:180, 20:200] = 255
    clean[20:180, 20:200] = 255
    raw[60:140, 60:140] = 0
    seed = np.zeros((160, 180), np.uint8)
    seed[40:120, 40:120] = 255  # far from every edge
    mask = np.zeros((160, 180), np.uint8)
    mask[30:130, 30:180] = 255  # touches right edge
    page = _verify(raw, clean, seed, mask=mask)
    assert page["residue_regions"] == []
    assert page["cleanup_verified"] is True


def test_annulus_light_ink_on_dark_bubble_crossing_detected():
    raw = np.full((200, 400, 3), 20, np.uint8)
    clean = raw.copy()
    raw[60:140, 60:320] = 240
    clean[60:140, 200:320] = 240
    page = _verify(raw, clean, _seed_touching_right())
    assert page["cleanup_verified"] is False
    assert any(r["reason"] == "retained_source_ink_outside_box"
               for r in page["residue_regions"])


def test_drift_cap_corner_candidates_reachable_and_capped():
    for w, h in [(200, 200), (566, 566), (1000, 1000), (2400, 1800),
                 (2000, 200), (200, 2000)]:
        corner = math.hypot(_search_offset_px(w), _search_offset_px(h))
        assert corner <= _drift_cap_px(w, h), (w, h, corner)
    # A leaked frame cannot grow the budget without bound.
    assert _drift_cap_px(2400, 1800) == _drift_cap_px(4000, 3000) == 96.0
    assert _drift_cap_px(200, 200) == 32.0


def _mask_from_rects(bbox, rects):
    spans = []
    for x1, y1, x2, y2 in rects:
        for y in range(y1, y2):
            spans.append([y - bbox[1], y - bbox[1] + 1,
                          [[x1 - bbox[0], x2 - bbox[0]]]])
    return {"kind": "bubble", "bbox": list(bbox), "rows": [],
            "pixel_spans": spans}


def test_large_bubble_corner_placement_is_reachable():
    # Four symmetric lobes: centroid == anchor == frame centre, and the
    # text only fits offset into a lobe. The old cap (0.08 diag) made
    # the +-0.09-diag corner candidates dead at this size.
    bbox = (0, 0, 1000, 1000)
    rects = [(500, 530, 680, 650), (320, 350, 500, 470),
             (500, 350, 680, 470), (320, 530, 500, 650)]
    plan = compose_text(
        Image.new("RGB", (1000, 1000), "white"), "Xin chào bạn", bbox,
        get_font_path("default"), preferred=40, floor=40, stroke=0,
        bold=False, mask=_mask_from_rects(bbox, rects),
        frame_anchored=True, anchor_center=(500, 500), wrap_width=400)
    assert plan is not None
    assert plan.contained is True


def test_gutter_leak_huge_frame_does_not_relocate_dialogue():
    # Leaked frame: the only mask interior is a gutter blob 150px from
    # the source anchor. The old diag-scaled cap (240px here) accepted
    # the frame centre in the gutter; the capped budget must not.
    bbox = (0, 0, 2400, 1800)
    plan = compose_text(
        Image.new("RGB", (2400, 1800), "white"), "Xin chào bạn ơi", bbox,
        get_font_path("default"), preferred=40, floor=32, stroke=0,
        bold=False, mask=_mask_from_rects(bbox, [(1050, 750, 1350, 1050)]),
        frame_anchored=True, anchor_center=(1000, 900), wrap_width=500)
    assert plan is not None
    assert plan.contained is False


def _page(objects):
    return {"rendered": True, "clean_revision": 1, "render_revision": 1,
            "rendered_clean_revision": 1, "text_objects": objects}


def test_old_english_chapter_unknown_lang_not_false_blocked():
    obj = {"id": "t_en", "translation": "You fool, wait for me!",
           "source_read": "YOU FOOL WAIT"}
    # No manifest translation_target_lang (pre-field chapter): unknown
    # must not default to vi.
    assert finish_blockers({"pages": [_page([obj])]}) == []
    assert page_finish_blockers(_page([obj]), 0) == []


def test_known_vi_chapter_english_leak_still_blocks():
    obj = {"id": "t_en", "translation": "You fool, wait for me!",
           "source_read": "YOU FOOL WAIT"}
    manifest = {"translation_target_lang": "vi", "pages": [_page([obj])]}
    kinds = [b["kind"] for b in finish_blockers(manifest)]
    assert "translation_language" in kinds


def test_per_object_target_lang_overrides_chapter():
    obj = {"id": "t_en", "translation": "You fool, wait for me!",
           "source_read": "YOU FOOL WAIT", "translation_target_lang": "en"}
    manifest = {"translation_target_lang": "vi", "pages": [_page([obj])]}
    assert finish_blockers(manifest) == []
    # A stale vi-era flag does not block a known-English object.
    obj["translation_language_issue"] = True
    assert finish_blockers(manifest) == []


def test_stored_language_issue_blocks_even_when_lang_unknown():
    obj = {"id": "t_bad", "translation": "You fool, wait for me!",
           "source_read": "YOU FOOL WAIT", "translation_language_issue": True}
    kinds = [b["kind"] for b in finish_blockers({"pages": [_page([obj])]})]
    assert "translation_language" in kinds


def test_inactive_objects_skip_language_check_like_missing_check():
    for flag in ("joined_into", "overlap_dropped", "seam_owner",
                 "source_missing", "removed"):
        obj = {"id": "t_old", "translation": "You fool, wait for me!",
               "source_read": "YOU FOOL WAIT", flag: "t_owner"}
        kinds = [b["kind"] for b in
                 page_finish_blockers(_page([obj]), 0, target_lang="vi")]
        assert "translation_language" not in kinds, flag
