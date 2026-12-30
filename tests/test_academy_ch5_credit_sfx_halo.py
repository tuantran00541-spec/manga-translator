"""Academy ch5 traces 2026-12-30: credit preserve, SFX translate policy,
halo-exempt rim protection, outside_box annulus precision, detector floor.

Eye-check ch5 87/87: 21/30 SFX silently preserved blank, credit p000/p086
half-erased into smear, p060 white halo protected as bubble rim, 31
outside_box entries with 0 real cut glyphs.
"""
import threading
from types import SimpleNamespace

import cv2
import numpy as np

from app.ai_mode.chapter_flow import _collect_pass1_skip_and_preserve


def _item(**kw):
    base = dict(page_index=0, obj_id="o1", kind="skip", raw_text="", l1_done=True)
    base.update(kw)
    return SimpleNamespace(**base)


def _obj(**kw):
    base = {
        "id": "o1",
        "source_boxes": ["b1"],
        "region": {"x1": 1, "y1": 2, "x2": 30, "y2": 40},
    }
    base.update(kw)
    return base


def _collect(items, objs):
    return _collect_pass1_skip_and_preserve(items, {0: objs}, {0})


# --- credit: strict credit judged non-dialogue is preserved, never cleaned ---

def test_credit_strict_preserved_even_with_bubble_evidence():
    for raw in (
        "asurascans.com",
        "TL | SHOUNEN",
        "Read at",
        "for the fastest releases",
        "CONTINUE READING THE NOVEL AT ASURASCANS.COM/NOVELS",
        "Join Our Discord\nAsura.gg/discord",
    ):
        skip, preserve = _collect(
            [_item(kind="skip", raw_text=raw)],
            {"o1": _obj(verified_balloon=True, container="bubble")},
        )
        assert skip == {0: {"b1"}}, raw
        assert len(preserve[0]) == 1, raw


def test_credit_text_as_dialogue_still_cleans():
    for kind in ("speech", "narration", "system", "ui"):
        skip, preserve = _collect(
            [_item(kind=kind, raw_text="Check asurascans.com")], {"o1": _obj()}
        )
        assert skip == {} and preserve == {}, kind


def test_loose_watermark_word_still_cleans():
    skip, preserve = _collect(
        [_item(kind="skip", raw_text="the void thunder zero night")],
        {"o1": _obj()},
    )
    assert skip == {} and preserve == {}


# --- SFX policy flip: reader content, translate + clean like dialogue ---

def test_sfx_not_skip_cleaned_or_preserved():
    for raw in ("BOOM", "덜컥", "슥"):
        skip, preserve = _collect(
            [_item(kind="sfx", raw_text=raw)], {"o1": _obj()}
        )
        assert skip == {} and preserve == {}, raw


def test_sfx_on_non_story_page_still_preserved():
    items = [
        _item(obj_id="o1", kind="skip", raw_text="STAFF"),
        _item(obj_id="o2", kind="title", raw_text="Credits"),
        _item(obj_id="o3", kind="sfx", raw_text="BOOM"),
    ]
    objs = {
        "o1": _obj(id="o1", source_boxes=["b1"]),
        "o2": _obj(id="o2", source_boxes=["b2"]),
        "o3": _obj(id="o3", source_boxes=["b3"]),
    }
    skip, preserve = _collect(items, objs)
    assert skip == {0: {"b1", "b2", "b3"}}
    assert len(preserve[0]) == 3


def test_blank_sfx_blocks_finish_unless_human_reviewed():
    from app.manifest_utils import page_finish_blockers

    base = {
        "id": "s1",
        "vision_kind": "sfx",
        "container": "free",
        "verified_balloon": False,
        "translation": "",
        "source_read": "덜컥",
        "ocr_text": "덜컥",
        # Auto-signed preserve from the old policy must not exempt.
        "editorial_disposition": "preserve",
        "editorial_reviewed": True,
        "region": {"x1": 10, "y1": 10, "x2": 90, "y2": 80},
    }
    page = {"text_objects": [dict(base)], "preserve_regions": [], "boxes": []}
    kinds = [(b["kind"], b.get("object_id")) for b in page_finish_blockers(page, 0)]
    assert ("dialogue_missing_translation", "s1") in kinds

    human = dict(base, human_reviewed=True)
    page = {"text_objects": [human], "preserve_regions": [], "boxes": []}
    kinds = [b["kind"] for b in page_finish_blockers(page, 0)]
    assert "dialogue_missing_translation" not in kinds

    translated = dict(base, translation="CẠCH")
    page = {"text_objects": [translated], "preserve_regions": [], "boxes": []}
    kinds = [b["kind"] for b in page_finish_blockers(page, 0)]
    assert "dialogue_missing_translation" not in kinds


def test_blank_sfx_retained_ink_blocks():
    from app.manifest_utils import page_finish_blockers

    page = {
        "text_objects": [{
            "id": "text_s1", "vision_kind": "sfx", "translation": "",
            "source_read": "덜컥", "editorial_disposition": "preserve",
            "editorial_reviewed": True,
            "region": {"x1": 10, "y1": 10, "x2": 90, "y2": 80},
        }],
        "preserve_regions": [],
        "boxes": [],
        "residue_regions": [{
            "box_id": "s1", "reason": "retained_source_ink",
        }],
    }
    kinds = [b["kind"] for b in page_finish_blockers(page, 0)]
    assert "retained_source_ink" in kinds


# --- detector: fast floor = conf_threshold, low proposals for Pass 1 ---

def _stub_detector(raw, low):
    from app.detector.kiuyha_detector import KiuyhaTextDetector

    det = KiuyhaTextDetector.__new__(KiuyhaTextDetector)
    det.conf_threshold = 0.25
    det.source_model = "kiuyha_fast"
    det._metrics = threading.local()
    det._low_cache = threading.local()
    det._low_cache.value = low
    det._raw_slice_boxes = lambda image: raw
    return det


def test_detect_fast_keeps_box_at_conf_threshold_floor():
    # ch5 p062 덜컥 candidate 0.277 died at the hard 0.30 floor.
    det = _stub_detector([(20, 20, 120, 90, 0.277)], [])
    img = np.full((200, 200, 3), 255, np.uint8)
    boxes = det.detect_fast_boxes(img)
    assert len(boxes) == 1
    assert abs(boxes[0].confidence - 0.277) < 1e-6


def test_detect_fast_low_proposals_capped_and_deduped():
    raw = [(10, 10, 110, 80, 0.9)]
    low = [
        (12, 12, 108, 78, 0.24),      # overlaps kept box -> dedupe
        (130, 10, 190, 70, 0.20),     # proposal
        (130, 90, 190, 150, 0.18),    # proposal
        (10, 100, 80, 160, 0.15),     # proposal
        (90, 170, 160, 195, 0.12),    # proposal (4th)
        (170, 170, 198, 198, 0.11),   # over cap
        (150, 160, 165, 175, 0.09),   # below rescue floor
        (5, 185, 15, 195, 0.22),      # too small (w<15)
    ]
    det = _stub_detector(raw, low)
    img = np.full((220, 220, 3), 255, np.uint8)
    boxes = det.detect_fast_boxes(img)
    scores = sorted(round(b.confidence, 2) for b in boxes)
    assert scores == [0.12, 0.15, 0.18, 0.20, 0.90]


def test_detect_fast_low_proposals_without_any_raw_box():
    det = _stub_detector([], [(30, 30, 140, 110, 0.20)])
    img = np.full((200, 200, 3), 255, np.uint8)
    boxes = det.detect_fast_boxes(img)
    assert len(boxes) == 1


# --- segment_boxes: enhanced/local-ink fallback, explicit deferred ---

def _stub_segmenter(monkeypatch_target=None):
    from app.detector import kiuyha_detector as kd

    det = kd.KiuyhaTextDetector.__new__(kd.KiuyhaTextDetector)
    det.conf_threshold = 0.25
    det.source_model = "kiuyha_fast"
    det._metrics = threading.local()
    # CTD blind: empty mask/letters.
    det._ctd_segment_core = lambda image, core, score, **kw: (
        core, np.zeros((core[3] - core[1], core[2] - core[0]), np.uint8), None,
    )
    return kd, det


def test_segment_boxes_local_ink_fallback_when_ctd_empty():
    from app.detector.boxes import BubbleBox

    kd, det = _stub_segmenter()
    orig = kd._enhanced_letter_mask
    kd._enhanced_letter_mask = lambda image, core: None
    from app.inpaint import smart_fill
    orig_flat = smart_fill.closed_flat_island_fill
    smart_fill.closed_flat_island_fill = lambda image, core: None

    def _fragment_ctd(image, core, score, **kw):
        # p064/p086 shape: CTD mask covers only a glyph fragment
        # (coverage ~0.007), clean then leaves the rest of the SFX.
        h, w = core[3] - core[1], core[2] - core[0]
        mask = np.zeros((h, w), np.uint8)
        mask[20:32, 20:35] = 255
        return core, mask, mask.copy()

    det._ctd_segment_core = _fragment_ctd
    try:
        img = np.full((160, 200, 3), 255, np.uint8)
        # Glyph-like dark strokes on flat background.
        cv2.rectangle(img, (40, 40), (55, 110), (0, 0, 0), -1)
        cv2.rectangle(img, (75, 40), (90, 110), (0, 0, 0), -1)
        cv2.rectangle(img, (110, 40), (125, 110), (0, 0, 0), -1)
        src = BubbleBox(20, 20, 160, 140, 0.8, None, source_model="kiuyha_fast",
                        class_name="text", semantic_type="free_text",
                        mask_source="kiuyha_fast", safe_to_inpaint=False)
        results = det.segment_boxes(img, [src])
    finally:
        kd._enhanced_letter_mask = orig
        smart_fill.closed_flat_island_fill = orig_flat
    assert len(results) == 1 and len(results[0]) == 1
    seg = results[0][0]
    assert seg.mask is not None and np.count_nonzero(seg.mask) > 0
    # Fallback replaced the fragment: coverage no longer ~0.007.
    assert np.count_nonzero(seg.mask) / seg.mask.size >= 0.02
    # Ink mask, never a rect fill.
    assert np.count_nonzero(seg.mask) < 0.9 * seg.mask.size
    assert seg.safe_to_inpaint


def test_segment_boxes_blank_is_explicit_deferred_not_silence():
    from app.detector.boxes import BubbleBox

    kd, det = _stub_segmenter()
    orig = kd._enhanced_letter_mask
    kd._enhanced_letter_mask = lambda image, core: None
    from app.inpaint import smart_fill
    orig_flat = smart_fill.closed_flat_island_fill
    smart_fill.closed_flat_island_fill = lambda image, core: None
    try:
        img = np.full((160, 200, 3), 255, np.uint8)
        src = BubbleBox(20, 20, 160, 140, 0.8, None, source_model="kiuyha_fast",
                        class_name="text", semantic_type="free_text",
                        mask_source="kiuyha_fast", safe_to_inpaint=False)
        results = det.segment_boxes(img, [src])
    finally:
        kd._enhanced_letter_mask = orig
        smart_fill.closed_flat_island_fill = orig_flat
    assert len(results) == 1 and len(results[0]) == 1
    seg = results[0][0]
    assert seg.deferred_reason == "missing_glyph_mask"
    assert not seg.safe_to_inpaint


# --- halo exempt: glyph outline is not a bubble rim ---

def _halo_fixture(rim_at_band=False):
    from app.detector.boxes import BubbleBox

    img = np.full((200, 200, 3), 60, np.uint8)  # dark art
    letters = np.zeros((140, 140), np.uint8)
    # Dark glyph core strokes inside the box (30..170).
    for x in (60, 85, 110):
        cv2.rectangle(img, (x, 70), (x + 12, 130), (20, 20, 20), -1)
        cv2.rectangle(letters, (x - 30, 40), (x - 30 + 12, 100), 255, -1)
    if rim_at_band:
        # Real rim: ring reaching the rect region's outer band.
        cv2.ellipse(img, (100, 100), (80, 80), 0, 0, 360, (240, 240, 240), 6)
    else:
        # SFX halo: white outline hugging the glyphs (p060 measured
        # 0.68-1.00 of halo px within dilate(letters, 13)), away from
        # the region band.
        full_letters = np.zeros((200, 200), np.uint8)
        full_letters[30:170, 30:170] = letters
        halo_mask = cv2.dilate(full_letters, np.ones((15, 15), np.uint8)) > 0
        img[halo_mask] = (240, 240, 240)
        img[full_letters > 0] = (20, 20, 20)
    box = BubbleBox(30, 30, 170, 170, 0.9, None, letters=letters)
    halo = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) >= 190
    return img, box, halo


def test_glyph_halo_not_protected_as_bubble_rim():
    from app.detector.mask_builder import bubble_border_protect_mask

    img, box, halo = _halo_fixture()
    protect = bubble_border_protect_mask(img.shape[:2], [box], img)
    assert protect is not None
    covered = np.count_nonzero(protect & halo) / max(1, np.count_nonzero(halo))
    assert covered < 0.10, covered


def test_real_rim_touching_band_stays_protected():
    from app.detector.mask_builder import bubble_border_protect_mask

    img, box, rim = _halo_fixture(rim_at_band=True)
    protect = bubble_border_protect_mask(img.shape[:2], [box], img)
    assert protect is not None
    covered = np.count_nonzero(protect & rim) / max(1, np.count_nonzero(rim))
    assert covered > 0.5, covered


# --- outside_box: annulus must measure cut glyphs, not art/neighbours ---

def _outside_page(seed, extra_boxes=(), bubble_mask=None):
    box = {
        "id": "box_1", "x1": 20, "y1": 20, "x2": 120, "y2": 120,
        "_letters_array": seed,
    }
    if bubble_mask is not None:
        box["bubble_mask"] = bubble_mask
    return {"boxes": [box, *extra_boxes]}


def _outside_reasons(page, raw, clean):
    from app.inpaint.cleanup_verification import verify_cleanup

    verify_cleanup(page, raw, clean)
    return [r for r in page.get("residue_regions", [])
            if r["reason"].endswith("outside_box")]


def test_outside_box_real_cut_glyph_still_flags():
    raw = np.full((200, 260, 3), 255, np.uint8)
    # Glyph strokes crossing the box right edge (x=120), rows 40..100.
    for y in (40, 65, 90):
        cv2.rectangle(raw, (80, y), (150, y + 10), (0, 0, 0), -1)
    clean = raw.copy()
    clean[20:120, 20:120] = 255  # inside cleaned, continuation retained
    seed = np.zeros((100, 100), np.uint8)
    for y in (20, 45, 70):
        seed[y:y + 10, 60:100] = 255
    entries = _outside_reasons(_outside_page(seed), raw, clean)
    assert len(entries) == 1 and entries[0]["edge"] == "right"


def test_outside_box_art_rows_not_aligned_with_seed_ink_no_flag():
    raw = np.full((200, 260, 3), 255, np.uint8)
    # Real glyph inside, rows 30..45, near right edge.
    cv2.rectangle(raw, (80, 30), (118, 45), (0, 0, 0), -1)
    # Art outside the edge on unrelated rows.
    cv2.rectangle(raw, (120, 70), (170, 115), (0, 0, 0), -1)
    clean = raw.copy()
    clean[20:120, 20:120] = 255
    # Letters seed carries background/halo px spanning the whole edge:
    # seed-only trigger used to flag the art as a cut glyph.
    seed = np.zeros((100, 100), np.uint8)
    seed[5:96, 90:100] = 255
    seed[10:26, 60:98] = 255
    entries = _outside_reasons(_outside_page(seed), raw, clean)
    assert entries == []


def test_outside_box_neighbour_box_ink_no_flag():
    raw = np.full((200, 300, 3), 255, np.uint8)
    for y in (40, 65, 90):
        cv2.rectangle(raw, (80, y), (150, y + 10), (0, 0, 0), -1)
    clean = raw.copy()
    clean[20:120, 20:120] = 255
    seed = np.zeros((100, 100), np.uint8)
    for y in (20, 45, 70):
        seed[y:y + 10, 60:100] = 255
    neighbour = {"id": "box_2", "x1": 120, "y1": 20, "x2": 220, "y2": 120,
                 "_letters_array": np.zeros((100, 100), np.uint8)}
    entries = _outside_reasons(_outside_page(seed, [neighbour]), raw, clean)
    assert entries == []


def test_glyph_halo_clipped_at_box_edge_still_exempt():
    # p060 box2: halo merged with a stroke clipped at the box top edge,
    # so the component touches the region band (82/4842 px) yet is halo.
    from app.detector.mask_builder import bubble_border_protect_mask

    img, box, halo = _halo_fixture()
    cv2.rectangle(img, (97, 18), (103, 60), (240, 240, 240), -1)
    halo = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) >= 190
    protect = bubble_border_protect_mask(img.shape[:2], [box], img)
    assert protect is not None
    covered = np.count_nonzero(protect & halo) / max(1, np.count_nonzero(halo))
    assert covered < 0.25, covered
