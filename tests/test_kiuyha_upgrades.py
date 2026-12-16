from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.detector import ctd_mask, kiuyha_detector as kd
from ctd_fake import InkModel


class _MockFixedSession:
    def __init__(self, shape, boxes_fn):
        self.shape = shape
        self.boxes_fn = boxes_fn
        self.calls = 0

    def get_inputs(self):
        return [SimpleNamespace(name="images", shape=self.shape)]

    def run(self, _names, feeds):
        self.calls += 1
        blob = feeds["images"]
        rows = np.zeros((1, 300, 6), np.float32)
        for idx, (x1, y1, x2, y2, score) in enumerate(self.boxes_fn(self.calls, blob)):
            rows[0, idx] = [x1, y1, x2, y2, score, 0]
        return [rows]


def test_white_bubble_display_mask_falls_back_when_surrounded_by_dark_panel():
    # Large white bubble sitting inside a solid black panel (border is dark, not white page margin)
    img = np.full((500, 900, 3), 10, np.uint8)
    cv2.ellipse(img, (450, 250), (320, 170), 0, 0, 360, (250, 250, 250), -1)
    cv2.putText(img, "UNION", (260, 280), cv2.FONT_HERSHEY_DUPLEX, 3.5, (15, 15, 15), 12)
    assert kd._white_bubble_display_mask(img, (100, 60, 800, 440)) is None


def test_coarse_boxes_chunks_super_tall_webtoon_slices_instead_of_crushing():
    tall = np.full((7200, 900, 3), 255, np.uint8)
    sess = _MockFixedSession([1, 3, 1280, 1280], lambda _c, _b: [])
    det = kd.KiuyhaTextDetector("unused", session=sess)
    det._coarse_boxes(tall)
    assert sess.calls >= 2, "super-tall 7200px slice must be chunked into multiple coarse passes"

    normal = np.full((2400, 800, 3), 255, np.uint8)
    sess2 = _MockFixedSession([1, 3, 1280, 1280], lambda _c, _b: [])
    det2 = kd.KiuyhaTextDetector("unused", session=sess2)
    det2._coarse_boxes(normal)
    assert sess2.calls == 1, "standard 2400px slice stays a single coarse pass"


def test_native_aux_pass_catches_small_dots_and_rejects_single_solid_dot(monkeypatch):
    monkeypatch.setattr(ctd_mask, "_session", InkModel(dark_below=100))

    # Case 1: 6-dot ellipsis "......" on a 1280x1280 canvas (1:1 scale -> no letterbox offset)
    dots_img = np.full((1280, 1280, 3), 255, np.uint8)
    for x in range(110, 210, 16):
        cv2.circle(dots_img, (x, 60), 5, (10, 10, 10), -1)

    primary = _MockFixedSession([1, 3, 1280, 1280], lambda _c, _b: [])
    aux = _MockFixedSession(
        [1, 3, 1280, 1280],
        # Native tile call is call 2 (after overview call 1)
        lambda c, _b: [(100, 45, 220, 75, 0.26)] if c == 2 else [],
    )
    det = kd.KiuyhaTextDetector("unused", session=primary, aux_session=aux)
    boxes = det.text_boxes(dots_img)
    assert len(boxes) == 1 and not boxes[0].needs_review

    # Case 2: Single tiny isolated camera dot at 0.26 -> MUST be rejected
    dot_img = np.full((1280, 1280, 3), 255, np.uint8)
    cv2.circle(dot_img, (160, 60), 4, (10, 10, 10), -1)
    primary2 = _MockFixedSession([1, 3, 1280, 1280], lambda _c, _b: [])
    aux2 = _MockFixedSession(
        [1, 3, 1280, 1280],
        lambda c, _b: [(140, 40, 180, 80, 0.26)] if c == 2 else [],
    )
    det2 = kd.KiuyhaTextDetector("unused", session=primary2, aux_session=aux2)
    assert det2.text_boxes(dot_img) == []


def test_packed_rotated_aux_catches_vertical_sign_even_when_upright_text_exists(monkeypatch):
    monkeypatch.setattr(ctd_mask, "_session", InkModel(dark_below=100))
    img = np.full((1200, 800, 3), 255, np.uint8)
    # Upright bubble at top-left
    cv2.putText(img, "HELLO", (80, 200), cv2.FONT_HERSHEY_DUPLEX, 1.5, (10, 10, 10), 4)
    # Vertical sign at bottom-right
    sign = np.full((120, 360, 3), 255, np.uint8)
    cv2.putText(sign, "SIGN", (40, 90), cv2.FONT_HERSHEY_DUPLEX, 2.2, (10, 10, 10), 6)
    img[700:1060, 620:740] = cv2.rotate(sign, cv2.ROTATE_90_COUNTERCLOCKWISE)

    # Primary returns only the upright box (on coarse call 1; single-window page_boxes is skipped when aux is present)
    primary = _MockFixedSession(
        [1, 3, 1280, 1280],
        lambda c, _b: [(60, 130, 320, 230, 0.90)] if c == 1 else [],
    )
    # Aux returns the rotated sign on the packed rotated canvas
    rot_scale = min(1.0, 1280 / 1200, ((1280 - kd.COLUMN_GAP) // 2) / 800)
    ox = (1280 - int(round(1200 * rot_scale))) // 2
    # In CW rotation: (x, y) -> (h-1-y, x), so (620..740, 700..1060) maps to tx in (139..499), ty in (620..740)
    rx1 = ox + int(139 * rot_scale)
    rx2 = ox + int(499 * rot_scale)
    ry1 = int(620 * rot_scale)
    ry2 = int(740 * rot_scale)

    aux = _MockFixedSession(
        [1, 3, 1280, 1280],
        # Packed rotated call is after overview (1) + native tile (2) -> call 3
        lambda c, _b: [(rx1, ry1, rx2, ry2, 0.72)] if c == 3 else [],
    )
    det = kd.KiuyhaTextDetector("unused", session=primary, aux_session=aux)
    boxes = det.text_boxes(img)
    assert len(boxes) == 2
    assert any(b.x1 >= 550 and b.y1 >= 650 for b in boxes)


def test_rescue_handles_bright_text_on_dark_background(monkeypatch):
    monkeypatch.setattr(ctd_mask, "_session", InkModel(light_above=200))
    img = np.full((600, 800, 3), (20, 20, 25), np.uint8)
    cv2.putText(img, "CHAT LINE", (120, 320), cv2.FONT_HERSHEY_DUPLEX, 1.0, (245, 245, 245), 2)
    sess = _MockFixedSession([1, 3, "height", "width"], lambda _c, _b: [(90, 270, 420, 350, 0.20)])
    det = kd.KiuyhaTextDetector("unused", session=sess)
    boxes = det.text_boxes(img)
    assert len(boxes) == 1
    assert boxes[0].x1 <= 130 and boxes[0].x2 >= 270


def test_welded_words_rejects_square_ui_icons_while_keeping_wide_words():
    img = np.full((200, 400, 3), 240, np.uint8)
    # Square/circular UI button icon (30x28) -> must be rejected
    cv2.circle(img, (80, 100), 14, (40, 40, 40), -1)
    # Wide welded word (66x20, aspect=3.3) -> must be kept
    cv2.rectangle(img, (200, 90), (266, 110), (40, 40, 40), -1)
    words = kd._welded_words(img, (20, 40, 340, 160))
    assert len(words) == 1
    (wx1, wy1, wx2, wy2), _ = words[0]
    assert wx1 >= 195 and wx2 <= 270


def test_dense_tightened_mask_uses_box_letters_instead_of_silent_drop():
    from app.detector.boxes import BubbleBox
    from app.detector.mask_builder import build_mask

    crop = np.full((60, 120, 3), 220, np.uint8)
    cv2.putText(crop, "HI", (10, 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (20, 20, 20), 2)
    mask = np.full((24, 36), 255, np.uint8)
    letters = np.zeros((24, 36), bool)
    letters[4:20, 4:32] = True
    box = BubbleBox(
        20, 15, 56, 39, 0.9, mask,
        letters=letters,
        source_role="text_segmenter",
        mask_source="text_segmenter",
        safe_to_inpaint=True,
    )
    built = build_mask((60, 120), [box], crop)
    assert np.all(built[19:35, 24:60 if 60 <= 56 else 52] > 127)


def test_dark_uniform_bubble_derives_bubble_mask_and_avoids_double_inset():
    from app.detector.bubble_mask import clip_bubble_mask, derive_bubble_mask

    img = np.full((300, 400, 3), 240, np.uint8)
    cv2.ellipse(img, (200, 150), (130, 90), 0, 0, 360, (25, 25, 25), -1)
    cv2.putText(img, "DARK", (130, 165), cv2.FONT_HERSHEY_DUPLEX, 1.5, (240, 240, 240), 3)
    mask = derive_bubble_mask(img, (80, 70, 320, 230), seed=(200, 150))
    assert mask["kind"] == "bubble"
    clipped = clip_bubble_mask(mask, (80, 70, 210, 230))
    assert clipped is not None
    w_orig = sum(b - a for r in mask["rows"] for a, b in r)
    w_clip = sum(b - a for r in clipped["rows"] for a, b in r)
    # Clipping half shouldn't double-inset away interior widths on each band
    assert w_clip >= 0.42 * w_orig


def test_wide_two_page_spread_chunks_horizontally():
    spread = np.full((1400, 2400, 3), 255, np.uint8)
    sess = _MockFixedSession([1, 3, 1280, 1280], lambda _c, _b: [])
    det = kd.KiuyhaTextDetector("unused", session=sess)
    det._coarse_boxes(spread)
    assert sess.calls == 2


def test_probability_upscales_15x_on_tiny_low_seed_crop(monkeypatch):
    seen_scales = []
    def fake_prob(im, scale):
        seen_scales.append(scale)
        return np.full(im.shape[:2], 0.9 if scale == 1.5 else 0.0, dtype=np.float32)

    monkeypatch.setattr(ctd_mask, "_prob", fake_prob)
    tiny = np.full((80, 160, 3), 240, np.uint8)
    prob = ctd_mask.probability(tiny)
    assert seen_scales == [1.0, 1.5]
    assert float(prob.max()) >= 0.8


def test_overview_box_supersedes_partial_clipped_existing_box():
    img = np.full((2400, 900, 3), 10, np.uint8)
    # Compute column 0 mapping in _overview_boxes so stubbed canvas coords map back accurately
    h, w = img.shape[:2]
    size_h, size_w = 1280, 1280
    max_h = max(32, size_h - kd.OVERVIEW_PAD_Y)
    scaled = [
        (max(1, int(round(w * min(1.0, tw / w, max_h / h)))),
         max(1, int(round(h * min(1.0, tw / w, max_h / h)))),
         min(1.0, tw / w, max_h / h))
        for tw in kd.OVERVIEW_WIDTHS
    ]
    total_w = sum(d[0] for d in scaled) + kd.OVERVIEW_GAP * (len(scaled) - 1)
    ox = max(kd.OVERVIEW_GAP, (size_w - total_w) // 2)
    sw, sh, sc = scaled[0]
    oy = (size_h - sh) // 2
    ov_box = (
        ox + int(round(72 * sc)),
        oy + int(round(440 * sc)),
        ox + int(round(836 * sc)),
        oy + int(round(1588 * sc)),
        0.89,
    )

    primary = _MockFixedSession([1, 3, 1280, 1280], lambda _c, _b: [])
    aux = _MockFixedSession([1, 3, 1280, 1280], lambda _c, _b: [ov_box])
    det = kd.KiuyhaTextDetector("unused", session=primary, aux_session=aux)

    # Case 1: Single clipped partial lower-confidence box -> large overview box MUST supersede
    kept = det._overview_boxes(img, [(47, 724, 718, 1569, 0.50)])
    assert len(kept) == 1
    assert kept[0][1] <= 445 and kept[0][2] >= 830 and kept[0][4] == pytest.approx(0.89)

    # Case 2: Two disjoint existing boxes (separate adjacent bubbles) -> MUST NOT merge/supersede
    kept_disjoint = det._overview_boxes(img, [(80, 460, 400, 1500, 0.50), (460, 460, 820, 1500, 0.50)])
    assert kept_disjoint == []

    # Case 3: Existing box already high confidence (0.85, diff < 0.10) -> suppressed
    kept_high = det._overview_boxes(img, [(47, 724, 718, 1569, 0.85)])
    assert kept_high == []


def test_letter_preserving_clamp_keeps_connected_glyphs_while_clamping_bloat():
    # Box extends far outside core (100..200, 100..200):
    # - Connected glyph starts inside core at x=180 and crosses core right edge out to x=214.
    # - Disconnected background bloat sits way out at x=250..275.
    mask = np.zeros((200, 200), np.uint8)
    letters = np.zeros((200, 200), bool)
    # Local coords: box=(80, 80, 280, 280), core=(100, 100, 200, 200) -> core local=(20..120, 20..120)
    letters[50:90, 100:134] = True  # crosses right core edge x=120 by 14px (world x=214)
    mask[46:94, 96:138] = 255
    mask[50:90, 170:195] = 255  # disconnected runaway bloat 50px outside core

    box = kd._text_box(80, 80, 280, 280, 0.85, mask, "kiuyha", letters, core=(100, 100, 200, 200))
    clamped = kd._clamp_to_core(box, (100, 100, 200, 200))
    # Connected glyph out to world x=214 (+halo) MUST NOT be guillotined at core x=200
    assert clamped.x2 >= 214
    # Disconnected bloat at world x=250..275 MUST still be clamped out
    assert clamped.x2 <= 226


def test_white_bubble_display_mask_does_not_drop_thin_letters_in_open_top_bubble(monkeypatch):
    img = np.full((320, 520, 3), 255, np.uint8)
    # Bubble side borders (open at top so outer_margin reaches inside the bubble)
    cv2.line(img, (25, 0), (25, 319), (10, 10, 10), 6)
    cv2.line(img, (495, 0), (495, 319), (10, 10, 10), 6)
    # Thin T and Y letters inside the bubble (fill < 0.28)
    cv2.putText(img, "TY", (340, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 2)
    cv2.putText(img, "SOCIETY", (120, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 3)
    # Stub CTD probability to confirm all dark letters inside the bubble
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    monkeypatch.setattr(kd, "probability", lambda crop: np.where(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) < 120, 0.85, 0.0).astype(np.float32))
    res = kd._white_bubble_display_mask(img, (45, 20, 475, 280))
    assert res is not None
    rect, mask, _ = res
    ox, oy = 340 - rect[0], 65 - rect[1]
    ty_dark = gray[65:100, 340:395] < 120
    ty_masked = mask[oy:oy + 35, ox:ox + 55] > 0
    assert ty_dark.any()
    assert not np.any(ty_dark & ~ty_masked)


def test_anti_junk_rejects_door_studs_and_speckles_but_keeps_ellipses_and_tilted_cards():
    from app.detector.boxes import BubbleBox

    # 1. Row of 6 uniform circular door studs on textured brown wood -> REJECTED (sub-gate 6)
    wood = np.full((120, 320, 3), (45, 70, 110), np.uint8)
    wood[::3, :] = (35, 55, 90)
    stud_l = np.zeros((40, 240), bool)
    for cx in range(12, 232, 40):
        cv2.circle(stud_l.view(np.uint8), (cx, 20), 5, 1, -1)
    stud_box = BubbleBox(40, 40, 280, 80, 0.35, stud_l.astype(np.uint8) * 255, letters=stud_l, mask_source="text_segmenter")
    assert not kd._passes_anti_junk(stud_box, image=wood)

    # 2. Small 6-dot speech ellipsis "......" on flat bright white paper -> KEPT
    paper = np.full((120, 320, 3), 255, np.uint8)
    ell_l = np.zeros((30, 140), bool)
    for cx in range(15, 130, 20):
        cv2.circle(ell_l.view(np.uint8), (cx, 15), 5, 1, -1)
    ell_box = BubbleBox(40, 40, 180, 70, 0.26, ell_l.astype(np.uint8) * 255, letters=ell_l, mask_source="text_segmenter")
    assert kd._passes_anti_junk(ell_box, image=paper)

    # 3. Steeply tilted dense text strip -> KEPT
    tilt_l = np.zeros((220, 220), bool)
    cv2.line(tilt_l.view(np.uint8), (30, 20), (190, 200), 1, 24)
    tilt_box = BubbleBox(0, 0, 220, 220, 0.50, tilt_l.astype(np.uint8) * 255, letters=tilt_l, mask_source="text_segmenter")
    assert kd._passes_anti_junk(tilt_box, image=wood)

    # 4. Tiny 1-CC speckle -> REJECTED
    dot_l = np.zeros((30, 36), bool)
    dot_l[8:20, 10:22] = True
    dot_box = BubbleBox(10, 10, 46, 40, 0.50, dot_l.astype(np.uint8) * 255, letters=dot_l, mask_source="text_segmenter")
    assert not kd._passes_anti_junk(dot_box, image=paper)


def test_ui_braille_canvas_blindfolds_neutral_bg_to_black_and_embosses_saturated_ui():
    # 1. Plain B&W page -> early exit None (zero overhead on normal manga!)
    bw = np.full((400, 400, 3), 245, np.uint8)
    cv2.putText(bw, "NORMAL", (80, 200), cv2.FONT_HERSHEY_DUPLEX, 1.5, (15, 15, 15), 4)
    assert kd._build_ui_braille_canvas(bw) is None

    # 2. Saturated cyan UI card on warm neutral/wooden background -> neutral area is exact (0,0,0),
    # while white text inside the cyan card becomes dark ink on bright white!
    page = np.full((600, 600, 3), (120, 140, 155), np.uint8)  # low-chroma neutral/wood bg
    cv2.rectangle(page, (100, 150), (500, 400), (235, 175, 20), -1)  # bright cyan hologram card
    cv2.putText(page, "SYSTEM", (170, 290), cv2.FONT_HERSHEY_DUPLEX, 2.0, (252, 252, 252), 5)

    built = kd._build_ui_braille_canvas(page)
    assert built is not None
    canvas, ui_mask = built
    # Neutral region far outside cyan card MUST be blindfolded to exact pure black (0, 0, 0)
    assert int(canvas[10:60, 10:60].max()) == 0
    assert not bool(ui_mask[10:60, 10:60].any())
    # Inside cyan card: card bg becomes bright (>200) and white text becomes dark ink (<40)
    inside = canvas[180:360, 140:460, 0]
    assert float(np.percentile(inside, 90)) >= 200.0
    assert float(np.percentile(inside, 2)) <= 40.0


def test_opponent_letter_mask_recovers_white_text_on_cyan_hologram(monkeypatch):
    # InkModel(dark_below=100) only sees dark strokes -> completely blind to white-on-cyan RGB!
    monkeypatch.setattr(ctd_mask, "_session", InkModel(dark_below=100))
    page = np.full((400, 500, 3), (235, 175, 20), np.uint8)
    cv2.putText(page, "ALERT", (110, 220), cv2.FONT_HERSHEY_DUPLEX, 2.2, (252, 252, 252), 6)
    core = (90, 140, 400, 250)

    _, _, orig_letters = ctd_mask.letter_mask(page, core, with_letters=True)
    assert int(np.count_nonzero(orig_letters)) == 0

    opp = kd._opponent_letter_mask(page, core)
    assert opp is not None
    _, opp_mask, opp_letters = opp
    assert int(np.count_nonzero(opp_letters)) >= 500
    assert int(np.count_nonzero(opp_mask)) >= 500


def test_bubble_mask_crop_rasterizes_dict_and_recovers_shout_bubble_leftover(monkeypatch):
    from app.detector.boxes import BubbleBox
    from app.detector.bubble_mask import MASK_ROWS, bubble_mask_crop

    bmask = {
        "kind": "bubble",
        "bbox": [10, 20, 110, 120],
        "rows": [[[10, 90]] for _ in range(MASK_ROWS)],
    }
    crop = bubble_mask_crop(bmask, (10, 20, 110, 120))
    assert crop is not None
    assert crop.shape == (100, 100)
    assert crop.dtype == np.uint8
    assert int(crop[50, 50]) == 255
    assert int(crop[50, 2]) == 0

    # Non-overlapping or invalid mask returns None cleanly
    assert bubble_mask_crop(bmask, (200, 200, 250, 250)) is None
    assert bubble_mask_crop({"kind": "none", "bbox": [0, 0, 10, 10], "rows": []}, (0, 0, 10, 10)) is None

    # End-to-end check on KiuyhaTextDetector.leftover_boxes with verified shout bubble:
    # target_mask only covers bottom half, while leftover ink sits in top half of bubble interior.
    det = kd.KiuyhaTextDetector.__new__(kd.KiuyhaTextDetector)
    det.source_model = "test"
    target_mask = np.zeros((100, 100), dtype=np.uint8)
    target_mask[70:90, 30:70] = 255
    target = BubbleBox(10, 20, 110, 120, 0.9, target_mask, bubble_mask=bmask, mask_source="text_segmenter")

    leftover = np.zeros((100, 100), dtype=bool)
    leftover[15:30, 30:70] = True  # upper line missed in pass-1, well inside eroded bubble interior

    monkeypatch.setattr(kd, "still_reads", lambda clean, rect: True)
    monkeypatch.setattr(kd, "letter_mask", lambda clean, rect: ((10, 20, 110, 120), leftover))

    clean = np.full((150, 150, 3), 255, dtype=np.uint8)
    recovered = det.leftover_boxes(clean, [target])
    assert len(recovered) == 1
    assert recovered[0].y1 == 35 and recovered[0].y2 == 50


def test_anti_junk_keeps_low_conf_single_glyph_on_flat_white_paper():
    from app.detector.boxes import BubbleBox

    paper = np.full((100, 100, 3), 255, dtype=np.uint8)
    glyph = np.zeros((28, 22), dtype=bool)
    cv2.putText(glyph.view(np.uint8), "C", (3, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1, 2)
    box = BubbleBox(30, 30, 52, 58, 0.32, glyph.astype(np.uint8) * 255, letters=glyph, mask_source="text_segmenter")
    assert kd._passes_anti_junk(box, image=paper)

    dark_bg = np.full((100, 100, 3), 50, dtype=np.uint8)
    assert not kd._passes_anti_junk(box, image=dark_bg)


def test_build_mask_dilates_precise_ink_for_anti_alias_halo_while_preserving_panel_ink():
    from app.detector.boxes import BubbleBox
    from app.detector.ink_mask import CONTRAST_ARTWORK_MASK, PANEL_INK_MASK
    from app.detector.mask_builder import build_mask

    bg = np.full((80, 160, 3), 120, dtype=np.uint8)
    art_local = np.zeros((20, 20), dtype=np.uint8)
    art_local[8:12, 8:12] = 255
    art_box = BubbleBox(
        10, 10, 30, 30, 0.9, art_local,
        source_role="text_segmenter", mask_source=CONTRAST_ARTWORK_MASK, safe_to_inpaint=True,
    )
    panel_local = np.zeros((20, 20), dtype=np.uint8)
    panel_local[8:12, 8:12] = 255
    panel_box = BubbleBox(
        90, 10, 110, 30, 0.9, panel_local,
        source_role="text_segmenter", mask_source=PANEL_INK_MASK, safe_to_inpaint=True,
    )
    built = build_mask((80, 160), [art_box, panel_box], bg, repair_ink=False)
    # CONTRAST_ARTWORK receives 5x5 (~2px) halo dilation past original 18:22 core
    assert built[16, 20] > 127 and built[23, 20] > 127
    # PANEL_INK remains exact without outer dilation spilling onto panel frames
    assert built[18:22, 98:102].min() > 127
    assert built[16, 100] == 0


def test_cross_group_nms_keeps_smaller_distinct_bubble_in_corner_overlap():
    from app.detector.boxes import BubbleBox

    # Big diagonal / multi-line box [0, 0, 300, 300] with foreground at top-left
    big_letters = np.zeros((300, 300), dtype=bool)
    big_letters[20:140, 20:180] = True
    big_box = BubbleBox(
        0, 0, 300, 300, 0.92, big_letters.astype(np.uint8) * 255, letters=big_letters,
    )

    # Separate smaller box [190, 190, 295, 295] inside empty corner of big_box (IoU < 0.35, overlap_share = 1.0)
    small_letters = np.zeros((105, 105), dtype=bool)
    small_letters[15:90, 15:90] = True
    small_box = BubbleBox(
        190, 190, 295, 295, 0.85, small_letters.astype(np.uint8) * 255, letters=small_letters,
    )

    # Duplicate box on same text as big_box (high ink overlap inside smaller region) -> still suppressed
    dup_letters = np.zeros((100, 140), dtype=bool)
    dup_letters[10:90, 10:130] = True
    dup_box = BubbleBox(
        25, 25, 165, 125, 0.80, dup_letters.astype(np.uint8) * 255, letters=dup_letters,
    )

    kept = kd._cross_group_nms([big_box, small_box, dup_box])
    assert len(kept) == 2
    assert any(b.x1 == 190 and b.y1 == 190 for b in kept)







