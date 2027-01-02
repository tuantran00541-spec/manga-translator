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


