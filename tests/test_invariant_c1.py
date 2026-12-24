"""I-C1: re-clean only where residual ink is measured; clean regions untouched."""
from __future__ import annotations

import cv2
import numpy as np

from app.detector.boxes import BubbleBox
from app.detector.kiuyha_detector import _attach_bubble_masks
from app.detector.mask_builder import build_mask
from tests.helpers import mask_border_intersection
from app.inpaint.cleanup_verification import (
    residual_gated_reclean_boxes,
    residual_ink_mask,
)

RECT = (60, 60, 260, 160)


def _raw_with_text():
    img = np.full((240, 340, 3), 255, dtype=np.uint8)
    cv2.putText(img, "HELLO", (80, 115), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (10, 10, 10), 3)
    cv2.putText(img, "WORLD", (80, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (10, 10, 10), 3)
    return img


def _target():
    return BubbleBox(*RECT, 0.9, np.full((100, 200), 255, np.uint8),
                     safe_to_inpaint=True, mask_source="text_segmenter")


def test_c1_residual_measured_only_when_ink_survives():
    raw = _raw_with_text()
    found = residual_ink_mask(raw, raw.copy(), RECT)
    assert found is not None
    _rect, _mask, residual_count, ink_count = found
    assert residual_count >= 12 and ink_count >= residual_count

    clean = raw.copy()
    clean[RECT[1]:RECT[3], RECT[0]:RECT[2]] = 255
    found_clean = residual_ink_mask(raw, clean, RECT)
    assert found_clean is None or found_clean[2] < 12


def test_c1_faded_ghost_ink_is_residual():
    raw = _raw_with_text()
    clean = raw.copy()
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    ghost = (gray < 60)
    clean[ghost] = (185, 185, 185)  # faded but still readable ink
    found = residual_ink_mask(raw, clean, RECT)
    assert found is not None and found[2] >= 12


def test_c1_clean_region_produces_no_reclean_box():
    raw = _raw_with_text()
    clean = raw.copy()
    clean[RECT[1]:RECT[3], RECT[0]:RECT[2]] = 255
    candidate = BubbleBox(*RECT, 0.8, np.full((100, 200), 255, np.uint8),
                          safe_to_inpaint=True, mask_source="text_segmenter")
    boxes = residual_gated_reclean_boxes(raw, clean, [candidate], [_target()])
    assert boxes == [], "a measured-clean region must stay untouched"


def test_c1_reclean_mask_comes_from_residual_not_old_mask():
    raw = _raw_with_text()
    clean = raw.copy()
    # First pass cleaned the top line only; the bottom line survives.
    clean[70:120, 70:260] = 255
    candidate = BubbleBox(*RECT, 0.8, np.full((100, 200), 255, np.uint8),
                          safe_to_inpaint=True, mask_source="text_segmenter")
    boxes = residual_gated_reclean_boxes(raw, clean, [candidate], [_target()])
    assert len(boxes) == 1
    box = boxes[0]
    assert box.mask_source == "residual_ink"
    mask = box.mask > 127
    # Residual (bottom line) is covered...
    bottom_ink = (cv2.cvtColor(raw[120:160, 80:240], cv2.COLOR_BGR2GRAY) < 60)
    covered = mask[120 - RECT[1]:160 - RECT[1], 80 - RECT[0]:240 - RECT[0]]
    assert float(np.count_nonzero(covered & bottom_ink)) / float(np.count_nonzero(bottom_ink)) > 0.9
    # ...but the already-clean top line is not repainted.
    assert int(np.count_nonzero(mask[10:55, :])) == 0
    # The old full-rectangle candidate mask is not reused verbatim.
    assert int(np.count_nonzero(mask)) < mask.size // 4


def test_c1_two_rounds_clear_residual_and_respect_m1():
    img = np.full((420, 480, 3), 180, dtype=np.uint8)
    cv2.ellipse(img, (240, 190), (160, 130), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (240, 190), (160, 130), 0, 0, 360, (15, 15, 15), 5)
    rim_mask = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 60
    cv2.putText(img, "WAIT A", (120, 175), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (10, 10, 10), 4)
    cv2.putText(img, "SECOND!", (125, 255), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (10, 10, 10), 4)
    text_mask = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 60) & ~rim_mask
    bx1, by1, bx2, by2 = 75, 55, 405, 345
    letters = text_mask[by1:by2, bx1:bx2].astype(np.uint8) * 255
    box = BubbleBox(bx1, by1, bx2, by2, 0.95, letters.copy(),
                    safe_to_inpaint=True, letters=letters)
    _attach_bubble_masks(img, [box])

    clean = img.copy()  # nothing cleaned yet: full residual
    rounds = 0
    for _ in range(2):
        boxes = residual_gated_reclean_boxes(img, clean, [], [box])
        if not boxes:
            break
        rounds += 1
        built = build_mask(img.shape[:2], boxes, img, clamp_compact_bubbles=True)
        # I-M1 re-checked after every residual re-mask.
        assert mask_border_intersection(built, boxes, img) == 0
        assert int(np.count_nonzero((built > 127) & rim_mask)) == 0
        clean[built > 127] = 255
    assert rounds >= 1
    # After at most two rounds the residual is gone.
    assert residual_gated_reclean_boxes(img, clean, [], [box]) == []
    assert int(np.count_nonzero((cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY) < 60) & text_mask)) == 0


def test_pipeline_fingerprint_stale_detection_and_page_leftover_boxes():
    from app.manifest_utils import stale_clean_by_fingerprint
    from app.page_processing import compute_clean_pipeline_fingerprint

    class DummyDet:
        pass

    class DummyInp:
        lama_model_path = ""

    fp = compute_clean_pipeline_fingerprint(DummyDet(), DummyInp())
    assert len(fp) == 16
    manifest = {
        "pages": [
            {"clean": "c0.png", "clean_pipeline_fingerprint": fp},
            {"clean": "c1.png", "clean_pipeline_fingerprint": "old_fp_00000000"},
            {"clean": "c2.png"},  # legacy/mock without recorded fingerprint stays intact
        ]
    }
    assert stale_clean_by_fingerprint(manifest, fp) == [1]


def test_clean_pipeline_fingerprint_tracks_clean_path_source_changes(tmp_path, monkeypatch):
    from app import page_processing as pp

    required = {
        "app/parameters.py",
        "app/detector/mask_builder.py",
        "app/inpaint/lama_inpainter.py",
    }
    listed = set(pp._CLEAN_PIPELINE_SOURCE_FILES)
    assert required <= listed
    assert all((pp._APP_ROOT / rel).is_file() for rel in listed)

    class DummyDet:
        pass

    class DummyInp:
        lama_model_path = ""

    source = tmp_path / "covered.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.setattr(pp, "_CLEAN_PIPELINE_SOURCE_FILES", (str(source),))

    pp._file_digest_token.cache_clear()
    first = pp.compute_clean_pipeline_fingerprint(DummyDet(), DummyInp())
    pp._file_digest_token.cache_clear()
    assert pp.compute_clean_pipeline_fingerprint(DummyDet(), DummyInp()) == first

    source.write_text("VALUE = 2  # edited\n", encoding="utf-8")
    pp._file_digest_token.cache_clear()
    assert pp.compute_clean_pipeline_fingerprint(DummyDet(), DummyInp()) != first
    pp._file_digest_token.cache_clear()


def test_ic1_clean_bright_bubble_on_dark_background_produces_no_false_residual():
    """I-C1: clean bright bubble surrounded by dark art must not invert Otsu polarity into residual ink."""
    from app.detector.bubble_mask import derive_bubble_mask

    raw = np.full((340, 400, 3), 24, dtype=np.uint8)
    cv2.ellipse(raw, (200, 170), (140, 110), 0, 0, 360, (12, 12, 12), -1)
    cv2.ellipse(raw, (200, 170), (132, 102), 0, 0, 360, (252, 252, 252), -1)
    clean = raw.copy()
    cv2.putText(raw, "HELLO!", (125, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (15, 15, 15), 3)

    bm = derive_bubble_mask(raw, (110, 130, 290, 210))
    assert bm is not None and bm.get("kind") == "bubble"
    target = BubbleBox(40, 40, 360, 300, 0.9, bubble_mask=bm)
    cand = BubbleBox(40, 40, 360, 300, 0.5)  # simulate leftover candidate missing bubble_mask

    # Cleaned white interior must produce ZERO Pass 2 residual boxes!
    assert residual_gated_reclean_boxes(raw, clean, [cand], [target]) == []


def test_fingerprint_tokens_track_same_path_content_change_without_cache_clear(tmp_path, monkeypatch):
    """Digest/stat tokens must key on (path, mtime_ns, size), not path
    alone: editing a covered source (or swapping a model file) at the
    same path in a long-lived process must change the fingerprint
    without anyone remembering to cache_clear()."""
    import os

    from app import page_processing as pp

    class DummyDet:
        pass

    class DummyInp:
        lama_model_path = ""

    source = tmp_path / "covered.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.setattr(pp, "_CLEAN_PIPELINE_SOURCE_FILES", (str(source),))
    first = pp.compute_clean_pipeline_fingerprint(DummyDet(), DummyInp())
    assert pp.compute_clean_pipeline_fingerprint(DummyDet(), DummyInp()) == first

    # Same size, different content, newer mtime: no cache_clear anywhere.
    source.write_text("VALUE = 2\n", encoding="utf-8")
    st = source.stat()
    os.utime(source, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert pp.compute_clean_pipeline_fingerprint(DummyDet(), DummyInp()) != first

    model = tmp_path / "model.onnx"
    model.write_bytes(b"weights-v1")
    token_v1 = pp._file_stat_token(str(model))
    model.write_bytes(b"weights-v2-longer")
    assert pp._file_stat_token(str(model)) != token_v1


def test_c1_starburst_with_rect_bubble_mask_and_clean_core_produces_zero_residual():
    """Bright spiky/starburst core on black border with bubble_mask=None/rect
    must not trigger inverted Otsu polarity as giant residual ink after clean."""
    raw = np.zeros((320, 440, 3), dtype=np.uint8)
    pts = np.array([
        [60, 160], [110, 90], [180, 60], [260, 60], [330, 90], [380, 160],
        [330, 230], [260, 260], [180, 260], [110, 230],
    ], dtype=np.int32)
    cv2.fillPoly(raw, [pts], (254, 254, 254))
    # Jagged black spikes encroaching on edges
    for ang in range(0, 360, 15):
        rad = np.deg2rad(ang)
        x_in = int(220 + 135 * np.cos(rad))
        y_in = int(160 + 82 * np.sin(rad))
        x_out = int(220 + 170 * np.cos(rad))
        y_out = int(160 + 110 * np.sin(rad))
        cv2.line(raw, (x_in, y_in), (x_out, y_out), (0, 0, 0), 3)
    clean = raw.copy()
    cv2.putText(raw, "STRONGEST ASSASSIN", (115, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (10, 10, 10), 2)

    rect = (50, 50, 390, 270)
    found = residual_ink_mask(raw, clean, rect, bubble_mask={"kind": "rect", "bbox": list(rect)})
    assert found is None or found[2] < 12
    target = BubbleBox(*rect, 0.85, np.zeros((220, 340), dtype=np.uint8), safe_to_inpaint=True, mask_source="text_segmenter")
    assert residual_gated_reclean_boxes(raw, clean, [], [target]) == []
