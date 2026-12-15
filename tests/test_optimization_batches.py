from __future__ import annotations

from pathlib import Path
import numpy as np

from app.downloader.slicer import _detect_text_forbidden_rows
from app.translation.vision import is_untranslated_leak
from app.translation.waterfall_session import dedup_chapter_items


def test_is_untranslated_leak_catches_single_word_and_source_echo():
    assert is_untranslated_leak("HONESTLY,", "HONESTLY,") is True
    assert is_untranslated_leak("WAIT!", "WAIT!") is True
    assert is_untranslated_leak("STOP!", "") is True
    assert is_untranslated_leak("YOU FOOL", "YOU FOOL") is True

    # Valid Vietnamese, game tokens, and locked proper names must pass
    assert is_untranslated_leak("Thật tình,", "HONESTLY,") is False
    assert is_untranslated_leak("HP 100", "HP 100") is False
    assert is_untranslated_leak("SSS", "SSS") is False
    assert is_untranslated_leak("Kunon", "Kunon", allowed_terms={"Kunon"}) is False
    assert is_untranslated_leak("HONESTLY,", "HONESTLY,", target_lang="en") is False


def test_dedup_chapter_items_preserves_ocr_text():
    pages = [{
        "original": "p0.png",
        "height": 1000,
        "text_objects": [{
            "id": "t1",
            "region": {"x1": 100, "y1": 100, "x2": 220, "y2": 180},
            "ocr_text": "Wait a second!",
            "verified_balloon": True,
        }],
    }]
    items, _, _ = dedup_chapter_items(pages, [0])
    assert len(items) == 1
    assert items[0].ocr_text == "Wait a second!"


def test_slicer_detect_text_forbidden_rows_tiles_tall_band_and_bridges_double_bubble_neck():
    img = np.full((3400, 800, 3), 255, dtype=np.uint8)
    tile_heights: list[int] = []

    class _FakeDetector:
        def raw_boxes(self, band):
            tile_heights.append(band.shape[0])
            # Return two vertically adjacent lobes inside the first tile with a 90px white neck
            if len(tile_heights) == 1:
                return [
                    (200, 400, 420, 480, 0.95),
                    (210, 570, 410, 650, 0.95),
                ]
            return []

    forbidden = _detect_text_forbidden_rows(img, 200, 3200, _FakeDetector())
    assert forbidden is not None
    # Must have tiled the ~3400px band into <=1600px chunks instead of 1 giant letterbox call
    assert len(tile_heights) >= 2
    assert all(th <= 1600 for th in tile_heights)
    # White neck between y=480 and y=570 (offset by band_y1=0) must be forbidden!
    assert bool(forbidden[525]) is True


def test_save_manifest_raw_respects_dirty_page_indices(tmp_path, monkeypatch):
    import app.manifest_utils as mu

    monkeypatch.setattr(mu, "PROCESSED_DIR", tmp_path)
    ext_calls: list[int] = []
    prune_calls: list[int] = []
    monkeypatch.setattr(mu, "externalize_page_masks", lambda d, idx, boxes, created_paths=None: ext_calls.append(idx))
    monkeypatch.setattr(mu, "prune_page_masks", lambda d, idx, boxes: prune_calls.append(idx))

    manifest = {"pages": [{"boxes": []}, {"boxes": []}, {"boxes": []}]}
    mu.save_manifest_raw("ch_dirty", manifest, dirty_page_indices={1})
    assert ext_calls == [1]
    assert prune_calls == [1]


def test_kiuyha_detector_lazy_loads_aux_session(monkeypatch):
    import app.detector.kiuyha_detector as kd

    loaded_paths: list[str] = []

    class _FakeInp:
        name = "images"
        shape = [1, 3, 640, 640]

    class _FakeSess:
        def get_inputs(self):
            return [_FakeInp()]

    def _fake_make_session(p):
        loaded_paths.append(str(p))
        return _FakeSess()

    monkeypatch.setattr(kd, "make_session", _fake_make_session)
    monkeypatch.setattr(kd, "validate_kiuyha_session", lambda s: None)
    monkeypatch.setattr(kd, "_resolve_aux_model_path", lambda p: Path("aux_model.onnx"))

    det = kd.KiuyhaTextDetector("primary_model.onnx")
    # __init__ must ONLY load primary, NOT aux!
    assert loaded_paths == ["primary_model.onnx"]
    # Accessing _aux_session lazily loads aux once
    assert det._aux_session is not None
    assert loaded_paths == ["primary_model.onnx", "aux_model.onnx"]
    _ = det._aux_session
    assert len(loaded_paths) == 2


def test_verify_cleanup_uses_in_memory_arrays_without_decode(monkeypatch):
    import app.inpaint.cleanup_verification as cv_mod

    decode_called = False

    def _fail_decode(_val):
        nonlocal decode_called
        decode_called = True
        return None

    monkeypatch.setattr(cv_mod, "decode_mask_value", _fail_decode)
    raw = np.full((100, 100, 3), 255, dtype=np.uint8)
    raw[30:50, 30:50] = 0
    clean = np.full((100, 100, 3), 255, dtype=np.uint8)
    letters = np.zeros((40, 40), dtype=np.uint8)
    letters[10:30, 10:30] = 255
    page = {
        "boxes": [{
            "x1": 20, "y1": 20, "x2": 60, "y2": 60,
            "safe_to_inpaint": True,
            "_letters_array": letters,
            "letters_mask": "data:image/png;base64,unused",
        }],
    }
    cv_mod.verify_cleanup(page, raw, clean)
    assert decode_called is False


def test_review_queue_ui_contracts_present():
    root = Path(__file__).resolve().parents[1]
    proofing = (root / "app/static/js/review-stitch/proofing.js").read_text(encoding="utf-8")
    inspector = (root / "app/static/js/editor-inspector.js").read_text(encoding="utf-8")
    chrome = (root / "app/static/js/review-stitch/studio-chrome.js").read_text(encoding="utf-8")

    assert "objectReviewReasons" in proofing
    assert "review-issue-jump-btn" in proofing
    assert "review-proof-issues-only" in proofing
    assert "translation_language_issue" in inspector
    assert "below_readable_floor" in inspector
    assert "koharu-page-issue-badge" in chrome
