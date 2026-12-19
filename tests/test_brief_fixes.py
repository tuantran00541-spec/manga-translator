from __future__ import annotations

from app.translation.waterfall_session import effective_char_budget
from app.render.page_renderer import _median_render_contrast
import numpy as np
from PIL import Image
import pytest
import app.pipelines.manga as manga


def test_effective_char_budget_floors_at_ninety_percent_source():
    assert effective_char_budget(12, "A" * 100) == 30
    assert effective_char_budget(30, "A" * 60) == 54
    assert effective_char_budget(80, "A" * 40) == 80
    assert effective_char_budget(None, "A" * 70) == 63
    assert effective_char_budget(6, "Bất tử") == 6


def test_median_render_contrast_ignores_unchanged_halo_pixels():
    bg_arr = np.full((20, 20, 3), 255, dtype=np.uint8)
    ren_arr = bg_arr.copy()
    ren_arr[8:12, 8:12] = 0  # 16 changed dark pixels
    bg = Image.fromarray(bg_arr)
    render = Image.fromarray(ren_arr)
    mask = np.ones((20, 20), bool)  # lots of halo pixels identical to paper
    box = (0, 0, 20, 20)
    assert _median_render_contrast(bg, render, mask, box) == 255.0
    assert _median_render_contrast(bg, bg.copy(), mask, box) == 0.0


def test_missing_manga_model_fails_loudly(monkeypatch, tmp_path):
    missing = tmp_path / "kiuyha-manga-yolo26s.onnx"
    present_webtoon = tmp_path / "nextleg.onnx"
    present_webtoon.write_bytes(b"x")
    monkeypatch.setattr(manga, "MANGA_TEXT_MODEL", missing)
    monkeypatch.setattr(manga, "KIUYHA_TEXT_MODEL", present_webtoon)
    with pytest.raises(FileNotFoundError, match="refusing to fall back"):
        manga.resolve_manga_model_path()
    assert manga.resolve_manga_model_path(present_webtoon) == present_webtoon
    with pytest.raises(FileNotFoundError):
        manga.resolve_manga_model_path(missing)


def test_reader_first_pass2_propagates_learned_setting_via_chapter_updates(monkeypatch):
    from app.ai_providers import resolve_provider
    from app.translation.reader_first import ReaderFirstClient

    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    client = ReaderFirstClient(provider, "test-model", "test-key", target_lang="vi")
    client._stable_pass2_context = {
        "target_lang": "Vietnamese",
        "story_notes": "",
        "setting": "",
        "characters": {},
        "address": {},
        "glossary": {},
    }
    captured_prompts: list[str] = []

    def _fake_chat(messages, **kwargs):
        captured_prompts.append(messages[0]["content"])
        return {"translations": [{"id": 1, "text": "Xin chào"}]}, "", {}, None

    monkeypatch.setattr(client, "_call_chat_json", _fake_chat)
    client._translate_script_chunk(
        [{"id": 1, "src": "Hello"}],
        story_notes="",
        existing_setting="Cổ đại võ hiệp",
        known_characters={},
        known_address={},
        known_glossary={},
    )
    assert len(captured_prompts) == 1
    assert '"setting": ""' in captured_prompts[0]
    assert 'chapter_updates = {"setting": "Cổ đại võ hiệp"}' in captured_prompts[0]


def test_cap_mask_ratio_uses_floor_at_rounding_boundary():
    from app.detector.boxes import BubbleBox

    letters = np.zeros((10, 10), dtype=np.uint8)
    letters[5, 5] = 255
    letters[5, 6] = 255
    letters[6, 5] = 255
    letters[6, 6] = 255
    letters[5, 7] = 255  # lpx = 5, 2.5 * 5 = 12.5 -> round=13 (no-op), floor=12
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[4:7, 4:8] = 255  # 12 px
    mask[0, 0] = 255      # 13th px far away -> must be trimmed
    box = BubbleBox(0, 0, 10, 10, 0.9, mask=mask, letters=letters)
    capped = manga._cap_mask_ratio(box, max_ratio=2.5)
    assert int((capped.mask > 127).sum()) == 12
    assert capped.mask[0, 0] == 0
