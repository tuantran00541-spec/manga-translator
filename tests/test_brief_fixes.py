from __future__ import annotations

from app.translation.waterfall_session import effective_char_budget
from app.render.page_renderer import _median_render_contrast
import numpy as np
from PIL import Image
import pytest
import app.pipelines.manga as manga


def test_effective_char_budget_floors_at_ninety_percent_source():
    assert effective_char_budget(12, "A" * 100) == 90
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
