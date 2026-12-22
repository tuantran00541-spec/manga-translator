import io

import numpy as np
import pytest
from PIL import Image

from app.export_pages import ExportOptions, finish_page, split_rows


def test_options_are_checked_and_the_default_keeps_the_old_archive():
    assert ExportOptions.parse().default
    assert ExportOptions.parse("JPEG", 120, 800, 3000, "ch 01/../", "CBZ") == ExportOptions("jpg", 100, 800, 3000, "ch01..", "cbz")
    for bad in ({"fmt": "gif"}, {"width": 100}, {"split": 50}, {"archive": "rar"}):
        with pytest.raises(ValueError):
            ExportOptions.parse(**bad)


def test_a_tall_page_is_cut_at_a_quiet_gutter_below_the_limit():
    page = np.full((5000, 400, 3), 255, np.uint8)
    rng = np.random.default_rng(0)
    page[:2600] = rng.integers(0, 255, (2600, 400, 3))
    page[2700:] = rng.integers(0, 255, (2300, 400, 3))
    cuts = split_rows(page, 3000)
    assert len(cuts) == 1 and 2600 <= cuts[0] <= 2700


def test_a_page_is_resized_cut_and_encoded():
    page = Image.new("RGB", (1600, 9000), "white")
    files = finish_page(page, ExportOptions.parse("jpg", 85, 800, 2000))
    sizes = [Image.open(io.BytesIO(data)).size for data in files]
    assert all(width == 800 for width, _ in sizes) and sum(height for _, height in sizes) == 4500
    assert max(height for _, height in sizes) <= 2000


def test_webp_cuts_a_page_taller_than_it_can_hold():
    files = finish_page(Image.new("RGB", (100, 20000), "white"), ExportOptions.parse("webp"))
    assert len(files) == 2 and all(Image.open(io.BytesIO(d)).height <= 16000 for d in files)


def test_jpg_strip_height_caps_at_60000_pixels_and_splits_tall_strips():
    from app.export_pages import EXPORT_MAX_STRIP_HEIGHT, _format_height_limit

    opts = ExportOptions.parse("jpg", 80)
    assert EXPORT_MAX_STRIP_HEIGHT == 60000
    assert _format_height_limit(opts) == 60000
    files = finish_page(Image.new("RGB", (100, 62000), "white"), opts)
    heights = [Image.open(io.BytesIO(d)).height for d in files]
    assert len(files) == 2
    assert sum(heights) == 62000
    assert all(h <= 60000 for h in heights)


def test_png_strip_height_caps_at_60000_and_splits_tall_strips():
    from app.export_pages import _format_height_limit

    assert _format_height_limit(ExportOptions.parse("png")) == 60000
    # An explicit smaller split still wins over the cap.
    assert _format_height_limit(ExportOptions.parse("png", 90, 0, 30000)) == 30000
    files = finish_page(Image.new("RGB", (100, 62000), "white"), ExportOptions.parse("png"))
    heights = [Image.open(io.BytesIO(d)).height for d in files]
    assert len(files) == 2 and sum(heights) == 62000 and all(h <= 60000 for h in heights)
    assert len(finish_page(Image.new("RGB", (100, 60000), "white"), ExportOptions.parse("png"))) == 1


def test_output_pieces_respect_pixel_budget(monkeypatch):
    import app.export_pages as export_pages

    monkeypatch.setattr(export_pages, "MAX_IMAGE_PIXELS", 1_000_000)
    files = finish_page(Image.new("RGB", (100, 20000), "white"), ExportOptions.parse("png"))
    sizes = [Image.open(io.BytesIO(d)).size for d in files]
    assert sum(h for _, h in sizes) == 20000
    assert all(w * h <= 1_000_000 for w, h in sizes)


def test_upscale_beyond_pixel_budget_is_rejected_before_resize(monkeypatch):
    import app.export_pages as export_pages

    monkeypatch.setattr(export_pages, "MAX_IMAGE_PIXELS", 1_000_000)
    # 100x5000 -> width 640 projects 640x32000 = 20.48M px > 1M budget.
    with pytest.raises(ValueError, match="pixel"):
        finish_page(Image.new("RGB", (100, 5000), "white"), ExportOptions.parse("png", 90, 640))
    # Upscale inside the budget still works: 100x500 -> 320x1600 = 512k px.
    files = finish_page(Image.new("RGB", (100, 500), "white"), ExportOptions.parse("png", 90, 320))
    assert Image.open(io.BytesIO(files[0])).size == (320, 1600)
    # Downscale still over budget splits instead of rejecting: 400x20000 -> 320x16000.
    files = finish_page(Image.new("RGB", (400, 20000), "white"), ExportOptions.parse("png", 90, 320))
    sizes = [Image.open(io.BytesIO(d)).size for d in files]
    assert sum(h for _, h in sizes) == 16000
    assert all(w * h <= 1_000_000 for w, h in sizes)


def test_width_overflow_is_a_value_error_and_png_wide_succeeds():
    with pytest.raises(ValueError, match="66000.*JPEG"):
        finish_page(Image.new("RGB", (66000, 10), "white"), ExportOptions.parse("jpg"))
    with pytest.raises(ValueError, match="17000.*WEBP"):
        finish_page(Image.new("RGB", (17000, 10), "white"), ExportOptions.parse("webp"))
    files = finish_page(Image.new("RGB", (66000, 10), "white"), ExportOptions.parse("png"))
    assert len(files) == 1 and Image.open(io.BytesIO(files[0])).size == (66000, 10)
