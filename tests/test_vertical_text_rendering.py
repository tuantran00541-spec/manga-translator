from __future__ import annotations

import numpy as np
from PIL import Image

from app.render.text_renderer import render_text_in_box


def _dark_pixels(image: Image.Image) -> int:
    return int((np.asarray(image.convert("L")) < 128).sum())


def test_tall_narrow_scream_stacks_upright_inside_frame():
    image = Image.new("RGB", (600, 800), "white")
    box = (100, 50, 190, 500)
    text = "GÀOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOO!"
    stats: dict = {}
    out = render_text_in_box(
        image, text, box, fill="#000000", stats=stats,
        compose_layout=True, anchor_center=(145, 275), wrap_width=90,
        source_cap_px=28, container="bubble", keep_compounds=True,
    )
    assert not stats.get("vertical_rotated")
    assert stats["size"] >= 16 and stats["lines"] >= 4
    ix1, iy1, ix2, iy2 = stats["ink_box"]
    assert 100 <= ix1 < ix2 <= 190 and 50 <= iy1 < iy2 <= 500
    assert (iy2 - iy1) > (ix2 - ix1), "stacked upright scream must fill down the tall frame"
    assert _dark_pixels(out) > 0


def test_ultra_narrow_vertical_strip_switches_to_vertical_and_stays_contained():
    image = Image.new("RGB", (600, 800), "white")
    box = (100, 50, 120, 240)
    text = "ONEPUNCHMAN"
    stats: dict = {}
    out = render_text_in_box(
        image, text, box, fill="#000000", stats=stats,
        compose_layout=True, container="free", padding=2, stroke_width=0,
    )
    assert stats.get("vertical_rotated") is True
    assert stats.get("writing_mode") == "vertical-rotated"
    assert stats.get("angle_deg") == -90.0
    assert stats["size"] >= 12
    ix1, iy1, ix2, iy2 = stats["ink_box"]
    assert 100 <= ix1 < ix2 <= 120 and 50 <= iy1 < iy2 <= 240
    assert (iy2 - iy1) > (ix2 - ix1)
    assert _dark_pixels(out) > 0


def test_tall_narrow_frame_keeps_horizontal_when_it_fits_readably():
    image = Image.new("RGB", (600, 800), "white")
    stats: dict = {}
    render_text_in_box(image, "OK!", (100, 50, 180, 260), fill="#000000", stats=stats)
    assert not stats.get("vertical_rotated")
    assert stats["size"] >= 12
    ix1, iy1, ix2, iy2 = stats["ink_box"]
    assert 100 <= ix1 < ix2 <= 180 and 50 <= iy1 < iy2 <= 260


def test_wide_frame_stays_horizontal():
    image = Image.new("RGB", (600, 800), "white")
    stats: dict = {}
    render_text_in_box(
        image, "Ta đã bảo ngươi đừng gọi ta là Các Chủ.", (150, 100, 450, 280),
        fill="#000000", stats=stats,
    )
    assert not stats.get("vertical_rotated")
    assert stats["lines"] >= 1 and stats["size"] >= 12
    ix1, iy1, ix2, iy2 = stats["ink_box"]
    assert 150 <= ix1 < ix2 <= 450 and 100 <= iy1 < iy2 <= 280
