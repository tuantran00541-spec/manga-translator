"""Thin compatibility facade for text rendering (split into effects, rotate, box_draw, autofit)."""
from __future__ import annotations



from app.render.font_metrics import (
    _calc_line_height,
    drawable,
    font_draws_text,
    get_font_object,
    list_available_fonts,
)
from app.render.text_fitting import (
    _box_frame,
    _derived_mask,
    _fit_text,
    _mask_bands,
    _mask_centroid,
    _trim_mask_to_letters,
    _wrap_text,
)

from app.render.text_autofit import auto_fit
from app.render.text_box_draw import render_text_in_box
from app.render.text_effects import (
    ANCHOR_SHIFT_CAP,
    FRAME_MATCH_SLACK,
    _art_ink,
    _local_contrast,
    _mask_frame_coherent,
    _parse_color_profile,
)

__all__ = [
    "ANCHOR_SHIFT_CAP",
    "FRAME_MATCH_SLACK",
    "_derived_mask",
    "_mask_centroid",
    "_trim_mask_to_letters",
    "auto_fit",
    "font_draws_text",
    "list_available_fonts",
    "render_text_in_box",
]
