"""Thin compatibility facade for text rendering (split into effects, rotate, box_draw, autofit)."""
from __future__ import annotations

import math
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from app.detector.bubble_mask import mask_inscribed_rect
from app.render.font_catalog import is_zero_font_spec
from app.render.layout_plan import LayoutPlan, RasterLayer
from app.render.composition import compose_text, _interior, _exclude_art
from app.parameters import (
    MAX_FONT_SIZE,
    RENDER_AUTO_STROKE_WIDTH,
    RENDER_DEFAULT_PADDING,
    RENDER_MIN_READABLE_FONT_SIZE,
    RENDER_PADDING_RATIO_MAX,
    RENDER_SAFE_CAPTION_EXPANSION,
    RENDER_SAFE_CAPTION_EXPANSION_RATIO,
    RENDER_STROKE_WIDTH_MAX,
)
from app.render.font_metrics import (
    LOW_CONTRAST_RATIO,
    MAX_RASTER_FONT_PX,
    LOW_CONTRAST_STROKE_WIDTH,
    MinimumReadableLayoutError,
    _calc_line_height,
    _contrast,
    _light_background_grey,
    _line_start_x,
    _luminance,
    auto_detect_text_color,
    drawable,
    font_draws_text,
    get_font_object,
    get_font_path,
    list_available_fonts,
    measure_line_ink,
    parse_color,
)
from app.render.text_fitting import (
    DEFAULT_BODY_FONT_SIZE,
    ENLARGED_MIN_FONT_SIZE,
    ENLARGE_GROW_RATIO,
    REFERENCE_PAGE_WIDTH,
    SOURCE_FLOOR_RATIO,
    SOURCE_MATCH_MAX_FONT_SIZE,
    _CURVED_CONTAINERS,
    _anchored_top,
    _band_line_centres,
    _band_line_spans,
    _box_frame,
    _derived_mask,
    _fit_text,
    _fits,
    _preserves_wrapped_text,
    _lines_fit_ellipse,
    _lines_fit_spans,
    _mask_bands,
    _mask_centroid,
    _mask_layout_y,
    _resolve_mask,
    _screen_frame,
    _trim_mask_to_letters,
    _wrap_text,
)

from app.render.text_autofit import auto_fit
from app.render.text_box_draw import render_text_in_box
from app.render.text_effects import (
    ANCHOR_SHIFT_CAP,
    FRAME_MATCH_SLACK,
    _adapt_palette,
    _art_ink,
    _background_luminances,
    _composite_rgba,
    _draw_gradient_line,
    _draw_outer_glow,
    _gradient_rgb_array,
    _is_invisible_measured_fill,
    _local_contrast,
    _mask_frame_coherent,
    _parse_color_profile,
)
from app.render.text_rotate import (
    _horizontal_block_fits_frame,
    _normalize_render_angle,
    _render_rotated_text_in_box,
    _render_vertical_rotated_text_in_box,
    _rotated_virtual_frame,
    _vertical_safe_frame,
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
