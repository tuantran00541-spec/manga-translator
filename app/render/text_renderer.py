"""Unified compatibility facade for single-box text rendering."""
from __future__ import annotations

from app.render.balloon_layout import _derived_mask
from app.render.font_metrics import (
    _calc_line_height,
    drawable,
    font_draws_text,
    get_font_object,
    list_available_fonts,
    parse_color,
)
from app.render.page_renderer import _wrap_text, render_text_objects
from app.schemas import RenderRequest


def _parse_color_profile(color_profile: dict | None):
    if not isinstance(color_profile, dict):
        return None, None, None, None, None, 0
    prof_fill = parse_color(color_profile.get("fill"), default=None) if color_profile.get("fill") else None
    grad_dir: str | None = None
    grad_stops: list[tuple[int, int, int]] | None = None
    grad = color_profile.get("gradient")
    if isinstance(grad, dict):
        d = str(grad.get("direction") or "").strip().lower()
        raw_stops = grad.get("stops") or []
        if d in ("vertical", "horizontal") and isinstance(raw_stops, (list, tuple)) and len(raw_stops) >= 2:
            parsed = [parse_color(s, default=None) for s in raw_stops[:5]]
            if all(p is not None for p in parsed):
                grad_dir = d
                grad_stops = parsed
    prof_stroke = parse_color(color_profile.get("stroke_color"), default=None) if color_profile.get("stroke_color") else None
    prof_glow = parse_color(color_profile.get("glow_color"), default=None) if color_profile.get("glow_color") else None
    try:
        prof_stroke_w = max(0, int(color_profile.get("stroke_width") or 0))
    except (TypeError, ValueError):
        prof_stroke_w = 0
    return prof_fill, grad_dir, grad_stops, prof_stroke, prof_glow, prof_stroke_w


def render_text_in_box(
    image,
    text: str,
    box,
    *,
    fill="auto",
    font_size="auto",
    is_bold: bool = False,
    font_name: str = "default",
    stroke_width="auto",
    stroke_color="auto",
    bg_color: str = "transparent",
    corner_radius: int = 0,
    horizontal_align: str = "center",
    vertical_align: str = "middle",
    rotation: float = 0.0,
    color_profile=None,
    stats=None,
    **_extra,
):
    """Draw one text box via the unified deterministic page_renderer."""
    x1, y1, x2, y2 = (int(v) for v in box)
    obj = {
        "id": "box0",
        "translation": str(text or ""),
        "region": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        "rotation": float(rotation or 0.0),
        "ocr_color_profile": color_profile,
        "style": {
            "color": fill,
            "font": font_name or "default",
            "fontSize": font_size,
            "bold": bool(is_bold),
            "strokeWidth": stroke_width,
            "strokeColor": stroke_color,
            "bgColor": bg_color,
            "cornerRadius": corner_radius,
            "horizontalAlign": horizontal_align,
            "verticalAlign": vertical_align,
        },
    }
    verdicts: list[dict] = []
    req = RenderRequest(chapter_id="single", page_index=0, translations={"box0": str(text or "")})
    render_text_objects(
        image, req, [obj],
        {}, {}, {}, {}, {}, {}, {}, {}, {}, {},
        verdicts=verdicts,
    )
    if isinstance(stats, dict) and verdicts:
        stats.update(verdicts[0])
    return image


__all__ = [
    "_calc_line_height",
    "_derived_mask",
    "_parse_color_profile",
    "_wrap_text",
    "drawable",
    "font_draws_text",
    "get_font_object",
    "list_available_fonts",
    "render_text_in_box",
]
