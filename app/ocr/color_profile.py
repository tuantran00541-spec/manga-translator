"""Pure source-color profile helpers shared by OCR identity and visual metadata."""
from __future__ import annotations

import copy
import re

_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
RAW_COLOR_SAMPLE_VERSION = 1


def has_raw_color_profile(profile) -> bool:
    return (isinstance(profile, dict) and profile.get("source") == "raw"
            and profile.get("sample_version") == RAW_COLOR_SAMPLE_VERSION
            and bool(_HEX_RE.fullmatch(str(profile.get("fill") or ""))))


def has_manual_color_profile(profile) -> bool:
    return (isinstance(profile, dict) and profile.get("source") == "manual"
            and bool(_HEX_RE.fullmatch(str(profile.get("fill") or ""))))


def normalize_color_profile(raw) -> dict | None:
    if not isinstance(raw, dict):
        return None
    fill = str(raw.get("fill") or "").strip().lower()
    if not _HEX_RE.match(fill):
        return None
    out: dict = {"fill": fill}
    if has_raw_color_profile(raw):
        out.update(source="raw", sample_version=RAW_COLOR_SAMPLE_VERSION)
        pixels = raw.get("sample_pixels")
        if type(pixels) is int and pixels > 0:
            out["sample_pixels"] = pixels
    elif has_manual_color_profile(raw):
        out["source"] = "manual"
    lum = raw.get("luminance_range")
    if isinstance(lum, (list, tuple)) and len(lum) == 2:
        try:
            lo = max(0, min(255, int(round(float(lum[0])))))
            hi = max(lo, min(255, int(round(float(lum[1])))))
            out["luminance_range"] = [lo, hi]
        except (TypeError, ValueError, OverflowError):
            pass
    try:
        span = round(float(raw.get("lab_span") or 0.0), 1)
        if span >= 0.0:
            out["lab_span"] = min(200.0, span)
    except (TypeError, ValueError):
        pass
    grad = raw.get("gradient")
    if isinstance(grad, dict) and isinstance(grad.get("stops"), (list, tuple)):
        direction = str(grad.get("direction") or "").strip().lower()
        stops = [str(s or "").strip().lower() for s in (grad.get("stops") or [])]
        if direction in {"vertical", "horizontal"} and 2 <= len(stops) <= 5 and all(_HEX_RE.match(s) for s in stops):
            out["gradient"] = {"direction": direction, "stops": stops}
    stroke = str(raw.get("stroke_color") or "").strip().lower()
    if _HEX_RE.match(stroke):
        out["stroke_color"] = stroke
    glow = str(raw.get("glow_color") or "").strip().lower()
    if _HEX_RE.match(glow):
        out["glow_color"] = glow
        try:
            radius = max(2, min(12, int(round(float(raw.get("glow_radius") or 4)))))
        except (TypeError, ValueError, OverflowError):
            radius = 4
        out["glow_radius"] = radius
    return out


def set_source_color(target: dict, profile: dict) -> bool:
    if target.get("ocr_color_profile") == profile and target.get("ocr_text_color") == profile["fill"]:
        return False
    target["ocr_color_profile"] = copy.deepcopy(profile)
    target["ocr_text_color"] = profile["fill"]
    return True
