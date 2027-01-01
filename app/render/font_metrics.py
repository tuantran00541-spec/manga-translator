from __future__ import annotations

from functools import lru_cache
import io
import json
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont

from app.config import DEFAULT_FONT
from app.parameters import (
    FONT_CACHE_SIZE,
    RENDER_AUTO_TEXT_DARK_BG_THRESHOLD,
    RENDER_LINE_HEIGHT_FACTOR,
)
from app.render.font_catalog import (
    ZERO_FONT_SPEC,
    font_file_revision,
    is_zero_font_spec,
    list_font_records,
    load_font_catalog,
    resolve_font_id,
)
from app.render.font_cascade import CascadeFont, MinimumReadableLayoutError, choose_faces, graphemes


MAX_RASTER_FONT_PX = 2048
_CASCADE_PREFIX = "@font-cascade:"


def _font_revision(spec: str) -> tuple:
    if spec == str(DEFAULT_FONT) and not DEFAULT_FONT.is_file():
        spec = ZERO_FONT_SPEC
    if is_zero_font_spec(spec):
        return (str(spec),)
    if spec.startswith(_CASCADE_PREFIX):
        return tuple(font_file_revision(path) for path in json.loads(spec[len(_CASCADE_PREFIX):]))
    return font_file_revision(spec)


def get_font_object(font_path_str: str, size: int) -> ImageFont.FreeTypeFont:
    spec = str(font_path_str)
    if spec == str(DEFAULT_FONT) and not DEFAULT_FONT.is_file():
        spec = ZERO_FONT_SPEC
    if is_zero_font_spec(spec):
        from app.render.zero_font import get_active_zero_font_dna, get_zero_font_face_for_context

        if get_active_zero_font_dna() is not None:
            size_i = max(1, int(size))
            if size_i > MAX_RASTER_FONT_PX:
                raise MinimumReadableLayoutError("minimum readable layout: font allocation exceeds safe raster limit")
            return get_zero_font_face_for_context(size_i)
    return _cached_font_object(spec, max(1, int(size)), _font_revision(spec))


@lru_cache(maxsize=FONT_CACHE_SIZE)
def _cached_font_object(font_path_str: str, size: int, revision: tuple) -> ImageFont.FreeTypeFont:
    size = max(1, int(size))
    if size > MAX_RASTER_FONT_PX:
        raise MinimumReadableLayoutError("minimum readable layout: font allocation exceeds safe raster limit")
    font_path_str = str(font_path_str)
    if font_path_str.startswith(_CASCADE_PREFIX):
        paths = tuple(json.loads(font_path_str[len(_CASCADE_PREFIX):]))
        return CascadeFont(paths, size, get_font_object, _covers_grapheme)
    if is_zero_font_spec(font_path_str):
        from app.render.zero_font import ZeroFontFace

        return ZeroFontFace(size)
    font_path = Path(font_path_str)
    if not font_path.is_file():
        raise FileNotFoundError(f"Font file not found: '{font_path_str}'")
    try:
        data = font_path.read_bytes()
        return ImageFont.truetype(io.BytesIO(data), size)
    except OSError as e:
        raise OSError(f"Cannot load font '{font_path_str}' size={size}: {e}") from e


def _clear_font_caches() -> None:
    _cached_font_object.cache_clear()
    _resolved_font_face_ids.cache_clear()
    from app.render.zero_font import clear_zero_font_face_cache

    clear_zero_font_face_cache()


get_font_object.cache_clear = _clear_font_caches

_PROBE_SIZE = 32
_UNASSIGNED = "\U0010FFFD"


def _missing_glyph_mask(font_path_str: str) -> tuple:
    return _cached_missing_glyph_mask(font_path_str, _font_revision(font_path_str))


@lru_cache(maxsize=FONT_CACHE_SIZE)
def _cached_missing_glyph_mask(font_path_str: str, revision: tuple) -> tuple:
    mask = get_font_object(font_path_str, _PROBE_SIZE).getmask(_UNASSIGNED)
    return mask.size, bytes(mask)


def _draws_char(font_path_str: str, char: str) -> bool:
    return _cached_draws_char(font_path_str, char, _font_revision(font_path_str))


@lru_cache(maxsize=8192)
def _cached_draws_char(font_path_str: str, char: str, revision: tuple) -> bool:
    if is_zero_font_spec(font_path_str):
        from app.render.zero_font import supports_zero_font_text

        return supports_zero_font_text(char)
    mask = get_font_object(font_path_str, _PROBE_SIZE).getmask(char)
    return (mask.size, bytes(mask)) != _missing_glyph_mask(font_path_str)


_PUNCTUATION_FALLBACKS = {
    "\u2014": "-", "\u2013": "-", "\u2026": "...", "\u2022": "·", "\u00ab": '"', "\u00bb": '"',
    "\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'",
    "\u27e8": "<", "\u27e9": ">", "\u3008": "<", "\u3009": ">", "\u300a": "<", "\u300b": ">",
    "\u300c": '"', "\u300d": '"', "\u300e": '"', "\u300f": '"',
}


def _plain_punctuation(font_path, text: str) -> str:
    font_path_str = str(font_path)
    return "".join(
        _PUNCTUATION_FALLBACKS[char] if char in _PUNCTUATION_FALLBACKS and not _draws_char(font_path_str, char) else char
        for char in text
    )


def _covers_grapheme(font_path_str: str, cluster: str) -> bool:
    return _cached_covers_grapheme(font_path_str, cluster, _font_revision(font_path_str))


@lru_cache(maxsize=8192)
def _cached_covers_grapheme(font_path_str: str, cluster: str, revision: tuple) -> bool:
    # Joiners and variation selectors are shaping controls, not standalone glyphs.
    chars = [ch for ch in cluster if not ch.isspace() and ch not in ("\u200c","\u200d")
             and not (0xfe00 <= ord(ch) <= 0xfe0f or 0xe0100 <= ord(ch) <= 0xe01ef)
             and unicodedata.category(ch) != "Cf"]
    try:
        return all(_draws_char(font_path_str,ch) for ch in chars)
    except OSError:
        return False


def font_draws_text(font_path, text: str) -> bool:
    path = str(font_path)
    if path.startswith(_CASCADE_PREFIX):
        candidates = tuple(json.loads(path[len(_CASCADE_PREFIX):]))
        return choose_faces(str(text or ""), candidates, _covers_grapheme) is not None
    if is_zero_font_spec(path):
        from app.render.zero_font import supports_zero_font_text

        return supports_zero_font_text(str(text or ""))
    revision = _font_revision(path)
    return all(_cached_covers_grapheme(path, cluster, revision)
               for cluster in graphemes(str(text or "")))


@lru_cache(maxsize=256)
def _resolved_font_face_ids(spec: str, default_font_key: str, catalog_key: tuple[tuple[str, str], ...]) -> tuple[str, ...]:
    if is_zero_font_spec(spec):
        return ("default",)
    paths = json.loads(spec[len(_CASCADE_PREFIX):]) if spec.startswith(_CASCADE_PREFIX) else [spec]
    if all(is_zero_font_spec(p) for p in paths):
        return tuple("default" for _ in paths)
    names = dict(catalog_key)
    names[default_font_key] = "default"
    return tuple(
        "default" if is_zero_font_spec(path) else names.get(str(Path(path).resolve()), Path(path).name)
        for path in paths
    )


def font_face_ids(spec: str | Path) -> list[str]:
    spec_str = str(spec)
    if is_zero_font_spec(spec_str):
        return ["default"]
    default_key = str(DEFAULT_FONT.resolve())
    catalog_key = tuple((str(record.path.resolve()), record.id) for record in load_font_catalog().records)
    return list(_resolved_font_face_ids(spec_str, default_key, catalog_key))


def _strip_unsupported_symbols(text: str, check_fn) -> str:
    """Remove emoji / variation selectors / unsupported pictographs so a single
    stray emoji from an LLM translation can never crash page rendering."""
    kept: list[str] = []
    for cluster in graphemes(str(text or "")):
        if cluster.isspace() or check_fn(cluster):
            kept.append(cluster)
            continue
        # Drop variation selectors / ZWJ / emoji / pictographs / unsupported symbols
        cats = {unicodedata.category(ch) for ch in cluster}
        if cats <= {"So", "Cf", "Mn", "Sk", "Cn"} or any(ord(ch) >= 0x1F000 for ch in cluster):
            continue
        # Try stripping combining marks / variation selectors inside the cluster
        stripped = "".join(
            ch for ch in cluster
            if unicodedata.category(ch) not in ("Cf", "So") and ord(ch) < 0x1F000
        )
        if stripped and check_fn(stripped):
            kept.append(stripped)
    out = "".join(kept)
    out = "\n".join(" ".join(line.split()) for line in out.splitlines()).strip()
    return out


def drawable(font_path, text: str) -> tuple[Path | str, str]:
    if is_zero_font_spec(font_path):
        from app.render.zero_font import supports_zero_font_text

        if supports_zero_font_text(text):
            return str(font_path), text
        plain = _plain_punctuation(font_path, text)
        if supports_zero_font_text(plain):
            return str(font_path), plain
        cleaned = _strip_unsupported_symbols(plain, supports_zero_font_text)
        if cleaned and supports_zero_font_text(cleaned):
            return str(font_path), cleaned
        raise MinimumReadableLayoutError(
            "minimum readable layout: Zero-Font does not cover all graphemes in text "
            "(unsupported script or combining mark; no .ttf fallback fonts installed)"
        )
    font_path = Path(font_path)
    if font_draws_text(font_path, text):
        return font_path, text
    from app.render.font_profiles import rank_fallbacks
    bundled = tuple(dict.fromkeys(str(path) for path in
        (DEFAULT_FONT, *(record.path for record in load_font_catalog().records if record.path.is_file()))
        if str(path) != str(font_path)))
    candidates = (str(font_path), *rank_fallbacks(font_path, bundled))
    paths = choose_faces(text,candidates,_covers_grapheme)
    if paths is not None:
        # For a mixed RTL paragraph prefer a face that can shape the whole paragraph.
        if len(paths)>1 and any(unicodedata.bidirectional(ch) in ("R","AL","AN") for ch in text):
            whole = next((path for path in candidates if font_draws_text(path,text)),None)
            if whole is None:
                raise MinimumReadableLayoutError("minimum readable layout: mixed RTL font shaping requires a complete face")
            return Path(whole),text
        return (Path(paths[0]) if len(paths)==1 else _CASCADE_PREFIX+json.dumps(paths)),text
    # Preserve the legacy punctuation normalization only as a last resort.
    plain = _plain_punctuation(font_path,text)
    if font_draws_text(font_path,plain):
        return font_path,plain
    cleaned = _strip_unsupported_symbols(plain, lambda g: font_draws_text(font_path, g))
    if cleaned and font_draws_text(font_path, cleaned):
        return font_path, cleaned
    if cleaned:
        paths2 = choose_faces(cleaned, candidates, _covers_grapheme)
        if paths2 is not None:
            return (Path(paths2[0]) if len(paths2) == 1 else _CASCADE_PREFIX + json.dumps(paths2)), cleaned
    raise MinimumReadableLayoutError("minimum readable layout: no installed font covers all graphemes")


def parse_color(color_input, default=(0, 0, 0)) -> tuple[int, int, int]:
    if not color_input:
        return default
    if isinstance(color_input, (tuple, list)) and len(color_input) >= 3:
        try:
            return (int(color_input[0]), int(color_input[1]), int(color_input[2]))
        except (ValueError, TypeError):
            return default
    if isinstance(color_input, str):
        color_str = color_input.strip().lstrip("#")
        if color_str == "auto":
            return default
        if len(color_str) == 3:
            color_str = "".join([c * 2 for c in color_str])
        if len(color_str) == 6:
            try:
                return (
                    int(color_str[0:2], 16),
                    int(color_str[2:4], 16),
                    int(color_str[4:6], 16),
                )
            except ValueError:
                return default
    return default


def auto_detect_text_color(image: Image.Image, box: tuple[int, int, int, int]) -> tuple[int, int, int]:
    x1, y1, x2, y2 = box
    crop = image.crop((x1, y1, x2, y2)).convert("L")
    arr = np.array(crop)
    if arr.size == 0:
        return (0, 0, 0)
    mean_bg = float(arr.mean())
    if mean_bg < RENDER_AUTO_TEXT_DARK_BG_THRESHOLD:
        return (255, 255, 255)
    return (0, 0, 0)


LOW_CONTRAST_RATIO = 3.0
LOW_CONTRAST_STROKE_WIDTH = 3


def _luminance(rgb) -> float:
    def channel(value: float) -> float:
        value /= 255
        return value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(float(v)) for v in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(a, b) -> float:
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _light_background_grey(image: Image.Image, box) -> float:
    grey = np.asarray(image.crop(tuple(int(v) for v in box)).convert("L"))
    if grey.size == 0:
        return 255.0
    return float(np.percentile(grey, 75))


def get_font_path(font_name: str = "default") -> Path | str:
    try:
        return resolve_font_id(font_name)
    except (OSError, ValueError):
        return ZERO_FONT_SPEC


def list_available_fonts() -> list[dict[str, str]]:
    from app.render.zero_font import ZERO_FONT_ID, ZERO_FONT_SFX_ID

    default_label = "Mặc định (Comic)" if DEFAULT_FONT.is_file() else "Zero-Font (Mặc định — Thuần code)"
    fonts = [
        {"id": "default", "name": default_label, "category": "default", "tags": ["zero-font"]},
        {
            "id": ZERO_FONT_ID,
            "name": "Zero-Font (Thuần code — Tự khớp nét gốc)",
            "category": "special",
            "tags": ["zero-font", "procedural", "auto-style"],
            "vietnamese": True,
            "license": "Built-in",
            "source_url": "",
        },
        {
            "id": ZERO_FONT_SFX_ID,
            "name": "Zero-Font SFX (Hiệu ứng — Nét dày)",
            "category": "sfx",
            "tags": ["zero-font", "sfx", "procedural"],
            "vietnamese": True,
            "license": "Built-in",
            "source_url": "",
        },
    ]
    seen = {"default", ZERO_FONT_ID, ZERO_FONT_SFX_ID}
    for item in list_font_records():
        if item["id"] in seen:
            continue
        fonts.append(
            {
                "id": item["id"],
                "name": item["name"],
                "category": item["category"],
                "tags": item["tags"],
                "vietnamese": item["vietnamese"],
                "license": item["license"],
                "source_url": item["source_url"],
            }
        )
        seen.add(item["id"])

    return fonts


def measure_line_ink(draw, line: str, font, *, stroke_w: int = 0, bold: bool = False) -> tuple[int, int, int, int, int, int]:
    """Return exact raster ink bounds (gx0, gy0, gx1, gy1, ink_w, ink_h) including stroke and bold."""
    gx0, gy0, gx1, gy1 = draw.textbbox((0, 0), line, font=font, stroke_width=stroke_w)
    b = 1 if bold else 0
    gx1 += b
    gy1 += b
    return int(gx0), int(gy0), int(gx1), int(gy1), max(0, int(gx1 - gx0)), max(0, int(gy1 - gy0))


def _calc_line_height(draw, font, stroke_w: int = 0) -> int:
    try:
        ascent, descent = font.getmetrics()
        base_h = ascent + descent
    except Exception:
        bbox = draw.textbbox((0, 0), "ÅgỶệJqỹ", font=font)
        base_h = bbox[3] - bbox[1]
    return int(max(base_h, 8) * RENDER_LINE_HEIGHT_FACTOR) + stroke_w * 2


def _line_start_x(
    draw, line, font, *, x1, pad, box_w, h_align, centred, curved,
    line_centres, draw_spans, i, line_count, stroke_w=0, bold_extra=0,
):
    gx0, _, gx1, _, ink_w, _ = measure_line_ink(draw, line, font, stroke_w=stroke_w, bold=bool(bold_extra))
    if h_align == "left":
        return x1 + pad - gx0, ink_w
    if h_align == "right":
        return (x1 + pad + box_w) - gx1, ink_w
    if centred and curved and line_centres and len(line_centres) == line_count:
        start_x = x1 + pad + round(line_centres[i] - (gx0 + gx1) / 2.0)
        if draw_spans is not None and i < len(draw_spans):
            lo, hi = draw_spans[i]
            if ink_w <= (hi - lo):
                return max(x1 + pad + lo - gx0, min(start_x, x1 + pad + hi - gx1)), ink_w
            return round(x1 + pad + (lo + hi - ink_w) / 2.0 - gx0), ink_w
        if ink_w <= box_w:
            return max(x1 + pad - gx0, min(start_x, x1 + pad + box_w - gx1)), ink_w
        return round(x1 + pad + (box_w - ink_w) / 2.0 - gx0), ink_w
    return round(x1 + pad + (box_w - ink_w) / 2.0 - gx0), ink_w
