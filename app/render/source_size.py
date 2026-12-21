from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.parameters import RENDER_AUTO_STROKE_WIDTH

SIZE_SLACK = 1.15
_SAMPLE = "Nhưng tôi không thể bỏ cuộc dễ dàng như vậy"


def _letter_pieces(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    height, width = ink.shape[:2]
    x, y, w, h, area = (stats[:, i] for i in range(5))
    bbox_area = np.maximum(1, w * h)
    fill_ratio = area / bbox_area
    borders_touched = (
        (x == 0).astype(np.int32)
        + (y == 0).astype(np.int32)
        + ((x + w) >= width).astype(np.int32)
        + ((y + h) >= height).astype(np.int32)
    )
    # Reject border/frame outlines and monolithic full-crop merged blobs,
    # while preserving legitimate giant display glyphs hugging tight letter_bounds.
    is_frame_outline = (w >= 0.92 * width) & (h >= 0.92 * height) & (fill_ratio < 0.35)
    is_wrapping_border = (borders_touched >= 3) & (area > 0.30 * ink.size)
    is_monolithic_blob = (
        (w > 0.75 * width)
        & (h > 0.80 * height)
        & ((fill_ratio >= 0.85) | (area > 0.45 * ink.size))
    )
    keep = (
        (area >= 12)
        & (h >= 5)
        & (h <= 0.97 * height)
        & (w <= 3 * h)
        & ~is_frame_outline
        & ~is_wrapping_border
        & ~is_monolithic_blob
    )
    keep[0] = False
    return labels, np.where(keep[:, None], stats, -1)


def _fg_score(candidate: np.ndarray) -> tuple[int, int]:
    labels, stats = _letter_pieces(candidate)
    areas = stats[:, 4]
    valid = (areas > 0) & (areas <= 0.25 * candidate.size)
    valid[0] = False
    kept_mask = valid[labels].astype(np.uint8)
    eroded = cv2.erode(kept_mask, np.ones((3, 3), np.uint8)) > 0
    surviving = np.unique(labels[eroded])
    return (int(np.count_nonzero(eroded)), int(np.count_nonzero(surviving > 0)))


def _foreground_ink(gray: np.ndarray) -> np.ndarray:
    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = 255 - bright
    border = np.concatenate([bright[0, :], bright[-1, :], bright[:, 0], bright[:, -1]])
    bright_share = float(np.count_nonzero(border)) / max(1, border.size)
    if bright_share >= 0.60:
        return dark
    if bright_share <= 0.40:
        return bright
    return bright if _fg_score(bright) > _fg_score(dark) else dark


def _clamped_crop(raw: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray | None:
    if raw is None or raw.ndim < 2:
        return None
    height, width = raw.shape[:2]
    cx1 = max(0, min(width, x1))
    cy1 = max(0, min(height, y1))
    cx2 = max(0, min(width, x2))
    cy2 = max(0, min(height, y2))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return raw[cy1:cy2, cx1:cx2]


def source_cap_px(raw: np.ndarray, rect, min_pieces: int = 3, bounds=None) -> int | None:
    x1, y1, x2, y2 = (int(v) for v in rect)
    if bounds is not None:
        bx1, by1, bx2, by2 = (int(v) for v in bounds)
        x1, y1 = max(x1, bx1), max(y1, by1)
        x2, y2 = min(x2, bx2), min(y2, by2)
    crop = _clamped_crop(raw, x1, y1, x2, y2)
    if crop is None or crop.size == 0 or min(crop.shape[:2]) < 8:
        return None
    if crop.ndim == 3 and crop.shape[2] >= 3:
        gray = cv2.cvtColor(crop[..., :3], cv2.COLOR_BGR2GRAY)
    elif crop.ndim == 3 and crop.shape[2] == 1:
        gray = crop[..., 0]
    else:
        gray = crop
    ink = _foreground_ink(gray)
    return source_cap_from_mask(ink, min_pieces=min_pieces)


def source_cap_from_mask(ink: np.ndarray, min_pieces: int = 3) -> int | None:
    if ink.ndim != 2 or min(ink.shape) < 8:
        return None
    _labels, stats = _letter_pieces((ink != 0).astype(np.uint8))
    pieces = sorted((int(h), int(area)) for _x, _y, _w, h, area in stats if area > 0)
    if len(pieces) < max(1, min_pieces):
        return None
    while len(pieces) > max(3, min_pieces):
        rest = pieces[:-1]
        rest_ink = np.cumsum([area for _h, area in rest])
        rest_med = rest[int(np.searchsorted(rest_ink, rest_ink[-1] / 2))][0]
        if pieces[-1][0] <= 3 * max(1, rest_med):
            break
        # Never strip genuine large lettering if the remainder collapses to tiny dots/specks (<16px).
        if pieces[-1][0] >= 20 and rest_med < 16 and sum(1 for h_val, _a in rest if h_val >= 16) < 3:
            break
        pieces = rest
    if len(pieces) > 1:
        groups: list[list[tuple[int, int]]] = [[pieces[0]]]
        for piece in pieces[1:]:
            if piece[0] > 1.5 * max(1, groups[-1][-1][0]):
                groups.append([piece])
            else:
                groups[-1].append(piece)

        def _median_height(group: list[tuple[int, int]]) -> int:
            heights = sorted(h for h, _a in group)
            return heights[len(heights) // 2]

        tallest = max(_median_height(group) for group in groups)
        groups = [group for group in groups if _median_height(group) * 8 >= tallest]
        if groups:
            # Prefer larger ink-area groups when a giant glyph clearly outweighs stray specks,
            # while still letting cohesive multi-letter dialogue groups beat tiny outliers.
            best_area_group = max(groups, key=lambda g: sum(a for _h, a in g))
            best_len_group = max(groups, key=lambda g: (len(g), sum(a for _h, a in g)))
            area_best = sum(a for _h, a in best_area_group)
            area_len = sum(a for _h, a in best_len_group)
            if (
                best_area_group is not best_len_group
                and (len(best_len_group) <= 2 or _median_height(best_len_group) < 16)
                and _median_height(best_area_group) >= 2.0 * max(1, _median_height(best_len_group))
                and area_best >= 2.5 * max(1, area_len)
            ):
                pieces = best_area_group
            else:
                pieces = best_len_group
    ink = np.cumsum([area for _h, area in pieces])
    return pieces[int(np.searchsorted(ink, ink[-1] / 2))][0]


def source_ink_hex(raw: np.ndarray, rect) -> str | None:
    x1, y1, x2, y2 = (int(v) for v in rect)
    crop = _clamped_crop(raw, x1, y1, x2, y2)
    if crop is None or crop.ndim != 3 or crop.shape[2] < 3 or crop.size == 0 or min(crop.shape[:2]) < 8:
        return None
    gray = cv2.cvtColor(crop[..., :3], cv2.COLOR_BGR2GRAY)
    ink = _foreground_ink(gray)
    labels, stats = _letter_pieces(ink)
    letters = (stats[:, 4] > 0)[labels].astype(np.uint8)
    body = cv2.erode(letters, np.ones((3, 3), np.uint8)) > 0
    if np.count_nonzero(body) < 20:
        return None
    b, g, r = (int(np.median(crop[..., channel][body])) for channel in range(3))
    return f"#{r:02x}{g:02x}{b:02x}"


@lru_cache(maxsize=64)
def _metrics_keyed(path_str: str, dna_key: tuple | None) -> tuple[float, float, float]:
    from app.config import DEFAULT_FONT
    from app.render.font_metrics import _calc_line_height, get_font_object

    font = get_font_object(path_str, 100)
    draw = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    try:
        top, bottom = draw.textbbox((0, 0), "H", font=font)[1::2]
        width = draw.textbbox((0, 0), _SAMPLE, font=font)[2] / len(_SAMPLE)
    except ValueError:
        font = get_font_object(str(DEFAULT_FONT), 100)
        top, bottom = draw.textbbox((0, 0), "H", font=font)[1::2]
        width = draw.textbbox((0, 0), _SAMPLE, font=font)[2] / len(_SAMPLE)
    return (bottom - top) / 100, width / 100, _calc_line_height(draw, font, stroke_w=RENDER_AUTO_STROKE_WIDTH) / 100


def _metrics(font_path: str) -> tuple[float, float, float]:
    import json
    from app.config import DEFAULT_FONT
    from app.render.font_catalog import is_zero_font_spec
    from app.render.font_metrics import _CASCADE_PREFIX
    from app.render.zero_font import get_active_zero_font_dna

    path_str = str(font_path)
    if path_str.startswith(_CASCADE_PREFIX):
        try:
            paths = json.loads(path_str[len(_CASCADE_PREFIX):])
            if isinstance(paths, list) and paths:
                path_str = str(paths[0])
        except (ValueError, TypeError):
            path_str = str(DEFAULT_FONT)
    dna_key = None
    if is_zero_font_spec(path_str):
        dna = get_active_zero_font_dna()
        if dna is not None:
            dna_key = (
                round(float(dna.get("thickness", 0.068)), 3),
                round(float(dna.get("aspect", 0.66)), 3),
                round(float(dna.get("slant", 0.0)), 2),
                round(float(dna.get("nib_contrast", 1.0)), 2),
                str(dna.get("terminal", "round")),
            )
        try:
            from app.render.harvest_font import get_active_harvest

            harvest_ctx = get_active_harvest()
            if harvest_ctx is not None:
                dna_key = (dna_key, "harvest", getattr(harvest_ctx.bank, "uid", id(harvest_ctx.bank)), bool(harvest_ctx.fidelity))
        except Exception:
            pass
    return _metrics_keyed(path_str, dna_key)


def matching_font_px(font_path, cap_px: int) -> int:
    return max(1, round(cap_px / max(0.3, _metrics(str(font_path))[0])))


def punct_glyph_ratio(font_path, text: str) -> float:
    """Rendered glyph height / font px for a punctuation-only string.

    Dots sit at ~0.2-0.3 of the capital-H height matching_font_px assumes,
    so sizing "..." by H-cap collapses the dots. Measure the actual string.
    """
    from app.render.font_metrics import get_font_object

    sample = str(text or "").strip() or "."
    font = get_font_object(str(font_path), 100)
    draw = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    _, top, _, bottom = draw.textbbox((0, 0), sample, font=font)
    return max(0.05, (bottom - top) / 100)


def punct_font_px(font_path, dot_px: int, text: str) -> int:
    """Font px whose punctuation glyphs render dot_px tall."""
    return max(1, round(dot_px / punct_glyph_ratio(font_path, text)))
