"""Font shape extraction, style profiling, and fallback ranking."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.render.font_catalog import font_file_revision


def ink_profile(ink):
    if ink is None or ink.ndim != 2:
        return None
    mask = (ink > 0).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    pieces = [s for s in stats[1:] if s[4] >= 8 and s[3] >= 5 and s[2] <= 2 * s[3]]
    if len(pieces) < 5:
        return None
    heights = np.array([s[3] for s in pieces], dtype=float)
    cap = float(np.median(heights))
    if cap < 7:
        return None
    widths = np.array([s[2] / s[3] for s in pieces], dtype=float)
    density = np.array([s[4] / (s[2] * s[3]) for s in pieces], dtype=float)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    values = distance[mask != 0]
    q25, q75, q90 = np.percentile(values, (25, 75, 90))
    thickness = float(q75) / cap
    variation = float(q90 / max(1.0, q25))
    gx = cv2.Sobel(mask.astype(np.float32), cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(mask.astype(np.float32), cv2.CV_32F, 0, 1)
    weight = np.hypot(gx, gy)
    total = float(weight.sum())
    diagonal = float((2 * gx * gy / np.maximum(weight * weight, 1e-6) * weight).sum() / max(1.0, total))
    return (float(np.median(widths)), float(np.median(density)), thickness, variation, diagonal)


def similar_profiles(a, b):
    return bool(
        a is not None and b is not None
        and abs(a[0] - b[0]) < 0.12
        and abs(a[1] - b[1]) < 0.10
        and abs(a[2] - b[2]) < 0.025
    )


def _tight(mask):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)


@lru_cache(maxsize=1024)
def _cached_font_shape(path, text, revision):
    try:
        font = ImageFont.truetype(path, 64)
        bbox = font.getbbox(text)
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1] or bbox[2] - bbox[0] > 4000:
            return None
        canvas = Image.new("L", (bbox[2] - bbox[0] + 8, bbox[3] - bbox[1] + 8))
        ImageDraw.Draw(canvas).text((4 - bbox[0], 4 - bbox[1]), text, font=font, fill=255)
        return _tight(np.asarray(canvas) >= 128)
    except (OSError, ValueError):
        return None


def font_profile(path):
    return _cached_font_profile(str(path), font_file_revision(path))


@lru_cache(maxsize=256)
def _cached_font_profile(path, revision):
    shape = _cached_font_shape(path, "H A M B U R G E F O N S", revision)
    return ink_profile(shape)


def style_distance(a, b):
    if a is None or b is None:
        return float("inf")
    base = abs(a[0] - b[0]) + abs(a[1] - b[1]) + 2 * abs(a[2] - b[2])
    if len(a) >= 5 and len(b) >= 5:
        base += 0.06 * abs(a[3] - b[3]) + 0.25 * abs(a[4] - b[4])
    return base


def rank_fallbacks(primary, candidates, profile_fn=font_profile):
    reference = profile_fn(str(primary))
    if reference is None:
        return list(candidates)
    return sorted(candidates, key=lambda path: style_distance(reference, profile_fn(str(path))))
