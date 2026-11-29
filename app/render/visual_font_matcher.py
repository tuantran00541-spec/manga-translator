from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.detector.ink_mask import flat_background_ink
from app.render.font_catalog import load_font_catalog, font_file_revision
from app.render.font_metrics import font_draws_text


def source_ink(raw, obj):
    if raw is None or not isinstance(obj.get('region'), dict):
        return None
    try:
        r = obj.get('ocr_text_region') or obj['region']
        x1, y1, x2, y2 = (int(r[k]) for k in ('x1', 'y1', 'x2', 'y2'))
    except (KeyError, TypeError, ValueError):
        return None
    h, w = raw.shape[:2]
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        return None
    pad = max(4, min(12, (y2 - y1) // 5))
    crop = raw[max(0, y1-pad):min(h, y2+pad), max(0, x1-pad):min(w, x2+pad)]
    if crop.size > 3_000_000:
        return None
    return flat_background_ink(crop)


def ink_profile(ink):
    if ink is None or ink.ndim != 2:
        return None
    mask = (ink > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    pieces = [s for s in stats[1:] if s[4] >= 8 and s[3] >= 5 and s[2] <= 2*s[3]]
    if len(pieces) < 5:
        return None
    heights = np.array([s[3] for s in pieces], dtype=float)
    cap = float(np.median(heights))
    if cap < 7:
        return None
    widths = np.array([s[2]/s[3] for s in pieces], dtype=float)
    density = np.array([s[4]/(s[2]*s[3]) for s in pieces], dtype=float)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    thickness = float(np.percentile(distance[mask != 0], 75)) / cap
    return (float(np.median(widths)), float(np.median(density)), thickness)


def similar_profiles(a, b):
    return bool(a is not None and b is not None and abs(a[0]-b[0]) < .12
                and abs(a[1]-b[1]) < .10 and abs(a[2]-b[2]) < .025)


def _tight(mask):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return mask[ys.min():ys.max()+1, xs.min():xs.max()+1].astype(np.uint8)


def _font_shape(path, text):
    return _cached_font_shape(path, text, font_file_revision(path))


@lru_cache(maxsize=1024)
def _cached_font_shape(path, text, revision):
    try:
        font = ImageFont.truetype(path, 64)
        bbox = font.getbbox(text)
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1] or bbox[2] - bbox[0] > 4000:
            return None
        canvas = Image.new('L', (bbox[2]-bbox[0]+8, bbox[3]-bbox[1]+8))
        ImageDraw.Draw(canvas).text((4-bbox[0], 4-bbox[1]), text, font=font, fill=255)
        return _tight(np.asarray(canvas) >= 128)
    except (OSError, ValueError):
        return None


def match_font(raw, obj, target):
    text = str(obj.get('ocr_text') or '').strip()
    if not (4 <= len(text) <= 60 and '\n' not in text and text.isascii()
            and sum(c.isalpha() for c in text) >= 4):
        return None
    ink = source_ink(raw, obj)
    tight = _tight(ink) if ink is not None else None
    if tight is None or min(tight.shape) < 8 or ink_profile(ink) is None:
        return None
    aspect = tight.shape[1] / tight.shape[0]
    sample = cv2.resize(tight, (256, 64), interpolation=cv2.INTER_NEAREST) > 0
    scored = []
    for record in load_font_catalog().records:
        if not record.path.is_file() or not font_draws_text(record.path, text) or not font_draws_text(record.path, target):
            continue
        probe = _font_shape(str(record.path), text)
        if probe is None or abs(np.log(max(.01, (probe.shape[1]/probe.shape[0])/aspect))) > .25:
            continue
        trial = cv2.resize(probe, (256, 64), interpolation=cv2.INTER_NEAREST) > 0
        union = np.count_nonzero(sample | trial)
        score = np.count_nonzero(sample & trial) / max(1, union)
        scored.append((score, record.id))
    scored.sort(reverse=True)
    if not scored or scored[0][0] < .72 or (len(scored) > 1 and scored[0][0]-scored[1][0] < .04):
        return None
    return scored[0][1], {'reason': 'source_glyph_match', 'score': round(scored[0][0], 3),
                          'runner_up': round(scored[1][0], 3) if len(scored) > 1 else None}


def font_profile(path):
    return _cached_font_profile(str(path), font_file_revision(path))


@lru_cache(maxsize=256)
def _cached_font_profile(path, revision):
    shape = _cached_font_shape(path, 'H A M B U R G E F O N S', revision)
    return ink_profile(shape)


def style_distance(a, b):
    if a is None or b is None:
        return float('inf')
    return abs(a[0]-b[0]) + abs(a[1]-b[1]) + 2*abs(a[2]-b[2])


def rank_fallbacks(primary, candidates):
    reference = font_profile(str(primary))
    if reference is None:
        return list(candidates)
    return sorted(candidates, key=lambda path: style_distance(reference, font_profile(str(path))))
