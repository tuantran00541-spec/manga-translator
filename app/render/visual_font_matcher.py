from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.detector.ink_mask import flat_background_ink
from app.render.font_catalog import load_font_catalog, font_file_revision
from app.render.font_metrics import font_draws_text
from app.render.font_guide import font_for
from app.mask_store import decode_mask_value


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
    ink = flat_background_ink(crop)
    if ink is not None and ink.any():
        return ink
    # Complex free lettering may not have a flat background. Only use a mask
    # whose dimensions agree with the source object's actual raw region.
    region = obj["region"]
    try:
        mask = decode_mask_value(obj.get("letters_mask"))
        shape = (int(region["y2"]) - int(region["y1"]), int(region["x2"]) - int(region["x1"]))
        if mask is not None and mask.ndim == 2 and mask.shape == shape and mask.any():
            return mask
    except (TypeError, ValueError, KeyError, OSError):
        pass
    return None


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
    values = distance[mask != 0]
    q25, q75, q90 = np.percentile(values, (25, 75, 90))
    thickness = float(q75) / cap
    variation = float(q90 / max(1.0, q25))
    # Edge direction balance is a script-independent style cue, not a claim
    # that Hangul radicals have the same width or density as Latin glyphs.
    gx = cv2.Sobel(mask.astype(np.float32), cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(mask.astype(np.float32), cv2.CV_32F, 0, 1)
    weight = np.hypot(gx, gy)
    total = float(weight.sum())
    diagonal = float((2 * gx * gy / np.maximum(weight * weight, 1e-6) * weight).sum() / max(1., total))
    return (float(np.median(widths)), float(np.median(density)), thickness, variation, diagonal)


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


def _style_match(profile, obj, target):
    # Match broad visual style when a target font cannot draw the original
    # script or the original text spans multiple lines. Do not compare raw
    # radical width/density with Latin glyph width/density across scripts.
    guided = font_for(obj.get("typography_role"), obj.get("container"),
                      obj.get("translation_target_lang") or "vi")
    records = load_font_catalog().records
    preferred = next((record.category for record in records if record.id == guided), None)
    scored = []
    for record in records:
        if not record.path.is_file() or not font_draws_text(record.path, target):
            continue
        candidate = font_profile(str(record.path))
        if candidate is None:
            continue
        distance = 4 * abs(profile[2] - candidate[2])
        if len(profile) >= 5 and len(candidate) >= 5:
            distance += .06 * abs(profile[3] - candidate[3]) + .25 * abs(profile[4] - candidate[4])
        # A semantic prior is a weak tie-breaker, not the primary selector.
        distance += .035 if preferred is not None and record.category != preferred else 0.
        distance += .012 if record.id != guided else 0.
        scored.append((distance, record.default_rank, record.id))
    scored.sort()
    if not scored or scored[0][0] > .24:
        return None
    gap = scored[1][0] - scored[0][0] if len(scored) > 1 else 1.
    if gap < .018 and scored[0][2] != guided:
        return None
    # On ordinary speech bubbles, weak pixel-thickness jitter must not flip
    # a comic lettering bubble into a mismatched sans-serif face.
    role = str(obj.get("typography_role") or "").strip().lower()
    container = str(obj.get("container") or "").strip().lower()
    if scored[0][2] != guided and container in ("bubble", "") and role in ("", "dialogue", "thought", "whisper"):
        guided_dist = next((dist for dist, _rank, fid in scored if fid == guided), None)
        if gap < .045 or (guided_dist is not None and (guided_dist - scored[0][0]) < .055):
            return None
    return scored[0][2], {"reason": "source_style_match", "distance": round(scored[0][0], 4),
                           "margin": round(gap, 4), "source_profile": list(profile)}


def match_font(raw, obj, target):
    text = str(obj.get('source_read') or obj.get('ocr_text') or '').strip()
    if sum(c.isalpha() for c in text) < 4:
        return None
    ink = source_ink(raw, obj)
    tight = _tight(ink) if ink is not None else None
    profile = ink_profile(ink)
    if tight is None or min(tight.shape) < 8 or profile is None:
        return None
    if len(text) > 60 or '\n' in text:
        return _style_match(profile, obj, target)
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
        return _style_match(profile, obj, target)
    return scored[0][1], {'reason': 'source_glyph_match', 'score': round(scored[0][0], 3),
                          'runner_up': round(scored[1][0], 3) if len(scored) > 1 else None,
                          'source_profile': list(profile)}


def font_profile(path):
    return _cached_font_profile(str(path), font_file_revision(path))


@lru_cache(maxsize=256)
def _cached_font_profile(path, revision):
    shape = _cached_font_shape(path, 'H A M B U R G E F O N S', revision)
    return ink_profile(shape)


def style_distance(a, b):
    if a is None or b is None:
        return float('inf')
    base = abs(a[0]-b[0]) + abs(a[1]-b[1]) + 2*abs(a[2]-b[2])
    if len(a) >= 5 and len(b) >= 5:
        base += .06 * abs(a[3]-b[3]) + .25 * abs(a[4]-b[4])
    return base


def rank_fallbacks(primary, candidates):
    reference = font_profile(str(primary))
    if reference is None:
        return list(candidates)
    return sorted(candidates, key=lambda path: style_distance(reference, font_profile(str(path))))


def match_series_prior(raw, obj, target, prior):
    """Reuse a series style only when independent local evidence agrees."""
    from app.series_memory import clean_typography, typography_key
    from app.render.font_catalog import resolve_font_id
    item = clean_typography(prior).get(typography_key(obj))
    if not item or not target:
        return None
    profile = ink_profile(source_ink(raw, obj))
    if not similar_profiles(profile, item["profile"]):
        return None
    try:
        path = resolve_font_id(item["font"])
        if not font_draws_text(path, target):
            return None
    except (OSError, ValueError):
        return None
    return item["font"], {"reason": "series_typography_prior", "samples": item["samples"],
                          "source_profile": list(profile)}
