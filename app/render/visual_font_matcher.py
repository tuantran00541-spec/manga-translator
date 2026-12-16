from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.detector.ink_mask import flat_background_ink
from app.mask_store import decode_mask_value
from app.render.font_catalog import font_file_revision, load_font_catalog
from app.render.font_metrics import font_draws_text
from app.render.glyph_crawler import crawl_match_font

# Orthogonal, visually stable Vietnamese-capable core pool for auto-matching.
# Prunes skinny/thin faces, noisy decorative/script traps, and redundant sans clones
# while keeping the full 43-font catalog intact for manual editor selection.
CORE_AUTO_MATCH_FONTS: tuple[str, ...] = (
    "dialogue.mac-dinh-3",        # Primary comic hand-lettered (aligned with DEFAULT_LETTERING_FONT)
    "dialogue.be-vietnam-pro",    # Clean upright geometric sans
    "emphasis.anton",             # Bold condensed upright (UI boxes, impact titles)
    "emphasis.bangers",           # Bold slanted comic shout (inherently italic)
    "sfx.baloo-2",                # Heavy wide rounded display (wide UI/SFX/titles)
    "skill.playfair-display-sc",  # Bold serif display (credits, formal/murim titles)
    "narration.lora",             # Regular serif (literary narration / historical)
)

# Plain narration / caption boxes should not auto-match comic shout/SFX display faces.
PLAIN_NARRATION_EXCLUDED_FONTS: frozenset[str] = frozenset({
    "emphasis.bangers",
    "sfx.baloo-2",
})


def _excluded_fonts_for_object(obj: dict | None) -> frozenset[str]:
    if not isinstance(obj, dict):
        return frozenset()
    role = str(obj.get("typography_role") or "").strip().lower()
    container = str(obj.get("container") or "").strip().lower()
    if role in ("narration", "caption") and container in ("", "box", "free"):
        return PLAIN_NARRATION_EXCLUDED_FONTS
    if container == "box" and role == "":
        return PLAIN_NARRATION_EXCLUDED_FONTS
    return frozenset()


def source_ink(raw, obj):
    """Extract binary ink mask for a text object from raw BGR image or letters_mask."""
    if raw is None or not isinstance(obj.get("region"), dict):
        return None
    try:
        r = obj.get("ocr_text_region") or obj["region"]
        x1, y1, x2, y2 = (int(r[k]) for k in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError):
        return None
    h, w = raw.shape[:2]
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        return None
    pad = max(3, min(10, (y2 - y1) // 6))
    crop = raw[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
    if crop.size == 0 or crop.size > 3_000_000 or min(crop.shape[:2]) < 4:
        return None

    # Pass 1: flat_background_ink (cleanest on white/black speech bubbles)
    ink = flat_background_ink(crop)
    if ink is not None and ink.any():
        fill = float((ink > 0).mean())
        if 0.003 <= fill <= 0.62:
            return (ink > 0).astype(np.uint8)

    # Pass 2: Opponent-Channel Otsu for saturated UI panels (blue/cyan/red/purple)
    bgr = crop[:, :, :3] if crop.ndim == 3 and crop.shape[2] >= 3 else None
    if bgr is not None:
        bgr_u8 = bgr if bgr.dtype == np.uint8 else np.clip(bgr, 0, 255).astype(np.uint8)
        ch_h, ch_w = bgr_u8.shape[:2]
        bh, bw = max(1, ch_h // 10), max(1, ch_w // 10)
        b_ring = np.concatenate([
            bgr_u8[:bh].reshape(-1, 3),
            bgr_u8[-bh:].reshape(-1, 3),
            bgr_u8[:, :bw].reshape(-1, 3),
            bgr_u8[:, -bw:].reshape(-1, 3),
        ], axis=0).astype(np.float32)
        bg_med = np.median(b_ring, axis=0)
        if float(bg_med.max() - bg_med.min()) >= 45.0:
            weak_ch = int(np.argmin(bg_med))
            _, hi = cv2.threshold(bgr_u8[:, :, weak_ch], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            border_hi = np.concatenate([hi[0, :], hi[-1, :], hi[:, 0], hi[:, -1]])
            fg = (hi == 0) if np.mean(border_hi > 0) >= 0.5 else (hi > 0)
            if 0.01 <= float(fg.mean()) <= 0.52:
                return fg.astype(np.uint8)
    else:
        bgr_u8 = None

    # Pass 3: Adaptive Top-Hat / Black-Hat local stroke extraction on grayscale
    gray = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2GRAY) if bgr_u8 is not None else (
        np.clip(crop[:, :, 0] if crop.ndim == 3 else crop, 0, 255).astype(np.uint8)
    )
    border_g = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    med_bg = float(np.median(border_g))
    k_size = max(9, min(21, (min(gray.shape[:2]) // 6) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    strokes = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT if med_bg < 140.0 else cv2.MORPH_BLACKHAT, kernel)
    if float(strokes.max()) >= 30.0:
        _, bin_s = cv2.threshold(strokes, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        fg = bin_s > 0
        if 0.01 <= float(fg.mean()) <= 0.52:
            return fg.astype(np.uint8)

    # Pass 4: Fallback to precomputed letters_mask whose shape agrees with region
    region = obj["region"]
    try:
        mask = decode_mask_value(obj.get("letters_mask"))
        shape = (int(region["y2"]) - int(region["y1"]), int(region["x2"]) - int(region["x1"]))
        if mask is not None and mask.ndim == 2 and mask.shape == shape and mask.any():
            return (mask > 0).astype(np.uint8)
    except (TypeError, ValueError, KeyError, OSError):
        pass
    return None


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


def rank_fallbacks(primary, candidates):
    reference = font_profile(str(primary))
    if reference is None:
        return list(candidates)
    return sorted(candidates, key=lambda path: style_distance(reference, font_profile(str(path))))


def _candidate_records(target: str, *, exclude_fonts: frozenset[str] | None = None) -> list:
    """Return pruned core candidate font records drawable for `target`."""
    all_records = load_font_catalog().records
    by_id = {rec.id: rec for rec in all_records if rec.path.is_file()}
    excluded = exclude_fonts or frozenset()
    core = [by_id[fid] for fid in CORE_AUTO_MATCH_FONTS if fid in by_id and fid not in excluded]
    if target:
        probe_target = target.replace("\u2026", "...")
        drawable_core = [rec for rec in core if font_draws_text(rec.path, probe_target)]
        if drawable_core:
            return drawable_core
        return [
            rec for rec in all_records
            if rec.path.is_file() and rec.id not in excluded and font_draws_text(rec.path, probe_target)
        ]
    return core or [rec for rec in all_records if rec.path.is_file() and rec.id not in excluded]


def _style_match(profile, obj, target):
    """Pure visual style fallback for non-Latin source text using the pruned core pool."""
    scored = []
    exclude_fonts = _excluded_fonts_for_object(obj)
    for record in _candidate_records(target, exclude_fonts=exclude_fonts):
        candidate = font_profile(str(record.path))
        if candidate is None:
            continue
        distance = 4.0 * abs(profile[2] - candidate[2])
        if len(profile) >= 5 and len(candidate) >= 5:
            distance += 0.06 * abs(profile[3] - candidate[3]) + 0.25 * abs(profile[4] - candidate[4])
        scored.append((distance, record.default_rank, record.id))
    scored.sort()
    if not scored or scored[0][0] > 0.24:
        return None
    gap = scored[1][0] - scored[0][0] if len(scored) > 1 else 1.0
    if gap < 0.018:
        return None
    return scored[0][2], {
        "reason": "source_style_match",
        "distance": round(scored[0][0], 4),
        "margin": round(gap, 4),
        "source_profile": list(profile),
    }


def match_font(raw, obj, target):
    """Match the closest font in CORE_AUTO_MATCH_FONTS directly to the raw ink letters."""
    text = str(obj.get("source_read") or obj.get("ocr_text") or "").strip()
    alpha_chars = sum(c.isalpha() for c in text)
    if alpha_chars < 4:
        return None
    ink = source_ink(raw, obj)
    tight = _tight(ink) if ink is not None else None
    if tight is None or min(tight.shape) < 8:
        return None

    exclude_fonts = _excluded_fonts_for_object(obj)
    candidates = _candidate_records(target, exclude_fonts=exclude_fonts)
    if not candidates:
        return None
    latin_chars = sum("A" <= c.upper() <= "Z" for c in text)
    if latin_chars >= 3 and latin_chars >= 0.7 * alpha_chars:
        matched = crawl_match_font(ink, text, candidates, None)
        if matched is not None:
            font_id, meta = matched
            profile = ink_profile(ink)
            if profile is not None:
                meta["source_profile"] = list(profile)
            return font_id, meta
        return None

    profile = ink_profile(ink)
    if profile is None:
        return None
    return _style_match(profile, obj, target)


def match_series_prior(raw, obj, target, prior):
    """Reuse a series style only when independent local evidence agrees."""
    from app.render.font_catalog import resolve_font_id
    from app.series_memory import clean_typography, typography_key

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
    return item["font"], {
        "reason": "series_typography_prior",
        "samples": item["samples"],
        "source_profile": list(profile),
    }
