from __future__ import annotations

from app.render.font_catalog import load_font_catalog
from app.render.font_metrics import font_draws_text
from app.render.font_profiles import (
    _tight,
    font_profile,
    ink_profile,
    rank_fallbacks as _rank_fallbacks,
    similar_profiles,
)
from app.render.glyph_crawler import crawl_match_font
from app.render.source_ink import source_ink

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


def rank_fallbacks(primary, candidates):
    return _rank_fallbacks(primary, candidates, profile_fn=font_profile)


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
