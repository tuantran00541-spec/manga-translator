"""Elastic per-character contour-hug glyph crawler for raw comic lettering."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.render.font_catalog import font_file_revision

CRAWL_HEIGHT = 28
_PAD_Y = 8
_PAD_LEFT = 16
_SLANT_THRESHOLD = 0.12
_MIN_SOFT_DICE = 0.68
_MIN_EXACT_IOU = 0.40
_MAX_CHAMFER = 0.065
_PREFERRED_FONT_ID = "dialogue.mac-dinh-3"
_PREFERRED_TIE_MARGIN = 0.05
_MAX_WORD_ASPECT = 16.0
_MAX_WORDS = 5
_DILATE_KERNEL = np.ones((3, 3), dtype=np.uint8)
_QUOTE_MAP = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'})


def _freeze(arr: np.ndarray) -> np.ndarray:
    arr.flags.writeable = False
    return arr


def resize_binary(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize a binary mask cleanly using 0/255 INTER_AREA averaging (avoids 0/1 uint8 truncation)."""
    src = (mask > 0).astype(np.uint8) * 255
    resized = (cv2.resize(src, (width, height), interpolation=cv2.INTER_AREA) >= 128).astype(np.uint8)
    if not resized.any() and src.any():
        resized = (cv2.resize(src, (width, height), interpolation=cv2.INTER_NEAREST) >= 128).astype(np.uint8)
    return resized


_resize_binary = resize_binary


def _find_runs(proj: np.ndarray, *, above: bool, thresh: int = 0) -> list[tuple[int, int]]:
    """Return contiguous [start, end) index runs where proj > thresh (or <= thresh)."""
    active = (proj > thresh) if above else (proj <= thresh)
    if not active.any():
        return []
    edges = np.flatnonzero(np.diff(np.concatenate(([0], active.astype(np.int8), [0]))))
    return [(int(s), int(e)) for s, e in zip(edges[::2], edges[1::2])]


def clean_ink_components(ink: np.ndarray) -> np.ndarray | None:
    """Remove 1-2px speckles, thin full-width horizontal rules, and hollow UI frames."""
    mask = (ink > 0).astype(np.uint8)
    ih, iw = mask.shape[:2]
    if ih < 6 or iw < 6:
        return None
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean = np.zeros_like(mask)
    for idx in range(1, n_cc):
        _, _, cw, ch, area = stats[idx]
        if area < 3:
            continue
        is_hollow_frame = cw > 0.85 * iw and ch > 0.85 * ih and area < 0.35 * cw * ch
        is_thin_h_rule = cw > 0.90 * iw and ch <= 4
        if not (is_hollow_frame or is_thin_h_rule):
            clean[labels == idx] = 1
    return clean if int(clean.sum()) >= 25 else None


def _tokenize_source(src: str) -> list[str]:
    normalized = src.translate(_QUOTE_MAP).replace("\u2026", "...").replace("\u2014", " - ").replace("\u2013", " - ")
    tokens: list[str] = []
    for raw_t in normalized.split():
        cleaned = "".join(c for c in raw_t.strip('"') if 33 <= ord(c) <= 126)
        if cleaned and any(c.isalnum() for c in cleaned):
            tokens.append(cleaned)
    return tokens


def _split_tall_band(ink: np.ndarray, y0: int, y1: int, med_cc_h: float, depth: int = 0) -> list[tuple[int, int]]:
    bh = y1 - y0
    if depth >= 5 or med_cc_h < 6 or bh <= 1.8 * med_cc_h:
        return [(y0, y1)]
    rp = ink[y0:y1, :].sum(axis=1).astype(np.float32)
    max_r = float(rp.max())
    margin = max(int(0.5 * med_cc_h), bh // 5)
    if max_r <= 0 or margin >= bh - margin:
        return [(y0, y1)]
    v_rel = margin + int(np.argmin(rp[margin:bh - margin]))
    if rp[v_rel] <= 0.15 * max_r:
        return (
            _split_tall_band(ink, y0, y0 + v_rel, med_cc_h, depth + 1)
            + _split_tall_band(ink, y0 + v_rel + 1, y1, med_cc_h, depth + 1)
        )
    return [(y0, y1)]


def _segment_lines(ink: np.ndarray) -> list[tuple[int, int, int, int]]:
    h = ink.shape[0]
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    cc_hs = [
        int(stats[i, cv2.CC_STAT_HEIGHT])
        for i in range(1, n_cc)
        if stats[i, cv2.CC_STAT_AREA] >= 12 and 6 <= stats[i, cv2.CC_STAT_HEIGHT] <= 0.65 * h
    ]
    med_cc_h = float(np.median(cc_hs)) if cc_hs else 0.0

    row_proj = ink.sum(axis=1)
    bands: list[tuple[int, int]] = []
    for y0, y1 in _find_runs(row_proj, above=True, thresh=0):
        bands.extend(_split_tall_band(ink, y0, y1, med_cc_h))

    heights = [y1 - y0 for y0, y1 in bands if (y1 - y0) >= 6]
    if not heights:
        return []
    med_h = float(np.median(heights))
    min_h = max(7, int(0.45 * med_h))
    merge_gap = max(3, int(0.35 * med_h))

    merged: list[list[int]] = []
    for y0, y1 in bands:
        if y1 - y0 < 3:
            continue
        if merged and (y1 - y0) < min_h and (y0 - merged[-1][1]) <= merge_gap:
            merged[-1][1] = y1
        else:
            merged.append([y0, y1])

    lines: list[tuple[int, int, int, int]] = []
    i = 0
    while i < len(merged):
        y0, y1 = merged[i]
        if (y1 - y0) < min_h and i + 1 < len(merged) and (merged[i + 1][0] - y1) <= merge_gap:
            merged[i + 1][0] = y0
            i += 1
            continue
        if (y1 - y0) >= min_h:
            ys, xs = np.where(ink[y0:y1, :] > 0)
            if len(xs) >= 12:
                lines.append((y0 + int(ys.min()), y0 + int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1))
        i += 1
    return lines


def _assign_words_to_lines(words: list[str], lines: list[tuple[int, int, int, int]]) -> list[list[str]] | None:
    """Partition `words` into `len(lines)` contiguous slices matching visual line aspect ratios."""
    n_lines, n_words = len(lines), len(words)
    if n_lines == 0 or n_words < n_lines or n_lines > 20 or n_words > 80:
        return None
    if n_lines == 1:
        return [words]

    vis = [max(0.5, (x1 - x0) / max(1.0, (y1 - y0))) for y0, y1, x0, x1 in lines]
    vis_frac = [v / sum(vis) for v in vis]
    w_lens = [float(len(w)) for w in words]
    total_chars = sum(w_lens) + 0.5 * (n_words - n_lines)

    inf = 1e9
    dp = [[inf] * (n_words + 1) for _ in range(n_lines + 1)]
    parent = [[-1] * (n_words + 1) for _ in range(n_lines + 1)]
    dp[0][0] = 0.0
    for l_idx in range(1, n_lines + 1):
        vf = vis_frac[l_idx - 1]
        for j in range(l_idx, n_words - (n_lines - l_idx) + 1):
            for i in range(l_idx - 1, j):
                if dp[l_idx - 1][i] >= inf:
                    continue
                sf = (sum(w_lens[i:j]) + 0.5 * max(0, (j - i) - 1)) / total_chars
                cand = dp[l_idx - 1][i] + abs(sf - vf)
                if cand < dp[l_idx][j]:
                    dp[l_idx][j], parent[l_idx][j] = cand, i

    if dp[n_lines][n_words] >= inf:
        return None
    out: list[list[str]] = []
    cur = n_words
    for l_idx in range(n_lines, 0, -1):
        prev = parent[l_idx][cur]
        out.append(words[prev:cur])
        cur = prev
    out.reverse()
    return out


def _split_line_into_words(line_ink: np.ndarray, line_words: list[str]) -> list[tuple[np.ndarray, str]]:
    k = len(line_words)
    lh, lw = line_ink.shape[:2]
    if k == 0 or lh < 6 or lw < 6:
        return []
    if k == 1:
        ys, xs = np.where(line_ink > 0)
        return [(line_ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1], line_words[0])] if len(xs) >= 10 else []

    col_proj = line_ink.sum(axis=0)
    min_gap = max(2, lh // 8)
    gaps = [
        (gs, ge, ge - gs)
        for gs, ge in _find_runs(col_proj, above=False, thresh=0)
        if gs > 0 and ge < lw and (ge - gs) >= min_gap
    ]
    if len(gaps) < k - 1 and lh >= 18:
        gaps = [
            (gs, ge, ge - gs)
            for gs, ge in _find_runs(col_proj, above=False, thresh=1)
            if gs > 0 and ge < lw and (ge - gs) >= min_gap
        ]
    if len(gaps) < k - 1:
        return [(line_ink, " ".join(line_words))]

    # Match each expected word boundary left-to-right to the best-scoring wide gap.
    w_lens = [float(len(w)) for w in line_words]
    tot = sum(w_lens) + 0.5 * (k - 1)
    max_gw = float(max(g[2] for g in gaps))
    chosen: list[tuple[int, int, int]] = []
    start_g = 0
    acc = 0.0
    for idx in range(k - 1):
        acc += w_lens[idx] + 0.25
        target = acc / tot
        acc += 0.25
        end_g = len(gaps) - (k - 2 - idx)
        best_i = max(
            range(start_g, end_g),
            key=lambda gi: (gaps[gi][2] / max_gw) - 1.5 * abs(0.5 * (gaps[gi][0] + gaps[gi][1]) / lw - target),
        )
        chosen.append(gaps[best_i])
        start_g = best_i + 1
    bounds = [0]
    for gs, ge, _ in chosen:
        bounds.extend((gs, ge))
    bounds.append(lw)

    pairs: list[tuple[np.ndarray, str]] = []
    for wi in range(k):
        sub = line_ink[:, bounds[2 * wi]:bounds[2 * wi + 1]]
        ys, xs = np.where(sub > 0)
        if len(xs) >= 12:
            tight = sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            raw_asp = tight.shape[1] / max(1.0, tight.shape[0])
            exp_asp = max(0.3, len(line_words[wi]) * 0.6)
            if 0.3 * exp_asp <= raw_asp <= 3.0 * exp_asp:
                pairs.append((tight, line_words[wi]))
    return pairs


def extract_crawl_words(ink: np.ndarray, source_text: str) -> list[tuple[np.ndarray, str]]:
    words = _tokenize_source(source_text)
    lines = _segment_lines(ink) if words else []
    if not lines:
        return []
    assigned = _assign_words_to_lines(words, lines)
    pairs: list[tuple[np.ndarray, str]] = []
    if assigned is not None:
        for (y0, y1, x0, x1), lwords in zip(lines, assigned):
            pairs.extend(_split_line_into_words(ink[y0:y1, x0:x1], lwords))
    elif len(lines) == 1:
        y0, y1, x0, x1 = lines[0]
        pairs.append((ink[y0:y1, x0:x1], " ".join(words)))

    rich = [
        p for p in pairs
        if sum(c.isalnum() for c in p[1]) >= 2
        and min(p[0].shape) >= 7
        and p[0].shape[1] <= _MAX_WORD_ASPECT * p[0].shape[0]
    ]
    if not rich:
        rich = [
            p for p in pairs
            if sum(c.isalnum() for c in p[1]) >= 1
            and p[0].shape[0] >= 7
            and p[0].shape[1] <= _MAX_WORD_ASPECT * p[0].shape[0]
        ]
    rich.sort(key=lambda p: (min(10, sum(c.isalnum() for c in p[1])), p[0].shape[1]), reverse=True)
    return rich[:_MAX_WORDS]


def _warp_shear(mask: np.ndarray, shear: float) -> np.ndarray:
    h, w = mask.shape[:2]
    pad_x = int(abs(shear) * h) + 4
    mat = np.array([[1.0, shear, pad_x - shear * h * 0.5], [0.0, 1.0, 0.0]], dtype=np.float32)
    warped = cv2.warpAffine((mask > 0).astype(np.uint8) * 255, mat, (w + 2 * pad_x, h), flags=cv2.INTER_LINEAR, borderValue=0)
    return (warped >= 128).astype(np.uint8)


def estimate_shear(masks: list[np.ndarray]) -> float:
    """Estimate italic shear tan(theta) by maximizing vertical-projection energy."""
    normed = []
    for mask in masks:
        h, w = mask.shape[:2]
        if h < 7 or w < 7:
            continue
        nw = max(6, min(260, int(round(w * (CRAWL_HEIGHT / float(h))))))
        resized = resize_binary(mask, nw, CRAWL_HEIGHT)
        if resized.any():
            normed.append(resized)
    if not normed:
        return 0.0
    best_s, best_e = 0.0, -1.0
    for si in range(-16, 17, 2):
        s = si * 0.02
        tot_e = 0.0
        for r in normed:
            cp = _warp_shear(r, s).sum(axis=0, dtype=np.float32)
            # Normalize by total ink pixels so bilinear area changes cannot bias shear selection.
            tot_e += float(np.dot(cp, cp)) / max(1.0, float(cp.sum()))
        if tot_e > best_e:
            best_e, best_s = tot_e, s
    return best_s


def _deshear_mask(mask: np.ndarray, shear: float) -> np.ndarray:
    if abs(shear) < 0.05:
        return mask
    warped = _warp_shear(mask, shear)
    ys, xs = np.where(warped > 0)
    return warped[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(xs) else mask


def _render_tight_text(font: ImageFont.FreeTypeFont, text: str) -> tuple[np.ndarray | None, int]:
    """Render `text` on a dynamic bbox-sized canvas without clipping negative bearings."""
    bbox = font.getbbox(text)
    if not bbox or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        return None, 0
    bx0, by0, bx1, by1 = bbox
    margin = 4
    w = min(4000, (bx1 - bx0) + 2 * margin)
    h = min(1000, (by1 - by0) + 2 * margin)
    img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(img).text((margin - bx0, margin - by0), text, font=font, fill=255)
    mask = (np.asarray(img) > 127).astype(np.uint8)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None, 0
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    return np.ascontiguousarray(mask[y0:y1, x0:x1]), by0 + (y0 - margin)


@dataclass(frozen=True)
class _GlyphTemplate:
    mask: np.ndarray
    h: int
    w: int
    y_top: int
    adv: float
    fg_y: np.ndarray
    fg_x: np.ndarray


@lru_cache(maxsize=64)
def _calibrated_font_metrics(font_path: str, rev: tuple[int, int]) -> tuple[int, int, float]:
    """Return thread-safe immutable (calibrated_pt, ref_y_top, native_shear)."""
    probe_pt = 44
    probe_mask, _ = _render_tight_text(ImageFont.truetype(font_path, probe_pt), "HEMN")
    h0 = max(8, probe_mask.shape[0]) if probe_mask is not None else CRAWL_HEIGHT
    cal_pt = max(12, int(round(probe_pt * (CRAWL_HEIGHT / float(h0)))))
    cal_mask, ref_y_top = _render_tight_text(ImageFont.truetype(font_path, cal_pt), "HEMNITL")
    shear = estimate_shear([cal_mask]) if cal_mask is not None else 0.0
    return cal_pt, ref_y_top, shear


@lru_cache(maxsize=8192)
def _get_glyph(font_path: str, rev: tuple[int, int], ch: str) -> _GlyphTemplate | None:
    try:
        cal_pt, ref_y_top, _ = _calibrated_font_metrics(font_path, rev)
        font = ImageFont.truetype(font_path, cal_pt)
    except (OSError, ValueError):
        return None

    if ch == " ":
        try:
            adv = float(font.getlength(" "))
        except (OSError, ValueError, AttributeError):
            adv = CRAWL_HEIGHT * 0.35
        ei = _freeze(np.zeros(0, dtype=np.int32))
        return _GlyphTemplate(_freeze(np.zeros((1, 1), dtype=np.uint8)), 1, 1, 0, max(3.0, adv), ei, ei)

    sub, origin_y_top = _render_tight_text(font, ch)
    if sub is None:
        return None
    sub = _freeze(sub)
    try:
        adv = float(font.getlength(ch))
    except (OSError, ValueError, AttributeError):
        adv = float(sub.shape[1]) + 2.0
    fg_y, fg_x = np.where(sub > 0)
    return _GlyphTemplate(
        sub, sub.shape[0], sub.shape[1], origin_y_top - ref_y_top, max(float(sub.shape[1]) * 0.85, adv),
        _freeze(fg_y.astype(np.int32)), _freeze(fg_x.astype(np.int32)),
    )


class _PreparedRawWord:
    __slots__ = ("word", "mask", "h", "w", "pad_left", "dt", "dil")

    def __init__(self, raw_mask: np.ndarray, word: str):
        self.word = word
        rh, rw = raw_mask.shape[:2]
        nw = max(5, int(round(rw * (CRAWL_HEIGHT / max(1.0, float(rh))))))
        bin_m = _resize_binary(raw_mask, nw, CRAWL_HEIGHT)
        ys, xs = np.where(bin_m > 0)
        if len(xs) > 0:
            bin_m = bin_m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        self.h, self.w = bin_m.shape[:2]
        # Asymmetric right padding guarantees wider fonts (up to 1.7x raw width) fit without right-edge clipping.
        self.pad_left = _PAD_LEFT
        pad_right = max(_PAD_LEFT, int(math.ceil(self.w * 0.75)))
        padded = np.zeros((self.h + 2 * _PAD_Y, self.pad_left + self.w + pad_right), dtype=np.uint8)
        padded[_PAD_Y:_PAD_Y + self.h, self.pad_left:self.pad_left + self.w] = bin_m
        self.mask = padded
        self.dt = cv2.distanceTransform(1 - padded, cv2.DIST_L2, 3)
        self.dil = cv2.dilate(padded, _DILATE_KERNEL, iterations=1)


def _best_glyph_position(
    prep: _PreparedRawWord, g: _GlyphTemplate, base_x: int, base_y: int, min_x: int
) -> tuple[int, int]:
    """Slide glyph `g` locally to minimize distance onto raw ink without collapsing onto prior glyph."""
    h_c, w_c = prep.mask.shape[:2]
    dt = prep.dt
    dx_lim = max(2, min(6, g.w // 5))
    start_x = max(min_x, base_x)
    best_cost, best_x, best_y = float("inf"), start_x, base_y

    for dy_vals, dx_vals in (
        ((-2, 0, 2), range(-dx_lim, dx_lim + 1, 2)),
        ((-1, 0, 1), (-1, 0, 1)),
    ):
        cx, cy = (start_x, base_y) if best_cost == float("inf") else (best_x, best_y)
        for dy in dy_vals:
            yy = cy + dy
            if yy < 0 or yy + g.h > h_c:
                continue
            for dx in dx_vals:
                xx = cx + dx
                if xx < min_x or xx + g.w > w_c:
                    continue
                cost = float(dt[yy + g.fg_y, xx + g.fg_x].mean()) + 0.08 * abs(xx - base_x)
                if cost < best_cost:
                    best_cost, best_x, best_y = cost, xx, yy
    return best_x, best_y


def _scale_glyph(g: _GlyphTemplate, min_top: int, v_scale: float, rescale: bool) -> _GlyphTemplate | None:
    if len(g.fg_y) == 0:
        return _GlyphTemplate(g.mask, g.h, g.w, 0, g.adv * (v_scale if rescale else 1.0), g.fg_y, g.fg_x)
    if not rescale:
        return _GlyphTemplate(g.mask, g.h, g.w, g.y_top - min_top, g.adv, g.fg_y, g.fg_x)
    nh, nw = max(2, int(round(g.h * v_scale))), max(2, int(round(g.w * v_scale)))
    m = _resize_binary(g.mask, nw, nh)
    fy, fx = np.where(m > 0)
    if len(fy) == 0:
        return None
    return _GlyphTemplate(
        m, nh, nw, int(round((g.y_top - min_top) * v_scale)), g.adv * v_scale,
        fy.astype(np.int32), fx.astype(np.int32),
    )


def _crawl_font_on_word(
    prep: _PreparedRawWord, font_path: str, rev: tuple[int, int], word_str: str
) -> tuple[float, float, float, float]:
    """Return (loss, soft_dice, exact_iou, sym_chamfer) for crawling `word_str` onto `prep`."""
    word_clean = word_str.strip()
    if not prep.mask.any() or not word_clean:
        return 9.9, 0.0, 0.0, 9.9
    glyphs: list[_GlyphTemplate] = []
    for ch in word_clean:
        g = _get_glyph(font_path, rev, ch)
        if g is None:
            return 9.9, 0.0, 0.0, 9.9
        glyphs.append(g)
    ink_glyphs = [g for g in glyphs if len(g.fg_y) > 0]
    if not ink_glyphs:
        return 9.9, 0.0, 0.0, 9.9

    min_top = min(g.y_top for g in ink_glyphs)
    cand_h = max(6, max(g.y_top + g.h for g in ink_glyphs) - min_top)
    v_scale = prep.h / float(cand_h)
    if not 0.6 <= v_scale <= 1.75:
        return 2.0 + abs(math.log(max(0.1, v_scale))), 0.0, 0.0, 1.0

    active = [sg for g in glyphs if (sg := _scale_glyph(g, min_top, v_scale, abs(v_scale - 1.0) > 0.08)) is not None]
    if not active or len(active) != len(glyphs):
        return 9.9, 0.0, 0.0, 9.9

    nat_w = sum(g.adv for g in active[:-1]) + active[-1].w
    if nat_w <= 2 or not (0.50 * prep.w <= nat_w <= 1.70 * prep.w):
        return 2.0 + abs(math.log(max(1.0, nat_w) / max(1.0, float(prep.w)))), 0.0, 0.0, 1.0

    h_c, w_c = prep.mask.shape[:2]
    recon = np.zeros((h_c, w_c), dtype=np.uint8)
    cursor_x = float(prep.pad_left)
    min_x = 0
    track_scale = min(1.12, max(0.88, prep.w / max(1.0, nat_w)))

    for g in active:
        if len(g.fg_y) == 0:
            cursor_x += g.adv * track_scale
            continue
        bx, by = _best_glyph_position(prep, g, int(round(cursor_x)), _PAD_Y + g.y_top, min_x)
        sy, sx = by + g.fg_y, bx + g.fg_x
        valid = (sy >= 0) & (sy < h_c) & (sx >= 0) & (sx < w_c)
        if valid.any():
            recon[sy[valid], sx[valid]] = 1
        min_x = bx + max(1, g.w // 2)
        cursor_x = float(bx) + g.adv * track_scale

    recon_ink, raw_ink = recon > 0, prep.mask > 0
    if not recon_ink.any() or not raw_ink.any():
        return 9.9, 0.0, 0.0, 9.9

    d_f2r = float(prep.dt[recon_ink].mean()) / CRAWL_HEIGHT
    d_r2f = float(cv2.distanceTransform(1 - recon, cv2.DIST_L2, 3)[raw_ink].mean()) / CRAWL_HEIGHT
    sym_chamfer = 0.5 * (d_f2r + d_r2f)

    # Symmetric 1px-tolerant Dice overlap in [0, 1] + exact pixel Jaccard IoU.
    recon_dil = cv2.dilate(recon, _DILATE_KERNEL, iterations=1) > 0
    soft_dice = int((recon_ink & (prep.dil > 0)).sum() + (raw_ink & recon_dil).sum()) / max(1.0, float(recon_ink.sum() + raw_ink.sum()))
    exact_iou = int((recon_ink & raw_ink).sum()) / max(1.0, float((recon_ink | raw_ink).sum()))
    w_err = abs(math.log(max(1.0, nat_w) / max(1.0, float(prep.w))))
    mass_err = abs(math.log(max(1.0, float(recon_ink.sum())) / max(1.0, float(raw_ink.sum()))))

    loss = 3.0 * sym_chamfer + 0.5 * (1.0 - soft_dice) + 0.3 * (1.0 - exact_iou) + 0.25 * w_err + 0.25 * mass_err
    return float(loss), float(soft_dice), float(exact_iou), float(sym_chamfer)


def _evaluate_cases(
    preps: list[_PreparedRawWord], weights: list[float], fpath: str, rev: tuple[int, int]
) -> tuple[str, list[tuple[float, float, float, float]]]:
    cases = ["UPPER", "ORIG"] if any(p.word != p.word.upper() for p in preps) else ["UPPER"]
    best_case, best_avg, best_rows = "UPPER", float("inf"), []
    for mode in cases:
        rows = [_crawl_font_on_word(p, fpath, rev, p.word.upper() if mode == "UPPER" else p.word) for p in preps]
        avg_l = float(np.average([r[0] for r in rows], weights=weights))
        if not best_rows or (math.isfinite(avg_l) and avg_l < best_avg):
            best_case, best_avg, best_rows = mode, avg_l, rows
    return best_case, best_rows


def crawl_match_font(ink: np.ndarray, text: str, candidates: list, profile) -> tuple[str, dict] | None:
    """Match the closest font in `candidates` directly to raw Latin letters."""
    if not candidates or not _tokenize_source(text):
        return None
    clean = clean_ink_components(ink)
    if clean is None:
        return None
    word_pairs = extract_crawl_words(clean, text)
    if not word_pairs:
        return None

    bubble_shear = estimate_shear([m for m, _ in word_pairs])
    raw_slanted = abs(bubble_shear) >= _SLANT_THRESHOLD
    preps_raw = [_PreparedRawWord(m, w) for m, w in word_pairs]
    preps_ds = [_PreparedRawWord(_deshear_mask(m, bubble_shear), w) for m, w in word_pairs] if raw_slanted else preps_raw
    all_weights = [max(1.0, float(sum(c.isalnum() for c in w))) for _, w in word_pairs]

    per_font: list[tuple[str, str, bool, list[tuple[float, float, float, float]]]] = []
    word_aligned = [False] * len(word_pairs)

    for rec in candidates:
        fpath, rev = str(rec.path), font_file_revision(rec.path)
        try:
            font_shear = float(_calibrated_font_metrics(fpath, rev)[2])
        except (OSError, ValueError):
            font_shear = 0.0
        # Never match an inherently slanted italic font (e.g. bangers) onto upright raw lettering.
        if not raw_slanted and abs(font_shear) >= _SLANT_THRESHOLD:
            continue
        use_desheared = raw_slanted and abs(font_shear) < _SLANT_THRESHOLD
        need_italic = use_desheared and bubble_shear >= _SLANT_THRESHOLD
        best_case, best_rows = _evaluate_cases(preps_ds if use_desheared else preps_raw, all_weights, fpath, rev)
        for wi, (_, s_dice, e_iou, ch) in enumerate(best_rows):
            if s_dice >= _MIN_SOFT_DICE and e_iou >= _MIN_EXACT_IOU and ch <= _MAX_CHAMFER:
                word_aligned[wi] = True
        per_font.append((rec.id, best_case, need_italic, best_rows))

    good_idx = [i for i, ok in enumerate(word_aligned) if ok]
    if not good_idx:
        return None

    weights = [all_weights[i] for i in good_idx]
    scored = [
        (
            float(np.average([rows[i][0] for i in good_idx], weights=weights)),
            fid,
            cmode,
            need_it,
            float(np.average([rows[i][1] for i in good_idx], weights=weights)),
            float(np.average([rows[i][2] for i in good_idx], weights=weights)),
            float(np.average([rows[i][3] for i in good_idx], weights=weights)),
        )
        for fid, cmode, need_it, rows in per_font
    ]
    scored.sort(key=lambda item: item[0])
    # Prefer the primary comic lettering font on razor-thin ties so noisy short bubbles stay consistent.
    if scored and scored[0][1] != _PREFERRED_FONT_ID:
        for idx in range(1, len(scored)):
            cand = scored[idx]
            if (
                cand[1] == _PREFERRED_FONT_ID
                and cand[0] - scored[0][0] <= _PREFERRED_TIE_MARGIN
                and cand[4] >= _MIN_SOFT_DICE
                and cand[5] >= _MIN_EXACT_IOU
                and cand[6] <= _MAX_CHAMFER
            ):
                scored.insert(0, scored.pop(idx))
                break
    win_loss, win_id, win_case, win_italic, win_dice, win_eiou, win_ch = scored[0]
    if win_dice < _MIN_SOFT_DICE or win_eiou < _MIN_EXACT_IOU or win_ch > _MAX_CHAMFER:
        return None

    runner_loss = scored[1][0] if len(scored) > 1 else win_loss
    runner_dice = scored[1][4] if len(scored) > 1 else None
    margin = max(0.0, runner_loss - win_loss)
    meta = {
        "reason": "source_glyph_match",
        "score": round(win_dice, 3),
        "runner_up": round(runner_dice, 3) if runner_dice is not None else None,
        "loss": round(win_loss, 4),
        "margin": round(margin, 4),
        "chamfer": round(win_ch, 4),
        "exact_iou": round(win_eiou, 3),
        "case": win_case,
        "source_italic": bool(win_italic),
        "source_shear": round(bubble_shear, 3),
        "crawled_words": len(good_idx),
    }
    if profile is not None:
        meta["source_profile"] = list(profile)
    return win_id, meta
