"""Harvested-stroke copy renderer (Zero-Font upgrade, integrated 2026-12-19).

Mechanism: copy the source lettering's strokes themselves. Per source box with a
known transcription, glyphs are segmented, harvested as skeleton polylines +
local width profiles, and stored in a chapter glyph bank. Vietnamese text is
rendered from the bank (exact glyph copy / base + synthesized marks / case-folded
base), falling back per glyph to the parametric Zero-Font skeleton when the bank
has no usable base. 0 .ttf files; no generative models.

Production configuration (measured in zero-font-upgrade-20261219/REPORT-OPTIMIZE.md):
- Harvest: zero-padded distance transform (fixes narrow-glyph width inflation),
  vectorized width sampling, page-cached bank build.
- Default render lane: circle stamps with output-space radius correction
  ``max(0.6, w/2*scale - 0.65)`` (kills the +0.5-0.8px radius-convention halo).
- Fidelity lane (SFX/shout/title): measured-anisotropy ellipse field + DT/offset
  correction (v8f, 1 iteration) + per-stamp source-darkness gray.
- Splitter: baseline CC+valley splitter, DP splitter as fallback rescue.
- VI marks v2: anchored to rendered base ink bbox + stroke width, stacked-mark
  shrink/separation, horn as attached curved stroke, I-quality gate + synth I.
- Bank pick: top-K8 shortlist, score = glyph-identity x0.7 + self-IoU x0.3.
- Per-box winner pick vs parametric by the app's own ``_score_word_fit``.

The parametric Zero-Font (app/render/zero_font.py) remains the fallback renderer;
composition/sizing (frame-anchor law) is unchanged — HarvestFontFace implements
the same Pillow face contract as ZeroFontFace.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import threading
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from app.render import harvest_native as _hn

HARVEST_FONT_ID = "harvest-font.auto"
HARVEST_ENV = "MANGA_HARVEST_FONT"

RADIUS_SHRINK = 0.65
RADIUS_MIN = 0.6
ALPHA_FLOOR = 50
_HEAD_RATIO = 1.05
_FOOT_RATIO = 0.70
_MARK_GAP = 2.5
WINNER_MARGIN = 0.02
COVERAGE_MIN = 0.90
FIDELITY_KINDS = {"sfx", "shout", "title"}
_PICK_TOP_K = 8
_PICK_MED_SIM_FLOOR = 0.55
_PICK_NORM_SIZE = 40
_PICK_WIDTH_PEN = 0.15
# Cross-letter identity gate (2026-12-20 review fix): same-typeface signals
# only — parametric-template identity was measured unusable as a gate (true
# BB picks score 0.12-0.46 vs thin templates, margins to -0.43, overlapping
# every poison probe). Three measured layers, calibrated on BB1-3 + WHA1-3
# banks (zero true picks rejected there):
# - Letter gate: instances vote for their nearest letter median; if >= 40%
#   vote clearly (delta 0.05) for ONE other letter, the letter itself is
#   majority-foreign (true max 0.377; 3X+1N probe 0.50) -> parametric.
# - Candidate margin: a candidate must not match another letter's median
#   better than its own by more than 0.20 (true min margin -0.116).
# - Small-n bar: at n<=2 the own median is degenerate (self/union), so a
#   candidate matching another letter at >= 0.75 is rejected (true max
#   0.718; singleton X-as-N probe 0.757).
# See harvest-review-fix-20261220/REPORT.md for the full calibration tables.
_PICK_GATE_MARGIN = -0.20
_PICK_GATE_SMALL_N = 2
_PICK_GATE_OTHER_SIM = 0.75
_PICK_GATE_VOTE_DELTA = 0.05
_PICK_GATE_CONC = 0.40
_PICK_GATE_CONC_MIN_N = 4
# Vertical-stack merge guards: genuine "!" dot+stem merges measure x-overlap
# ratio >= 0.333 and dot height >= 0.22 of word height (BB/WHA calibration);
# quote/apostrophe stacks measure ratio <= 0.33 with piece height <= 0.09.
_VSTACK_MIN_OVERLAP_RATIO = 0.30
_VSTACK_MIN_PIECE_H_FRAC = 0.15

# User-directed (2026-12-19 22:40 +07): punctuation (! ? . , …) is left to the
# translation model to generate naturally; code does not chase punctuation
# fidelity. Punctuation glyphs route to the parametric fallback, and
# punctuation-only strings take the parametric path outright.
PUNCT_CHARS = set("!?.,…:;()[]{}<>«»\"'‘’“”–—-*/\\|@#%&+=~^_`·•")


def is_punct_char(ch: str) -> bool:
    if ch in PUNCT_CHARS:
        return True
    # Unicode punctuation/symbol categories cover □, CJK punctuation, etc.,
    # which the explicit set misses (render path treats them as punct too).
    import unicodedata

    return unicodedata.category(ch)[:1] in ("P", "S")


def is_punct_only(text: str) -> bool:
    s = [c for c in str(text or "") if not c.isspace()]
    return bool(s) and all(is_punct_char(c) for c in s)

__all__ = [
    "HARVEST_FONT_ID",
    "GlyphBank",
    "HarvestContext",
    "HarvestFontFace",
    "build_chapter_bank",
    "build_page_bank",
    "decide_harvest",
    "get_active_harvest",
    "get_chapter_bank_cached",
    "harvest_env_enabled",
    "harvest_glyph",
    "harvest_style_context",
    "harvest_word_probe_mask",
    "is_punct_char",
    "is_punct_only",
    "render_glyph_alpha",
    "split_word_chars",
    "vi_coverage",
]


def harvest_env_enabled() -> bool:
    """Harvest lane is on by default; MANGA_HARVEST_FONT=0 is the kill switch."""
    return str(os.environ.get(HARVEST_ENV, "1")).strip().lower() not in {"0", "false", "no", "off"}


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Stroke:
    pts: np.ndarray                 # (n,2) float64 x,y in glyph-box coords
    widths: np.ndarray              # (n,) full width profile
    left: np.ndarray | None = None  # fidelity lane: left radius along normal
    right: np.ndarray | None = None
    normals: np.ndarray | None = None
    r0: np.ndarray | None = None    # DT radius at skeleton points
    darkness: np.ndarray | None = None  # per-point source darkness 0..1


@dataclass
class HarvestGlyph:
    h: int
    w: int
    strokes: list[Stroke]
    ink_area: int
    mask: np.ndarray | None = None  # source glyph mask (for pick + fidelity upgrade)
    gray: np.ndarray | None = field(default=None, repr=False)
    _fidelity: "HarvestGlyph | None" = field(default=None, repr=False)

    def fidelity_glyph(self) -> "HarvestGlyph":
        """Lazily upgrade to the v8f ellipse-field glyph (cached per instance)."""
        if self._fidelity is not None:
            return self._fidelity
        out = self
        if self.mask is not None:
            try:
                fg = _harvest_glyph_fidelity(self.mask, gray=self.gray)
                if fg is not None:
                    out = fg
            except Exception:
                out = self
        self._fidelity = out
        return out

    def source_mask(self) -> np.ndarray | None:
        """Source glyph mask when present and non-empty."""
        return self.mask if self.mask is not None and self.mask.any() else None


@dataclass
class BankEntry:
    glyph: HarvestGlyph
    rel_h: float   # glyph height / word height
    rel_y0: float  # glyph top / word height
    rel_w: float   # glyph width / word height
    source_kind: str = ""   # vision_kind of the source object (provenance tag)
    style_key: str = ""     # profile style evidence at admission ("plain"/"stroke")
    _ink_rel_w: float | None = field(default=None, repr=False)
    _norm_mask: np.ndarray | None = field(default=None, repr=False)
    _self_iou: float | None = field(default=None, repr=False)

    def norm_mask(self) -> np.ndarray | None:
        """Cached 40x40 normalized source mask (None when maskless)."""
        if self._norm_mask is None:
            mask = self.glyph.source_mask()
            if mask is None:
                return None
            self._norm_mask = _norm_glyph_mask(mask)
        return self._norm_mask

    def self_render_iou(self) -> float:
        """IoU of this entry's own render vs its source mask, padded to a common canvas."""
        if self._self_iou is not None:
            return self._self_iou
        g = self.glyph
        m = g.source_mask()
        if m is None:
            self._self_iou = 0.0
            return 0.0
        r = _glyph_box_alpha(g, g.h)
        r_bin = (r > 0).astype(np.uint8)
        height = max(r_bin.shape[0], m.shape[0])
        width = max(r_bin.shape[1], m.shape[1])
        a = np.zeros((height, width), np.uint8)
        b = np.zeros((height, width), np.uint8)
        a[:r_bin.shape[0], :r_bin.shape[1]] = r_bin
        b[:m.shape[0], :m.shape[1]] = m
        self._self_iou = _mask_iou(a, b)
        return self._self_iou

    def advance_rel(self) -> float:
        """Honest advance (word-height units): max(box width, rendered ink width)."""
        if self._ink_rel_w is None:
            try:
                alpha, _pad = render_glyph_alpha(self.glyph, self.glyph.h)
                bb = _ink_bbox(alpha)
                self._ink_rel_w = ((bb[2] - bb[0]) / max(1, self.glyph.h)) * self.rel_h if bb else self.rel_w
            except Exception:
                self._ink_rel_w = self.rel_w
        return max(self.rel_w, self._ink_rel_w)


_BANK_UID_COUNTER = itertools.count(1)
_BANK_FACE_CACHE_MAX = 24


class GlyphBank:
    """Chapter (or page) bank of harvested glyph instances keyed by char."""

    def __init__(self) -> None:
        self.uid: int = next(_BANK_UID_COUNTER)
        self.entries: dict[str, list[BankEntry]] = defaultdict(list)
        self._pick_cache: dict[str, BankEntry | None] = {}
        self._median_cache: dict[str, np.ndarray | None] = {}
        self._support_cache: dict[str, int] = {}
        self._face_cache: OrderedDict[tuple, Any] = OrderedDict()
        self._lock = threading.RLock()
        self.meta: dict[str, Any] = {}

    def set_meta(self, meta: dict[str, Any]) -> None:
        with self._lock:
            self.meta = dict(meta)

    def get_cached_face(self, key) -> Any | None:
        with self._lock:
            hit = self._face_cache.get(key)
            if hit is not None:
                self._face_cache.move_to_end(key)
            return hit

    def put_cached_face(self, key, face: Any) -> None:
        with self._lock:
            self._face_cache[key] = face
            self._face_cache.move_to_end(key)
            while len(self._face_cache) > _BANK_FACE_CACHE_MAX:
                self._face_cache.popitem(last=False)

    def add(self, ch: str, entry: BankEntry) -> None:
        with self._lock:
            self.entries[ch].append(entry)
            # Picks depend on other letters' medians (identity gate), so any
            # add can move any letter's pick: clear both caches wholesale.
            self._pick_cache.clear()
            self._median_cache.clear()
            self._support_cache.clear()

    def letter_median(self, ch: str) -> np.ndarray | None:
        """Median normalized mask over the letter's mask-bearing instances."""
        if ch in self._median_cache:
            return self._median_cache[ch]
        norms = [nm for e in self.entries.get(ch, []) if (nm := e.norm_mask()) is not None]
        med = None
        if norms:
            med = (np.median(np.stack(norms, axis=0), axis=0) > 0).astype(np.uint8)
        self._median_cache[ch] = med
        return med

    def median_support(self, ch: str) -> int:
        """Mask-bearing instance count behind a letter's median."""
        if ch in self._support_cache:
            return self._support_cache[ch]
        n = sum(1 for e in self.entries.get(ch, []) if e.norm_mask() is not None)
        self._support_cache[ch] = n
        return n

    def reference_medians(self, exclude: str) -> list[tuple[str, np.ndarray]]:
        """(letter, median) pairs usable as identity-gate references.

        Only medians backed by >= 2 instances count: a single-instance
        "median" is just that instance, and instance-to-instance similarity
        is too noisy to gate on.
        """
        out = []
        for oc in self.entries:
            if oc == exclude or self.median_support(oc) < 2:
                continue
            om = self.letter_median(oc)
            if om is not None:
                out.append((oc, om))
        return out

    def chars(self) -> list[str]:
        return sorted(self.entries.keys())

    def instance_count(self) -> int:
        return sum(len(v) for v in self.entries.values())

    @property
    def all_caps(self) -> bool:
        """True when the source lettering has no usable lowercase instances."""
        lower = sum(len(v) for k, v in self.entries.items() if k.islower() and k.isalpha())
        upper = sum(len(v) for k, v in self.entries.items() if k.isupper() and k.isalpha())
        return upper >= 20 and lower < max(8, upper * 0.05)

    def pick(self, ch: str) -> BankEntry | None:
        with self._lock:
            if ch in self._pick_cache:
                return self._pick_cache[ch]
            out = _pick_entry(self, ch)
            self._pick_cache[ch] = out
            return out

    def entry_for(self, ch: str) -> tuple[BankEntry | None, str]:
        """Resolve a VI char to a bank entry: exact / base / case-folded / I-synth."""
        from app.render.zero_font import decompose_vi_char

        if is_punct_char(ch):
            return None, "punct"
        exact = self.pick(ch)
        if exact is not None:
            return exact, "exact"
        base, is_lo, marks = decompose_vi_char(ch)
        entry = self.pick(base) or self.pick(base.upper()) or self.pick(base.lower())
        if entry is not None and marks and is_lo:
            up = self.pick(base.upper())
            if up is not None and (entry.rel_w < 0.35 or entry.rel_h < 0.5):
                entry = up
        if entry is not None:
            return entry, "base"
        if base.upper() == "I":
            return None, "synth_i"
        return None, "missing"


# ---------------------------------------------------------------------------
# Segmentation (baseline CC+valley, DP fallback)
# ---------------------------------------------------------------------------

def _is_vertical_stack(a: list, b: list, word_h: int) -> bool:
    """True when two boxes are pieces of one glyph stacked vertically ("!" dot+stem).

    Requires x-overlap of at least _VSTACK_MIN_OVERLAP_RATIO of the narrower
    box and both pieces at least _VSTACK_MIN_PIECE_H_FRAC of the word height,
    so quote/apostrophe marks hovering over a neighbouring letter stay
    separate glyphs instead of merging into it.
    """
    overlap = min(a[2], b[2]) - max(a[0], b[0])
    if overlap <= 0:
        return False
    if min(a[3], b[3]) - max(a[1], b[1]) > 0:
        return False
    if overlap < _VSTACK_MIN_OVERLAP_RATIO * max(1, min(a[2] - a[0], b[2] - b[0])):
        return False
    return min(a[3] - a[1], b[3] - b[1]) >= _VSTACK_MIN_PIECE_H_FRAC * max(1, word_h)


def split_word_chars(word_mask: np.ndarray, n_chars: int) -> list[tuple[np.ndarray, tuple[int, int, int, int]]] | None:
    """Split a word mask into n_chars glyph masks via CC + projection valleys."""
    m = (word_mask > 0).astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    comps = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a >= 3:
            comps.append([x, y, x + w, y + h, i])
    if not comps:
        return None
    comps.sort(key=lambda c: c[0])
    merged: list = []
    for c in comps:
        if merged and (c[0] < merged[-1][2] - 0.35 * max(1, (c[2] - c[0]))
                       or _is_vertical_stack(merged[-1], c, m.shape[0])):
            m0 = merged[-1]
            m0[0] = min(m0[0], c[0]); m0[1] = min(m0[1], c[1])
            m0[2] = max(m0[2], c[2]); m0[3] = max(m0[3], c[3])
            m0[4] = m0[4] if isinstance(m0[4], list) else [m0[4]]
            m0[4].append(c[4])
        else:
            merged.append(c)
    while len(merged) > n_chars:
        gaps = [(merged[i + 1][0] - merged[i][2], i) for i in range(len(merged) - 1)]
        _, i = min(gaps)
        a, b = merged[i], merged[i + 1]
        ids = (a[4] if isinstance(a[4], list) else [a[4]]) + (b[4] if isinstance(b[4], list) else [b[4]])
        merged[i:i + 2] = [[min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]), ids]]
    while len(merged) < n_chars:
        widths = [(c[2] - c[0], i) for i, c in enumerate(merged)]
        wdt, i = max(widths)
        if wdt < 6:
            return _split_word_chars_dp(word_mask, n_chars)
        c = merged[i]
        ids = c[4] if isinstance(c[4], list) else [c[4]]
        sub = np.isin(lbl, ids).astype(np.uint8)
        colsum = sub[:, c[0]:c[2]].sum(axis=0).astype(np.float32)
        lo, hi = int(wdt * 0.25), int(wdt * 0.75)
        if hi <= lo:
            return _split_word_chars_dp(word_mask, n_chars)
        cut = c[0] + lo + int(np.argmin(colsum[lo:hi]))
        left = sub.copy(); left[:, cut:] = 0
        right = sub.copy(); right[:, :cut] = 0

        def bbox(mm):
            ys, xs = np.nonzero(mm)
            if len(xs) == 0:
                return None
            return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]

        lb, rb = bbox(left), bbox(right)
        if lb is None or rb is None:
            return _split_word_chars_dp(word_mask, n_chars)
        n += 1
        lbl[left > 0] = n
        left_ids = [n]
        n += 1
        lbl[right > 0] = n
        merged[i:i + 1] = [[lb[0], lb[1], lb[2], lb[3], left_ids],
                           [rb[0], rb[1], rb[2], rb[3], [n]]]
    glyphs = []
    for c in merged:
        ids = c[4] if isinstance(c[4], list) else [c[4]]
        g = np.isin(lbl, ids).astype(np.uint8)
        glyphs.append((g[c[1]:c[3], c[0]:c[2]], (c[0], c[1], c[2], c[3])))
    if len(glyphs) != n_chars:
        return _split_word_chars_dp(word_mask, n_chars)
    return glyphs


def _split_word_chars_dp(word_mask: np.ndarray, n_chars: int):
    """DP splitter fallback: width prior + cut-ink + component-crossing penalty."""
    m = (word_mask > 0).astype(np.uint8)
    H, W = m.shape
    if n_chars <= 0 or W < n_chars * 2 or m.sum() < 3:
        return None
    if n_chars == 1:
        ys, xs = np.nonzero(m)
        return [(m[ys.min():ys.max() + 1, xs.min():xs.max() + 1],
                 (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))]
    cuts = _hn.split_dp_cuts(m, n_chars)
    if cuts is not None:
        glyphs = []
        for s in range(n_chars):
            a, b = cuts[s], cuts[s + 1]
            sub = m[:, a:b]
            ys, xs = np.nonzero(sub)
            if len(xs) == 0:
                return None
            gx1, gx2 = a + int(xs.min()), a + int(xs.max()) + 1
            gy1, gy2 = int(ys.min()), int(ys.max()) + 1
            glyphs.append((m[gy1:gy2, gx1:gx2], (gx1, gy1, gx2, gy2)))
        return glyphs
    colsum = m.sum(axis=0).astype(np.float64)
    smooth = np.convolve(np.pad(colsum, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    _, lbl = cv2.connectedComponents(m, 8)
    cross_pen = np.zeros(W + 1)
    for b in range(1, W):
        left_ids = set(lbl[:, b - 1][lbl[:, b - 1] > 0].tolist())
        right_ids = set(lbl[:, b][lbl[:, b] > 0].tolist())
        cross_pen[b] = len(left_ids & right_ids)
    cand = set()
    for x in range(1, W):
        if smooth[x] <= smooth[x - 1] and (x == W - 1 or smooth[x] <= smooth[x + 1]):
            cand.add(x)
        if colsum[x] == 0:
            cand.add(x)
    cand = sorted(cand)
    if len(cand) > 48:
        cand = sorted(sorted(cand, key=lambda x: smooth[x])[:48])
    bounds = sorted(set([0] + cand + [W]))
    exp_w = W / n_chars
    ink_prefix = np.concatenate([[0], np.cumsum(colsum)])
    INF = 1e18
    B = len(bounds)
    dp = np.full((n_chars + 1, B), INF)
    par = np.full((n_chars + 1, B), -1, dtype=int)
    dp[0][0] = 0.0
    for k in range(1, n_chars + 1):
        for j in range(1, B):
            b = bounds[j]
            for i in range(j):
                if dp[k - 1][i] >= INF:
                    continue
                a = bounds[i]
                w = b - a
                if w < 2 or ink_prefix[b] - ink_prefix[a] < 3:
                    continue
                width_cost = ((w - exp_w) / max(1.0, exp_w)) ** 2 * 2.0
                cut_cost = 0.0
                if b < W:
                    cut_cost = (smooth[b] / max(1.0, H)) * 3.0 + cross_pen[b] * 0.8
                cost = dp[k - 1][i] + width_cost + cut_cost
                if cost < dp[k][j]:
                    dp[k][j] = cost
                    par[k][j] = i
    if dp[n_chars][B - 1] >= INF:
        return None
    cuts = []
    j = B - 1
    for k in range(n_chars, 0, -1):
        i = par[k][j]
        cuts.append(bounds[i])
        j = i
    cuts = sorted(cuts) + [W]
    glyphs = []
    for s in range(n_chars):
        a, b = cuts[s], cuts[s + 1]
        sub = m[:, a:b]
        ys, xs = np.nonzero(sub)
        if len(xs) == 0:
            return None
        gx1, gx2 = a + int(xs.min()), a + int(xs.max()) + 1
        gy1, gy2 = int(ys.min()), int(ys.max()) + 1
        glyphs.append((m[gy1:gy2, gx1:gx2], (gx1, gy1, gx2, gy2)))
    return glyphs

# ---------------------------------------------------------------------------
# Skeleton tracing + harvest
# ---------------------------------------------------------------------------

_SKELETON_OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _skeleton_graph(skel: np.ndarray):
    pts_arr = np.argwhere(skel > 0)
    H, W = skel.shape
    if len(pts_arr) == 0:
        return pts_arr, []
    # Pad the index map once and gather the 8 neighbor columns vectorized.
    # Offset order matches the original (dy, dx) row-major scan, so each
    # neighbor list is identical to the per-point loop version.
    idx = -np.ones((H + 2, W + 2), np.int32)
    idx[pts_arr[:, 0] + 1, pts_arr[:, 1] + 1] = np.arange(len(pts_arr))
    ys = pts_arr[:, 0] + 1
    xs = pts_arr[:, 1] + 1
    mat = np.stack([idx[ys + dy, xs + dx] for dy, dx in _SKELETON_OFFSETS], axis=1)
    neigh = [row[row >= 0].tolist() for row in mat]
    return pts_arr, neigh


def _trace_skeleton(skel: np.ndarray) -> list[np.ndarray]:
    got = _hn.trace_skeleton(skel)
    if got is not None:
        return got
    pts_arr, neigh = _skeleton_graph(skel)
    if len(pts_arr) == 0:
        return []
    deg = np.array([len(n) for n in neigh])
    starts = [i for i in range(len(pts_arr)) if deg[i] != 2]
    if not starts:
        starts = [0]
    visited: set[tuple[int, int]] = set()
    lines: list[np.ndarray] = []

    def ek(a: int, b: int) -> tuple[int, int]:
        return (min(a, b), max(a, b))

    for s in starts:
        for nb in neigh[s]:
            if ek(s, nb) in visited:
                continue
            path = [s, nb]
            visited.add(ek(s, nb))
            prev, cur = s, nb
            while deg[cur] == 2:
                nxt = [q for q in neigh[cur] if q != prev]
                if not nxt:
                    break
                q = nxt[0]
                if ek(cur, q) in visited:
                    break
                visited.add(ek(cur, q))
                path.append(q)
                prev, cur = cur, q
            lines.append(np.array([(pts_arr[p][1], pts_arr[p][0]) for p in path], dtype=np.float64))
    return lines


def _merged_strokes(skel: np.ndarray) -> list[np.ndarray]:
    """Skeleton edges merged at branch nodes by straightest continuation."""
    got = _hn.merged_strokes(skel)
    if got is not None:
        return got
    pts_arr, neigh = _skeleton_graph(skel)
    if len(pts_arr) == 0:
        return []
    deg = np.array([len(n) for n in neigh])
    special = set(i for i in range(len(pts_arr)) if deg[i] != 2)

    def ek(a: int, b: int) -> tuple[int, int]:
        return (min(a, b), max(a, b))

    edges: list[list[int]] = []
    visited: set[tuple[int, int]] = set()
    # Sorted start order is the single deterministic reference shared
    # with the native kernel's sorted mode; set iteration order would
    # make the Python lane diverge from the native lane (and across
    # CPython builds).
    starts = sorted(special) if special else [0]
    for s in starts:
        for nb in neigh[s]:
            if ek(s, nb) in visited:
                continue
            path = [s, nb]
            visited.add(ek(s, nb))
            prev, cur = s, nb
            while deg[cur] == 2:
                nxt = [q for q in neigh[cur] if q != prev]
                if not nxt:
                    break
                q = nxt[0]
                if ek(cur, q) in visited:
                    break
                visited.add(ek(cur, q))
                path.append(q)
                prev, cur = cur, q
            edges.append(path)
    if not special:
        return [np.array([(pts_arr[p][1], pts_arr[p][0]) for p in e], dtype=np.float64) for e in edges]

    def end_dir(path: list[int], at_start: bool) -> np.ndarray:
        if at_start:
            a = pts_arr[path[0]].astype(float)
            b = pts_arr[path[min(2, len(path) - 1)]].astype(float)
        else:
            a = pts_arr[path[-1]].astype(float)
            b = pts_arr[path[max(0, len(path) - 3)]].astype(float)
        v = b - a
        n = float(np.hypot(*v))
        return v / n if n > 0 else v

    link: dict[tuple[int, int], tuple[int, int]] = {}
    inc: dict[int, list[tuple[int, int]]] = {}
    for ei, e in enumerate(edges):
        for end, node in ((0, e[0]), (1, e[-1])):
            if deg[node] >= 3:
                inc.setdefault(node, []).append((ei, end))
    for lst in inc.values():
        remaining = lst[:]
        while len(remaining) >= 2:
            best = None
            for x in range(len(remaining)):
                for y in range(x + 1, len(remaining)):
                    ex, ax = remaining[x]
                    ey, ay = remaining[y]
                    if ex == ey:
                        continue
                    dot = float(np.dot(end_dir(edges[ex], ax == 0), end_dir(edges[ey], ay == 0)))
                    if best is None or dot < best[0]:
                        best = (dot, x, y)
            if best is None or best[0] >= -0.2:
                break
            _, x, y = best
            ex, ax = remaining[x]
            ey, ay = remaining[y]
            link[(ex, ax)] = (ey, ay)
            link[(ey, ay)] = (ex, ax)
            remaining = [r for k, r in enumerate(remaining) if k not in (x, y)]
    used: set[int] = set()
    strokes: list[np.ndarray] = []
    for ei in range(len(edges)):
        if ei in used:
            continue
        chain = [ei]
        used.add(ei)
        cur_e, cur_end = ei, 1
        while (cur_e, cur_end) in link:
            ne, nend = link[(cur_e, cur_end)]
            if ne in used:
                break
            chain.append(ne)
            used.add(ne)
            cur_e, cur_end = ne, 1 - nend
        cur_e, cur_end = ei, 0
        while (cur_e, cur_end) in link:
            ne, nend = link[(cur_e, cur_end)]
            if ne in used:
                break
            chain.insert(0, ne)
            used.add(ne)
            cur_e, cur_end = ne, 1 - nend
        pts: list[int] = []
        for eidx in chain:
            e = edges[eidx]
            if pts and e[0] != pts[-1]:
                e = e[::-1]
            pts.extend(e[1:] if pts else e)
        if len(pts) >= 2:
            strokes.append(np.array([(pts_arr[p][1], pts_arr[p][0]) for p in pts], dtype=np.float64))
    return strokes


def _tangents_normals(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(pts)
    tang = np.zeros_like(pts)
    for i in range(n):
        tang[i] = pts[min(n - 1, i + 1)] - pts[max(0, i - 1)]
    norm = np.hypot(tang[:, 0], tang[:, 1])
    norm[norm == 0] = 1.0
    tang = tang / norm[:, None]
    return tang, np.stack([-tang[:, 1], tang[:, 0]], axis=1)


def _smooth1d(v: np.ndarray, win: int = 3) -> np.ndarray:
    if len(v) < win:
        return v
    pad = win // 2
    vp = np.pad(v, pad, mode="edge")
    return np.convolve(vp, np.ones(win) / win, mode="valid")


def _sample_batch(img_f: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    return cv2.remap(img_f, xs.astype(np.float32).reshape(1, -1),
                     ys.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0).ravel()


def _ray_extent_batch(mask_f: np.ndarray, xs: np.ndarray, ys: np.ndarray,
                      dxs: np.ndarray, dys: np.ndarray, max_rs: np.ndarray) -> np.ndarray:
    n = len(xs)
    if n == 0:
        return np.zeros(0)
    step = 0.5
    max_rs = np.clip(np.nan_to_num(max_rs, nan=0.0, posinf=200.0, neginf=0.0), 0.0, 200.0)
    max_d = float(max_rs.max())
    ds = np.arange(0.0, max_d + step, step)
    gx = xs[:, None] + dxs[:, None] * ds[None, :]
    gy = ys[:, None] + dys[:, None] * ds[None, :]
    vals = cv2.remap(mask_f, gx.astype(np.float32), gy.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    below = (vals < 0.5) & (ds[None, :] <= max_rs[:, None] + 1e-9)
    has = below.any(axis=1)
    first = np.argmax(below, axis=1)
    ext = max_rs.astype(np.float64).copy()
    rows = np.where(has)[0]
    if len(rows):
        f = first[rows]
        prev_v = vals[rows, np.maximum(f - 1, 0)]
        v = vals[rows, f]
        t = np.where(prev_v > v, (prev_v - 0.5) / np.maximum(1e-6, prev_v - v), 1.0)
        ext[rows] = np.where(f == 0, 0.0, ds[np.maximum(f - 1, 0)] + t * step)
    return ext


def _zero_padded(g: np.ndarray, pad: int = 2) -> np.ndarray:
    return np.pad(g, pad, mode="constant")


def harvest_glyph(gmask: np.ndarray, gray: np.ndarray | None = None) -> HarvestGlyph | None:
    """Fast-lane harvest: zero-padded DT + vectorized width sampling."""
    g = (gmask > 0).astype(np.uint8)
    if g.sum() < 8:
        return None
    pad = 2
    gp = _zero_padded(g, pad)
    dt = cv2.distanceTransform(gp, cv2.DIST_L2, 5)
    skel = cv2.ximgproc.thinning(gp * 255)
    lines = [ln for ln in _trace_skeleton(skel) if len(ln) >= 2]
    if not lines:
        return None
    H, W = gp.shape
    lens = [len(ln) for ln in lines]
    allpts = np.concatenate(lines, axis=0)
    xs = np.clip(np.rint(allpts[:, 0]).astype(np.intp), 0, W - 1)
    ys = np.clip(np.rint(allpts[:, 1]).astype(np.intp), 0, H - 1)
    allw = np.clip(dt[ys, xs].astype(np.float64) * 2.0, 0.8, 40.0)
    darkness = None
    if gray is not None:
        gp_gray = _zero_padded(gray.astype(np.float32), pad)
        darkness = np.clip((255.0 - gp_gray[ys, xs].astype(np.float64)) / 255.0, 0.05, 1.0)
    offs = np.concatenate(([0], np.cumsum(lens)))
    strokes: list[Stroke] = []
    for i, ln in enumerate(lines):
        pts = ln.astype(np.float64) - pad
        strokes.append(Stroke(
            pts=pts,
            widths=allw[offs[i]:offs[i + 1]],
            darkness=None if darkness is None else darkness[offs[i]:offs[i + 1]],
        ))
    strokes = [s for s in strokes if len(s.pts) >= 3 or float(np.max(s.widths)) >= 3.0]
    # Dot strokes: small CCs (e.g. "!" dot) thin to a single point and produce
    # no kept skeleton line — re-add them as centroid + equivalent-diameter stamps.
    n_cc, lbl, stats, cents = cv2.connectedComponentsWithStats(g, 8)
    kept_pts = np.zeros(g.shape, bool)
    for st in strokes:
        for px, py in st.pts:
            ix, iy = int(round(px)), int(round(py))
            if 0 <= iy < g.shape[0] and 0 <= ix < g.shape[1]:
                kept_pts[iy, ix] = True
    for ci in range(1, n_cc):
        area = int(stats[ci, cv2.CC_STAT_AREA])
        if area < 3 or kept_pts[lbl == ci].any():
            continue
        cx, cy = cents[ci]
        wdt = float(np.clip(2.0 * math.sqrt(area / math.pi), 1.2, 12.0))
        dark = None
        if gray is not None:
            dark = np.array([float(np.clip((255.0 - float(gray[int(round(cy)), int(round(cx))])) / 255.0, 0.05, 1.0))])
        strokes.append(Stroke(pts=np.array([[cx, cy]]), widths=np.array([wdt]), darkness=dark))
    if not strokes:
        return None
    return HarvestGlyph(h=g.shape[0], w=g.shape[1], strokes=strokes,
                        ink_area=int(g.sum()), mask=g.astype(np.uint8),
                        gray=None if gray is None else gray.astype(np.uint8))


def _harvest_glyph_fidelity(gmask: np.ndarray, iters: int = 1, gray: np.ndarray | None = None) -> HarvestGlyph | None:
    """v8f harvest: merged strokes + asymmetric raycast radii + DT/offset correction."""
    g = (gmask > 0).astype(np.uint8)
    if g.sum() < 8:
        return None
    pad = 2
    gp = _zero_padded(g, pad)
    dt = cv2.distanceTransform(gp, cv2.DIST_L2, 5)
    dt_max = cv2.dilate(dt, np.ones((3, 3), np.float32))
    skel = cv2.ximgproc.thinning(gp * 255)
    lines = _merged_strokes(skel)
    if not lines:
        return None
    mask_f = gp.astype(np.float32)
    gp_gray = _zero_padded(gray.astype(np.float32), pad) if gray is not None and gray.shape[:2] == g.shape[:2] else None
    strokes: list[Stroke] = []
    for pts in lines:
        if len(pts) < 2:
            continue
        if len(pts) >= 5:
            sm = pts.copy()
            sm[1:-1] = (pts[:-2] + 2 * pts[1:-1] + pts[2:]) / 4.0
            pts = sm
        _, normals = _tangents_normals(pts)
        xs, ys = pts[:, 0], pts[:, 1]
        xi = np.clip(np.round(xs).astype(int), 0, gp.shape[1] - 1)
        yi = np.clip(np.round(ys).astype(int), 0, gp.shape[0] - 1)
        r0s = dt_max[yi, xi].astype(np.float64)
        max_rs = r0s * 2.2 + 3.0
        caps = r0s * 1.9 + 2.0
        left = np.minimum(_ray_extent_batch(mask_f, xs, ys, -normals[:, 0], -normals[:, 1], max_rs), caps)
        right = np.minimum(_ray_extent_batch(mask_f, xs, ys, normals[:, 0], normals[:, 1], max_rs), caps)
        left = np.clip(_smooth1d(left), 0.4, 40.0)
        right = np.clip(_smooth1d(right), 0.4, 40.0)
        darkness = (
            np.clip((255.0 - gp_gray[yi, xi].astype(np.float64)) / 255.0, 0.05, 1.0)
            if gp_gray is not None else None
        )
        strokes.append(Stroke(pts=pts, widths=left + right, left=left, right=right,
                              normals=normals, r0=r0s, darkness=darkness))
    if not strokes:
        return None
    glyph = HarvestGlyph(h=gp.shape[0], w=gp.shape[1], strokes=strokes,
                         ink_area=int(g.sum()), mask=gp.astype(np.uint8))
    dt_src = dt.astype(np.float32)
    for _ in range(iters):
        pred = _render_ellipse_native(glyph)
        dt_pred = cv2.distanceTransform(pred, cv2.DIST_L2, 5).astype(np.float32)
        pf = pred.astype(np.float32)
        for st in glyph.strokes:
            pts, normals = st.pts, st.normals
            offsets = (st.right - st.left) / 2.0
            cx = pts[:, 0] + normals[:, 0] * offsets
            cy = pts[:, 1] + normals[:, 1] * offsets
            err = _sample_batch(dt_src, cx, cy) - _sample_batch(dt_pred, cx, cy)
            st.left = np.clip(st.left + 0.9 * err, 0.3, 40.0)
            st.right = np.clip(st.right + 0.9 * err, 0.3, 40.0)
            max_rs = np.maximum(st.left, st.right) * 2.2 + 4.0
            sl = _ray_extent_batch(mask_f, cx, cy, -normals[:, 0], -normals[:, 1], max_rs)
            sr = _ray_extent_batch(mask_f, cx, cy, normals[:, 0], normals[:, 1], max_rs)
            pl = _ray_extent_batch(pf, cx, cy, -normals[:, 0], -normals[:, 1], max_rs)
            pr = _ray_extent_batch(pf, cx, cy, normals[:, 0], normals[:, 1], max_rs)
            doff = ((sr - sl) - (pr - pl)) / 2.0
            st.left = np.clip(_smooth1d(np.clip(st.left - doff, 0.3, 40.0)), 0.3, 40.0)
            st.right = np.clip(_smooth1d(np.clip(st.right + doff, 0.3, 40.0)), 0.3, 40.0)
            st.widths = st.left + st.right
    # translate back to unpadded glyph-box coordinates for rendering
    for st in glyph.strokes:
        st.pts = st.pts - pad
    glyph.h, glyph.w = g.shape[0], g.shape[1]
    glyph.mask = g.astype(np.uint8)
    return glyph


# ---------------------------------------------------------------------------
# Glyph rendering
# ---------------------------------------------------------------------------

def _pad_for(glyph: HarvestGlyph, scale: float) -> int:
    max_r = 0.0
    for st in glyph.strokes:
        if st.left is not None:
            max_r = max(max_r, float(max(st.left.max(), st.right.max())) * scale)
        else:
            max_r = max(max_r, float(np.max(st.widths)) * scale / 2.0)
    return int(np.ceil(max_r)) + 1


def _densify(pts, left, right, normals, spacing=1.0):
    out_p, out_l, out_r, out_n = [], [], [], []
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        dist = float(np.hypot(*(p1 - p0)))
        nsub = max(1, int(np.ceil(dist / spacing)))
        for k in range(nsub):
            u = k / nsub
            out_p.append(p0 + (p1 - p0) * u)
            out_l.append(left[i] + (left[i + 1] - left[i]) * u)
            out_r.append(right[i] + (right[i + 1] - right[i]) * u)
            nvec = normals[i] + (normals[i + 1] - normals[i]) * u
            nn = float(np.hypot(*nvec))
            out_n.append(nvec / nn if nn > 0 else normals[i])
    out_p.append(pts[-1]); out_l.append(left[-1]); out_r.append(right[-1]); out_n.append(normals[-1])
    return np.array(out_p), np.array(out_l), np.array(out_r), np.array(out_n)


def _render_ellipse(glyph: HarvestGlyph, target_h: int, ss: int = 2,
                    darkness: bool = False) -> tuple[np.ndarray, int]:
    """Ellipse-field render (fidelity lane). Returns (alpha, pad)."""
    scale = target_h / max(1, glyph.h)
    W0 = max(4, int(round(glyph.w * scale)))
    pad = _pad_for(glyph, scale)
    got = _hn.ellipse_alpha(glyph, target_h, ss, darkness, pad)
    if got is not None:
        return got
    W, H = W0 + 2 * pad, target_h + 2 * pad
    Hs, Ws = H * ss, W * ss
    idmap = -np.ones((Hs, Ws), np.int32)
    centers: list[tuple[float, float]] = []
    normals_l: list[tuple[float, float]] = []
    offs: list[float] = []
    aa: list[float] = []
    bb: list[float] = []
    dark: list[float] = []
    sid = 0
    for st in glyph.strokes:
        if st.left is None:
            continue
        pts, left, right, normals = _densify(st.pts, st.left, st.right, st.normals, spacing=1.0)
        if st.r0 is not None:
            r0d = np.interp(np.linspace(0, len(st.pts) - 1, len(pts)), np.arange(len(st.pts)), st.r0)
        else:
            r0d = (left + right) / 2.0
        darkd = None
        if st.darkness is not None:
            darkd = np.interp(np.linspace(0, len(st.pts) - 1, len(pts)),
                              np.arange(len(st.pts)), st.darkness)
        for j, ((x, y), l, r, (nx, ny), rr) in enumerate(zip(pts, left, right, normals, r0d)):
            cx = (x * scale + pad) * ss
            cy = (y * scale + pad) * ss
            xi = int(np.clip(round(cx), 0, Ws - 1))
            yi = int(np.clip(round(cy), 0, Hs - 1))
            if idmap[yi, xi] >= 0:
                continue
            idmap[yi, xi] = sid
            centers.append((cx, cy))
            normals_l.append((nx, ny))
            offs.append((r - l) / 2.0 * scale * ss)
            aa.append(max(0.8, (l + r) / 2.0 * scale * ss))
            bb.append(max(1.2, rr * 0.9 * scale * ss))
            dark.append(float(darkd[j]) if darkd is not None else 1.0)
            sid += 1
    if sid == 0:
        return np.zeros((H, W), np.uint8), pad
    centers = np.array(centers)
    normals_l = np.array(normals_l)
    offs = np.array(offs); aa = np.array(aa); bb = np.array(bb); dark = np.array(dark)
    seed = (idmap < 0).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(seed, cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    coords = np.argwhere(seed == 0)
    li = np.clip(labels.astype(np.int64) - 1, 0, len(coords) - 1)
    ids = idmap[coords[li, 0], coords[li, 1]]
    yy, xx = np.mgrid[0:Hs, 0:Ws]
    dx = xx - centers[ids, 0]
    dy = yy - centers[ids, 1]
    nx = normals_l[ids, 0]; ny = normals_l[ids, 1]
    u = dx * nx + dy * ny
    v = -dx * ny + dy * nx
    inside = (((u - offs[ids]) / aa[ids]) ** 2 + (v / bb[ids]) ** 2) <= 1.0
    if darkness:
        alpha = (inside * np.clip(dark[ids], 0.15, 1.0) * 255.0).astype(np.float32)
        small = cv2.resize(alpha, (W, H), interpolation=cv2.INTER_AREA)
        return np.clip(small, 0, 255).astype(np.uint8), pad
    small = cv2.resize(inside.astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA)
    return (small >= 0.45).astype(np.uint8) * 255, pad


def _render_ellipse_native(glyph: HarvestGlyph) -> np.ndarray:
    alpha, pad = _render_ellipse(glyph, glyph.h, ss=2)
    return (alpha[pad:pad + glyph.h, pad:pad + glyph.w] > 0).astype(np.uint8)


def render_glyph_alpha(glyph: HarvestGlyph, target_h: int, *, fidelity: bool = False,
                       ss: int = 3) -> tuple[np.ndarray, int]:
    """Render one glyph to alpha (padded). Returns (alpha, pad).

    Default lane: circle stamps, output-space radius ``max(0.6, w/2*scale-0.65)``.
    Fidelity lane: ellipse field + per-stamp darkness gray.
    """
    target_h = max(3, int(target_h))
    if fidelity:
        fg = glyph.fidelity_glyph()
        if fg is not glyph and any(st.left is not None for st in fg.strokes):
            return _render_ellipse(fg, target_h, ss=2, darkness=True)
        if any(st.left is not None for st in glyph.strokes):
            return _render_ellipse(glyph, target_h, ss=2, darkness=True)
    got = _hn.stamp_alpha(glyph, target_h, ss, ALPHA_FLOOR)
    if got is not None:
        return got
    scale = target_h / max(1, glyph.h)
    W0 = max(4, int(round(glyph.w * scale)))
    pad = _pad_for(glyph, scale)
    W, H = W0 + 2 * pad, target_h + 2 * pad
    canvas = np.zeros((H * ss, W * ss), np.uint8)
    circle = cv2.circle
    for st in glyph.strokes:
        ptl = ((st.pts * scale + pad) * ss).tolist()
        wl = (st.widths * scale).tolist()  # output-space widths (pre-ss)
        if len(ptl) == 1:
            r_out = max(RADIUS_MIN, wl[0] / 2.0 - RADIUS_SHRINK)
            circle(canvas, (int(round(ptl[0][0])), int(round(ptl[0][1]))),
                   max(1, int(round(r_out * ss))), 255, -1, cv2.LINE_AA)
            continue
        for i in range(len(ptl) - 1):
            x0, y0 = ptl[i]
            x1, y1 = ptl[i + 1]
            w0, w1 = wl[i], wl[i + 1]
            dist = math.hypot(x1 - x0, y1 - y0)
            nsub = max(1, int(dist / max(1.0, min(w0, w1) * ss * 0.35)))
            dx, dy, dw = x1 - x0, y1 - y0, w1 - w0
            inv = 1.0 / nsub
            for k in range(nsub + 1):
                u = k * inv
                r_out = max(RADIUS_MIN, (w0 + dw * u) / 2.0 - RADIUS_SHRINK)
                circle(canvas, (int(round(x0 + dx * u)), int(round(y0 + dy * u))),
                       max(1, int(round(r_out * ss))), 255, -1, cv2.LINE_AA)
    small = cv2.resize(canvas, (W, H), interpolation=cv2.INTER_AREA)
    alpha = small.copy()
    alpha[alpha < ALPHA_FLOOR] = 0
    return alpha, pad


def _glyph_box_alpha(glyph: HarvestGlyph, target_h: int, *, fidelity: bool = False) -> np.ndarray:
    """Alpha cropped to the glyph box (target_h x scaled width)."""
    alpha, pad = render_glyph_alpha(glyph, target_h, fidelity=fidelity)
    scale = target_h / max(1, glyph.h)
    W0 = max(4, int(round(glyph.w * scale)))
    return alpha[pad:pad + target_h, pad:pad + W0]

# ---------------------------------------------------------------------------
# Bank build + pick
# ---------------------------------------------------------------------------

def _word_targets(raw_bgr: np.ndarray, box: tuple[int, int, int, int], src_text: str):
    from app.render import glyph_crawler as gc
    from app.render.source_ink import source_ink

    reg = {"x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]}
    ink = source_ink(raw_bgr, {"region": reg})
    if ink is None:
        return []
    clean = gc.clean_ink_components(ink)
    if clean is None:
        return []
    return [(m, w) for m, w in gc.extract_crawl_words(clean, src_text) if len(w) >= 2]


# Bank admission guards (dig-5). Thresholds calibrated 2026-12-22 on the real
# WHA stress-4 chapter banks (11,320 glyphs admitted under the old rules):
# combined glyph/word guards reject ~3.5% of that tail. BB raw pages are no
# longer on the VM, so webtoon calibration is OPEN; constants stay at the
# extreme tail of the manga distribution. Synthetic BOOM classes: glow-dark
# word has 16 components for 4 chars and an ink=11 glyph (ink_rel 0.005);
# connected script is 1 component for 4 chars; outlined merged-ring glyphs
# reach 176-289 strokes (strokes/word_h 2.8-4.7) vs plain 42-65 (0.8-1.2)
# and healthy glow-white <=1.96. Forced splits alone are NOT rejected:
# 40% of WHA bank glyphs come from words with fewer components than chars.
_ADMIT_INK_REL_MIN = 0.01        # WHA p0.1=0.016; glow fragment 0.005
_ADMIT_FILL_MIN = 0.10           # WHA p0.1=0.132; glow fragment 0.026
_ADMIT_DOM_MIN = 0.5             # with >=3 components; WHA tail 1.4%
_ADMIT_DOM_MIN_COMPS = 3
_ADMIT_WIDTH_RATIO_MAX = 1.75    # glyph w / (word w / n_chars); WHA p99=1.67
_ADMIT_STROKES_PER_WH_MAX = 2.0  # WHA p99=1.65, p99.9=2.28; outlined 2.8-4.7


def _word_admission_reject(wmask: np.ndarray, n_chars: int) -> str | None:
    """Word-level provenance: fragmented (glow) or fully connected (script)."""
    n, _lbl, stats, _ = cv2.connectedComponentsWithStats((wmask > 0).astype(np.uint8), 8)
    comps = sum(1 for st in stats[1:] if st[cv2.CC_STAT_AREA] >= 3)
    if comps > 2 * n_chars + 2:
        return "fragmented_word"
    if comps == 1 and n_chars >= 3:
        return "connected_word"
    return None


def _glyph_admission_reject(gm: np.ndarray, hg: HarvestGlyph, wh: int,
                            word_w: int, n_chars: int) -> str | None:
    """Glyph-level ink-mass / component / width / stroke-density floors."""
    ink = int((gm > 0).sum())
    if ink < _ADMIT_INK_REL_MIN * wh * wh:
        return "ink_mass"
    if ink < _ADMIT_FILL_MIN * gm.shape[0] * gm.shape[1]:
        return "fill_ratio"
    n, _lbl, stats, _ = cv2.connectedComponentsWithStats((gm > 0).astype(np.uint8), 8)
    if n - 1 >= _ADMIT_DOM_MIN_COMPS and ink:
        dom = max(int(st[cv2.CC_STAT_AREA]) for st in stats[1:]) / ink
        if dom < _ADMIT_DOM_MIN:
            return "component_dominance"
    if gm.shape[1] > _ADMIT_WIDTH_RATIO_MAX * (word_w / max(1, n_chars)):
        return "width_outlier"
    if len(hg.strokes) > _ADMIT_STROKES_PER_WH_MAX * wh:
        return "stroke_density"
    return None


def _bank_add_object(bank: GlyphBank, raw_bgr: np.ndarray, obj: dict, *,
                     gray: np.ndarray | None = None) -> tuple[int, int]:
    src = (obj.get("source_read") or obj.get("ocr_text") or "").strip()
    if len(src) < 3:
        return 0, 0
    r = obj.get("region") or {}
    try:
        box = (int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"]))
    except (KeyError, TypeError, ValueError):
        return 0, 0
    # Profile evidence of outlined lettering: the ink mask is a hollow ring,
    # not a solid body, so its glyphs poison the bank (dig-5). Exposure is
    # small (census: stroke_color on 1.1% of BB speech objects, 0 WHA bank
    # glyphs), so the whole object is skipped rather than risk ring glyphs.
    profile = obj.get("ocr_color_profile") or {}
    if isinstance(profile, dict) and profile.get("stroke_color"):
        return 0, 0
    source_kind = str(obj.get("vision_kind") or obj.get("kind") or "").lower()
    if gray is None:
        gray = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY) if raw_bgr.ndim == 3 else raw_bgr
    n_words = n_seg = 0
    for wmask, word in _word_targets(raw_bgr, box, src):
        chars = [c for c in word if not c.isspace()]
        if not chars:
            continue
        n_words += 1
        if _word_admission_reject(wmask, len(chars)) is not None:
            continue
        glyphs = split_word_chars(wmask, len(chars))
        if not glyphs:
            continue
        n_seg += 1
        wh = wmask.shape[0]
        for ch, (gm, (gx1, gy1, gx2, gy2)) in zip(chars, glyphs):
            if is_punct_char(ch):
                continue  # punctuation routes to parametric fallback (user-directed)
            g_gray = gray[box[1]:box[3], box[0]:box[2]]
            gm_gray = None
            if g_gray.shape[:2] == wmask.shape[:2]:
                gm_gray = g_gray[gy1:gy2, gx1:gx2]
            hg = harvest_glyph(gm, gray=gm_gray)
            if not hg:
                continue
            rel_h, rel_w = (gy2 - gy1) / wh, (gx2 - gx1) / wh
            if not (0.2 <= rel_h <= 1.05 and 0.12 <= rel_w <= 1.35):
                continue
            if hg.h < 8 or hg.w < 3:
                continue
            if _glyph_admission_reject(gm, hg, wh, wmask.shape[1], len(chars)) is not None:
                continue
            bank.add(ch, BankEntry(glyph=hg, rel_h=rel_h, rel_y0=gy1 / wh, rel_w=rel_w,
                                   source_kind=source_kind, style_key="plain"))
    return n_words, n_seg


def build_page_bank(raw_bgr: np.ndarray, objects: list[dict]) -> GlyphBank:
    bank = GlyphBank()
    gray = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY) if raw_bgr.ndim == 3 else raw_bgr
    n_words = n_seg = 0
    for obj in objects:
        a, b = _bank_add_object(bank, raw_bgr, obj, gray=gray)
        n_words += a
        n_seg += b
    bank.set_meta({"scope": "page", "words": n_words, "segmented": n_seg})
    return bank


def build_chapter_bank(chapter_id: str, manifest: dict,
                       raw_loader: Callable[[int], np.ndarray | None]) -> GlyphBank:
    """Build the chapter glyph bank from Pass 1 transcriptions (page-cached reads)."""
    bank = GlyphBank()
    n_words = n_seg = 0
    for pi, page in enumerate(manifest.get("pages", [])):
        objs = page.get("text_objects", []) or []
        if not objs:
            continue
        raw = raw_loader(pi)
        if raw is None:
            continue
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw
        for obj in objs:
            a, b = _bank_add_object(bank, raw, obj, gray=gray)
            n_words += a
            n_seg += b
    bank.set_meta({"scope": "chapter", "chapter_id": chapter_id, "words": n_words,
                   "segmented": n_seg, "instances": bank.instance_count(),
                   "chars": len(bank.entries)})
    return bank


_BANK_CACHE: OrderedDict[str, tuple[tuple, GlyphBank | None]] = OrderedDict()
_BANK_CACHE_LOCK = threading.RLock()
_BANK_CACHE_MAX = 2


def get_chapter_bank_cached(chapter_id: str) -> GlyphBank | None:
    """Chapter bank from on-disk manifest + raw pages, cached in-process (max 2)."""
    cid = str(chapter_id or "").strip()
    if not cid:
        return None
    try:
        from app import config as app_config

        manifest_path = Path(app_config.PROCESSED_DIR) / cid / "manifest.json"
        if not manifest_path.is_file():
            return None
        st = manifest_path.stat()
        key = (st.st_mtime_ns, st.st_size)
        with _BANK_CACHE_LOCK:
            hit = _BANK_CACHE.get(cid)
            if hit is not None and hit[0] == key:
                _BANK_CACHE.move_to_end(cid)
                return hit[1]
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw_dir = Path(app_config.RAW_DIR) / cid

        def raw_loader(pi: int):
            try:
                orig = manifest["pages"][pi].get("original") or ""
                p = Path(orig)
                if not p.is_absolute():
                    p = raw_dir / orig
                return cv2.imread(str(p))
            except Exception:
                return None

        bank = build_chapter_bank(cid, manifest, raw_loader)
        cached_val: GlyphBank | None = bank if bank.instance_count() >= 40 else None
        with _BANK_CACHE_LOCK:
            _BANK_CACHE[cid] = (key, cached_val)
            _BANK_CACHE.move_to_end(cid)
            while len(_BANK_CACHE) > _BANK_CACHE_MAX:
                _BANK_CACHE.popitem(last=False)
        return cached_val
    except Exception:
        return None


_TMPL_CACHE: dict[str, np.ndarray | None] = {}
_TMPL_CACHE_LOCK = threading.Lock()


def _parametric_mask(ch: str) -> np.ndarray | None:
    with _TMPL_CACHE_LOCK:
        if ch in _TMPL_CACHE:
            return _TMPL_CACHE[ch]
    out = None
    try:
        from app.render.zero_font import _default_style, _render_word_probe_mask

        pm = _render_word_probe_mask(ch, _default_style(), height=28)
        if pm is not None and pm.any():
            out = pm.astype(np.uint8)
    except Exception:
        out = None
    with _TMPL_CACHE_LOCK:
        _TMPL_CACHE[ch] = out
    return out


def _identity_iou(mask: np.ndarray, tmpl: np.ndarray | None) -> float:
    """Glyph-identity IoU with aspect preserved (template centered on union canvas)."""
    if tmpl is None or mask is None or not mask.any():
        return 0.0
    th, tw = tmpl.shape[:2]
    mh, mw = mask.shape[:2]
    scale = mh / max(1, th)
    nw = max(1, int(round(tw * scale)))
    t = cv2.resize(tmpl, (nw, mh), interpolation=cv2.INTER_NEAREST)
    W = max(mw, nw)
    tc = np.zeros((mh, W), np.uint8)
    mc = np.zeros((mh, W), np.uint8)
    tc[:, (W - nw) // 2:(W - nw) // 2 + nw] = t
    mc[:, (W - mw) // 2:(W - mw) // 2 + mw] = mask
    inter = int((tc & mc).sum())
    union = int((tc | mc).sum())
    iou = inter / union if union else 0.0
    width_pen = 0.15 * abs(math.log(max(0.05, mw / max(1, mh)) / max(0.05, tw / max(1, th))))
    return iou - width_pen


def _norm_glyph_mask(mask: np.ndarray, size: int = _PICK_NORM_SIZE) -> np.ndarray:
    """Crop mask to ink bbox and resize to a square for shape comparison."""
    m = (mask > 0).astype(np.uint8)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return np.zeros((size, size), np.uint8)
    crop = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_NEAREST)


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return inter / union if union else 0.0


def _self_render_iou(e: BankEntry) -> float:
    """IoU of an entry's own render vs its source mask, padded to a common canvas."""
    return e.self_render_iou()


def _pick_entry(bank: GlyphBank, ch: str) -> BankEntry | None:
    lst = bank.entries.get(ch)
    if not lst:
        return None
    if ch in ("I", "i"):
        tmpl = _parametric_mask("I")
        best, best_score = None, -1.0
        for e in lst:
            if e.rel_w > 0.5 or e.rel_h < 0.55:
                continue
            mask = e.glyph.source_mask()
            ident = _identity_iou(mask, tmpl) if mask is not None else 0.0
            if ident < 0.30:
                continue
            score = ident * 0.7 + (1.0 - min(1.0, abs(e.rel_w - 0.26))) * 0.3
            if score > best_score:
                best, best_score = e, score
        return best
    rows: list[tuple[BankEntry, np.ndarray]] = []
    for e in lst:
        nm = e.norm_mask()
        if nm is not None:
            rows.append((e, nm))
    if not rows:
        cand_sorted = sorted(lst, key=lambda e: e.glyph.ink_area)
        return cand_sorted[len(cand_sorted) // 2]
    med = bank.letter_median(ch)
    flat = np.stack([nm.ravel() for _e, nm in rows]).astype(np.float64)
    med_f = med.ravel().astype(np.float64)
    inter = flat @ med_f
    sims = (inter / np.maximum(1.0, flat.sum(axis=1) + med_f.sum() - inter)).tolist()
    if max(sims) < _PICK_MED_SIM_FLOOR:
        return None
    # Cross-letter similarities for every row against every reference median
    # (support >= 2), as one batched IoU matrix: rows x references.
    refs = bank.reference_medians(ch)
    if refs:
        ref_flat = np.stack([om.ravel() for _oc, om in refs]).astype(np.float64)
        inter_o = flat @ ref_flat.T
        iou_o = inter_o / np.maximum(
            1.0, flat.sum(axis=1)[:, None] + ref_flat.sum(axis=1)[None, :] - inter_o)
        other_idx = np.argmax(iou_o, axis=1)
        other_sim = iou_o[np.arange(len(rows)), other_idx]
    else:
        other_idx = np.full(len(rows), -1)
        other_sim = np.full(len(rows), -1.0)
    # Letter gate: if a concentrated bloc of instances clearly matches one
    # other letter's median, the letter is majority-foreign (its own median
    # is poisoned, so consensus cannot be trusted) -> parametric fallback.
    if len(rows) >= _PICK_GATE_CONC_MIN_N and refs:
        votes: dict[int, int] = {}
        for i in range(len(rows)):
            if other_sim[i] - sims[i] > _PICK_GATE_VOTE_DELTA:
                votes[int(other_idx[i])] = votes.get(int(other_idx[i]), 0) + 1
        if votes and max(votes.values()) / len(rows) >= _PICK_GATE_CONC:
            return None
    med_w = float(np.median([e.rel_w for e, _nm in rows]))
    pens = [_PICK_WIDTH_PEN * abs(math.log(max(0.05, e.rel_w) / max(0.05, med_w)))
            for e, _nm in rows]
    consensus = sorted(range(len(rows)), key=lambda i: -(sims[i] * 0.7 - pens[i]))
    top = consensus[:_PICK_TOP_K]
    scored = sorted(top, key=lambda i: -(sims[i] * 0.7 + _self_render_iou(rows[i][0]) * 0.3 - pens[i]))
    # Candidate gate: walk candidates in pick order (top-K by final score,
    # then the rest by consensus) and take the first that is not a clearly
    # better match to another letter's median. At n<=2 the own median is
    # degenerate (self/union), so acceptance uses the absolute other-sim bar.
    order = scored + [i for i in consensus if i not in set(scored)]
    for i in order:
        e = rows[i][0]
        other = float(other_sim[i])
        if other < 0:
            return e
        if sims[i] - other < _PICK_GATE_MARGIN:
            continue
        if len(rows) <= _PICK_GATE_SMALL_N and other >= _PICK_GATE_OTHER_SIM:
            continue
        return e
    return None


# ---------------------------------------------------------------------------
# VI composition (marks v2) + line rendering
# ---------------------------------------------------------------------------

_SHAPE_MARKS = {"circ", "breve", "horn"}
_TONE_MARKS = {"acute", "grave", "tilde", "hook"}


def _ink_bbox(alpha: np.ndarray):
    ys, xs = np.nonzero(alpha > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _stroke_alpha(strokes: list[tuple[list, float]], H: int, W: int, ss: int = 3) -> np.ndarray:
    got = _hn.stroke_alpha(strokes, H, W, ss, ALPHA_FLOOR)
    if got is not None:
        return got
    canvas = np.zeros((H * ss, W * ss), np.uint8)
    for pts, width in strokes:
        pts_arr = np.array(pts, dtype=np.float64) * ss
        wdt = max(1.0, float(width) * ss)
        for i in range(len(pts_arr) - 1):
            p0, p1 = pts_arr[i], pts_arr[i + 1]
            dist = float(np.hypot(*(p1 - p0)))
            nsub = max(1, int(dist / max(1.0, wdt * 0.35)))
            for k in range(nsub + 1):
                u = k / nsub
                cx, cy = p0 + (p1 - p0) * u
                cv2.circle(canvas, (int(round(cx)), int(round(cy))),
                           max(1, int(round(wdt / 2))), 255, -1, cv2.LINE_AA)
    small = cv2.resize(canvas, (W, H), interpolation=cv2.INTER_AREA)
    small[small < ALPHA_FLOOR] = 0
    return small


def _synth_i_alpha(bank: GlyphBank, cap_h: float) -> np.ndarray:
    stem_w = None
    for ch in ("H", "E", "L", "T", "F"):
        e = bank.pick(ch)
        if e is None:
            continue
        ws = np.concatenate([s.widths for s in e.glyph.strokes])
        stem_w = float(np.median(ws)) * (cap_h * e.rel_h / max(1, e.glyph.h))
        break
    if stem_w is None:
        stem_w = cap_h * 0.16
    stem_w = float(np.clip(stem_w, cap_h * 0.08, cap_h * 0.30))
    w = max(4, int(round(stem_w * 1.6)))
    cx = w / 2.0
    return _stroke_alpha([([(cx, cap_h * 0.06), (cx, cap_h * 0.94)], stem_w)],
                         int(round(cap_h)), w)


def _render_entry_alpha(entry: BankEntry, cap_h: float, *, fidelity: bool) -> tuple[np.ndarray, int]:
    """Entry glyph alpha on a cap_h-tall canvas + left pad (glyph box at x=pad)."""
    gh = max(3, int(round(entry.rel_h * cap_h)))
    alpha, pad = render_glyph_alpha(entry.glyph, gh, fidelity=fidelity)
    oy = int(round(entry.rel_y0 * cap_h)) - pad
    H = int(round(cap_h))
    canvas = np.zeros((H, alpha.shape[1]), np.uint8)
    y0d, y0s = max(0, oy), max(0, -oy)
    hh = min(H - y0d, alpha.shape[0] - y0s)
    if hh > 0:
        canvas[y0d:y0d + hh, :] = alpha[y0s:y0s + hh, :]
    return canvas, pad


def _char_alpha(bank: GlyphBank, ch: str, cap_h: float, *,
                fidelity: bool) -> tuple[np.ndarray | None, float, int]:
    """Alpha for one VI char (base + v2 marks), advance px, and left pad.

    Canvas height = HEAD + cap_h + FOOT so stacked marks/dots are not clipped;
    the cap box starts at y=HEAD and the glyph box at x=pad. Advance is the
    glyph's own advance (entry rel_w * cap_h), not the canvas width.
    """
    from app.render.zero_font import decompose_vi_char

    HEAD = int(round(cap_h * _HEAD_RATIO))
    FOOT = int(round(cap_h * _FOOT_RATIO))
    H = HEAD + int(round(cap_h)) + FOOT
    if is_punct_char(ch):
        return None, float(cap_h * 0.5), 0
    base, _is_lo, marks = decompose_vi_char(ch)
    entry, how = bank.entry_for(ch)
    if entry is None and how == "synth_i":
        im = _synth_i_alpha(bank, cap_h)
        full = np.zeros((H, im.shape[1]), np.uint8)
        full[HEAD:HEAD + im.shape[0], :] = im
        return full, float(im.shape[1]), 0
    if entry is None:
        return None, float(cap_h * 0.5), 0
    canvas, pad = _render_entry_alpha(entry, cap_h, fidelity=fidelity)
    extra_r = int(cap_h * 0.30) if "horn" in marks else 0
    full = np.zeros((H, canvas.shape[1] + extra_r), np.uint8)
    full[HEAD:HEAD + canvas.shape[0], :canvas.shape[1]] = canvas
    adv = float(entry.advance_rel() * cap_h)
    if not marks:
        return full, adv, pad
    bb = _ink_bbox(full)
    if bb is None:
        return full, adv, pad
    x1, y1, x2, y2 = bb
    bw = x2 - x1
    cap = y2 - y1
    cx = (x1 + x2) / 2.0
    ws = np.concatenate([s.widths for s in entry.glyph.strokes])
    wmed = float(np.median(ws)) * (cap_h * entry.rel_h / max(1, entry.glyph.h))
    wmed = float(np.clip(wmed, cap_h * 0.07, cap_h * 0.30))
    base_w = max(2.0 * RADIUS_MIN, wmed - 2.0 * RADIUS_SHRINK)
    clear = max(_MARK_GAP, 0.28 * base_w)

    def _ink_width(rel: float) -> float:
        return max(1.0, rel * base_w)

    shapes = [m for m in marks if m in _SHAPE_MARKS]
    tones = [m for m in marks if m in _TONE_MARKS]
    top_ink = float(y1)
    vertical_shape = any(m in ("circ", "breve") for m in shapes)
    if vertical_shape:
        shape_w = _ink_width(0.92)
        stacked = len(tones) > 0
        mh = cap * (0.20 if stacked else 0.26)
        mw = bw * (0.58 if stacked else 0.66)
        yb = top_ink - clear - shape_w / 2.0
        yt = yb - mh
        if "circ" in shapes:
            pts = [(cx - mw / 2, yb), (cx, yt), (cx + mw / 2, yb)]
        else:
            pts = [(cx - mw / 2, yt), (cx - mw * 0.18, yb), (cx + mw * 0.18, yb), (cx + mw / 2, yt)]
        full = np.maximum(full, _stroke_alpha([(pts, shape_w)], H, full.shape[1]))
        top_ink = yt - shape_w / 2.0
    for tm in tones:
        stacked = vertical_shape
        tone_w = _ink_width(0.80 if stacked else 0.92)
        mh = cap * (0.19 if stacked else 0.24)
        mw = bw * (0.50 if stacked else 0.56)
        yb = top_ink - clear - tone_w / 2.0
        yt = yb - mh
        if tm == "acute":
            pts = [(cx - mw * 0.30, yb), (cx + mw * 0.28, yt)]
        elif tm == "grave":
            pts = [(cx - mw * 0.28, yt), (cx + mw * 0.30, yb)]
        elif tm == "tilde":
            pts = [(cx - mw / 2, yb - mh * 0.35), (cx - mw * 0.15, yt),
                   (cx + mw * 0.15, yb), (cx + mw / 2, yt + mh * 0.35)]
        else:  # default hook accent
            pts = [(cx - mw * 0.16, yt + mh * 0.20), (cx + mw * 0.14, yt),
                   (cx + mw * 0.20, yt + mh * 0.45), (cx - mw * 0.04, yb)]
        full = np.maximum(full, _stroke_alpha([(pts, tone_w)], H, full.shape[1]))
        top_ink = yt - tone_w / 2.0
    if "horn" in shapes:
        horn_w = _ink_width(0.90)
        y0 = y1 + cap * 0.16
        pts = [(x2 - max(base_w * 0.25, 1.0), y0 + cap * 0.10),
               (x2 + bw * 0.16, y0 - cap * 0.10),
               (x2 + bw * 0.24, y0 + cap * 0.16)]
        full = np.maximum(full, _stroke_alpha([(pts, horn_w)], H, full.shape[1]))
    if "bar" in marks:
        bar_w = _ink_width(0.95)
        yb = y1 + cap * 0.50
        if base == "d":
            pts = [(x1 + bw * 0.18, yb), (x2 + bw * 0.02, yb)]
        else:
            pts = [(x1 - bw * 0.06, yb), (x1 + bw * 0.62, yb)]
        full = np.maximum(full, _stroke_alpha([(pts, bar_w)], H, full.shape[1]))
    if "dot" in marks:
        dot_w = _ink_width(0.92)
        dot_r = dot_w / 2.0
        seg = max(0.1, dot_r * 0.12)
        cy = y2 + clear + dot_r + seg
        pts = [(cx, cy - seg), (cx, cy + seg)]
        full = np.maximum(full, _stroke_alpha([(pts, dot_w)], H, full.shape[1]))
    return full, adv, pad


def vi_coverage(bank: GlyphBank, text: str) -> float:
    """Share of VI glyphs renderable from the bank (exact/base/case-fold/synth-I).

    Punctuation counts as covered: it renders via the parametric fallback by
    design (user-directed), so it must not block the harvest winner pick.
    """
    total = 0
    covered = 0
    for ch in str(text or ""):
        if ch.isspace():
            continue
        total += 1
        _entry, how = bank.entry_for(ch)
        if how in ("exact", "base", "synth_i", "punct"):
            covered += 1
    return covered / total if total else 0.0


def _effective_text(bank: GlyphBank, text: str) -> str:
    """All-caps sources render VI uppercase (lowercase bank entries are fragments)."""
    if bank.all_caps:
        return str(text or "").upper()
    return str(text or "")


def _parametric_probe_char(ch: str, cap_h: float, head: int, total_h: int):
    """Parametric punctuation glyph on the harvest canvas (probe path, no face)."""
    try:
        from app.render.zero_font import _default_style, _render_word_probe_mask

        pm = _render_word_probe_mask(ch, _default_style(), height=max(4, int(round(cap_h))))
        if pm is None or not pm.any():
            return None, float(cap_h * 0.5), 0
        canvas = np.zeros((total_h, pm.shape[1]), np.uint8)
        oy = head + int(round(cap_h)) - pm.shape[0]
        y0d, y0s = max(0, oy), max(0, -oy)
        hh = min(total_h - y0d, pm.shape[0] - y0s)
        if hh > 0:
            canvas[y0d:y0d + hh, :] = (pm[y0s:y0s + hh, :] > 0).astype(np.uint8) * 255
        return canvas, float(pm.shape[1]), 0
    except Exception:
        return None, float(cap_h * 0.5), 0


def _line_alpha(bank: GlyphBank, text: str, cap_h: float, *, fidelity: bool,
                fallback_face: "HarvestFontFace | None" = None) -> tuple[np.ndarray | None, float, int]:
    """Render one line to alpha; returns (alpha, advance_width_px, left_margin).

    Canvas: HEAD headroom above the cap box (marks), FOOT below (dots/descenders).
    Cap box top is at y=HEAD; pen x=0 sits at canvas x=left_margin. Missing-base
    chars fall back to the parametric face glyph when a fallback face is supplied.
    """
    text = _effective_text(bank, text)
    HEAD = int(round(cap_h * _HEAD_RATIO))
    FOOT = int(round(cap_h * _FOOT_RATIO))
    H = HEAD + int(round(cap_h)) + FOOT
    sp = 0.16 * 0.66 * cap_h
    margin = int(round(cap_h * 0.5)) + 2
    placements: list[tuple[np.ndarray, int, int]] = []  # alpha, x_offset (canvas), y_offset
    pen = 0.0
    for idx, ch in enumerate(text):
        if idx > 0:
            pen += sp
        if ch == " ":
            pen += max(2.0, cap_h * 0.33)
            continue
        alpha, adv, pad = _char_alpha(bank, ch, cap_h, fidelity=fidelity)
        if alpha is None and fallback_face is not None:
            alpha, adv, pad = fallback_face._parametric_char_alpha(ch, HEAD, H)
        if alpha is None and is_punct_char(ch):
            alpha, adv, pad = _parametric_probe_char(ch, cap_h, HEAD, H)
        if alpha is None:
            pen += max(2.0, cap_h * 0.5)
            continue
        placements.append((alpha, margin + int(round(pen)) - pad, 0))
        pen += adv
    if not placements:
        return None, 0.0, margin
    W = margin + int(round(pen)) + margin + int(round(cap_h * 0.4))
    canvas = np.zeros((H, W), np.uint8)
    for alpha, x0, y0 in placements:
        x0d, x0s = max(0, x0), max(0, -x0)
        ww = min(W - x0d, alpha.shape[1] - x0s)
        hh = min(H - y0, alpha.shape[0])
        if ww > 0 and hh > 0:
            canvas[y0:y0 + hh, x0d:x0d + ww] = np.maximum(
                canvas[y0:y0 + hh, x0d:x0d + ww], alpha[:hh, x0s:x0s + ww])
    return canvas, float(pen), margin


def harvest_word_probe_mask(bank: GlyphBank, word: str, height: int = 28,
                            *, fidelity: bool = False) -> np.ndarray | None:
    """Binary word mask from the bank at probe height (winner-pick yardstick)."""
    clean_w = "".join(c for c in str(word or "") if not c.isspace())
    if not clean_w:
        return None
    alpha, _adv, _margin = _line_alpha(bank, clean_w, float(height), fidelity=fidelity)
    if alpha is None:
        return None
    bb = _ink_bbox(alpha)
    if bb is None:
        return None
    x1, y1, x2, y2 = bb
    return (alpha[y1:y2, x1:x2] > 0).astype(np.uint8)


def decide_harvest(raw_bgr: np.ndarray, box: tuple[int, int, int, int],
                   source_text: str, translation: str, dna: dict[str, Any],
                   bank: GlyphBank | None, *, kind: str = "") -> dict[str, Any]:
    """Per-box winner pick: harvest vs parametric by _score_word_fit + VI coverage."""
    out: dict[str, Any] = {"use": False, "s_param": None, "s_harv": None, "coverage": 0.0}
    if bank is None or raw_bgr is None:
        return out
    if is_punct_only(translation):
        out["reason"] = "punct_only_parametric"
        return out
    try:
        from app.render import glyph_crawler as gc
        from app.render.zero_font import _render_word_probe_mask, _score_word_fit, supports_zero_font_text

        src = str(source_text or "").strip()
        if len(src) < 3 or not supports_zero_font_text(src):
            return out
        coverage = vi_coverage(bank, translation)
        out["coverage"] = round(coverage, 4)
        if coverage < COVERAGE_MIN:
            return out
        pairs = [(m, w) for m, w in _word_targets(raw_bgr, box, src)
                 if supports_zero_font_text(w) and len(w) >= 2][:2]
        if not pairs:
            return out
        fidelity = str(kind or "").lower() in FIDELITY_KINDS
        ch = gc.CRAWL_HEIGHT
        sp_list, sh_list = [], []
        for wmask, word in pairs:
            rh, rw = wmask.shape[:2]
            nw = max(6, min(260, int(round(rw * (ch / max(1.0, float(rh)))))))
            rn = gc.resize_binary(wmask, nw, ch)
            if rn.sum() < 12:
                continue
            pad = 6
            p_rn = np.pad(rn, ((pad, pad), (pad, pad)), mode="constant")
            dt = cv2.distanceTransform(1 - p_rn, cv2.DIST_L2, 3)
            dil = cv2.dilate(p_rn, np.ones((3, 3), np.uint8))
            sp_list.append(_score_word_fit(p_rn, dt, dil, _render_word_probe_mask(word, dna, height=ch)))
            hm = harvest_word_probe_mask(bank, word, height=ch, fidelity=fidelity)
            sh_list.append(_score_word_fit(p_rn, dt, dil, hm))
        if not sp_list or not sh_list:
            return out
        s_param = float(np.mean(sp_list))
        s_harv = float(np.mean(sh_list))
        out["s_param"] = round(s_param, 4)
        out["s_harv"] = round(s_harv, 4)
        out["use"] = bool(s_harv > s_param + WINNER_MARGIN)
        return out
    except Exception:
        return out

# ---------------------------------------------------------------------------
# Face (ZeroFontFace-compatible) + context
# ---------------------------------------------------------------------------

@dataclass
class HarvestContext:
    bank: GlyphBank
    fidelity: bool = False


_ACTIVE_HARVEST: ContextVar[HarvestContext | None] = ContextVar("active_harvest", default=None)


@contextmanager
def harvest_style_context(ctx: HarvestContext | None):
    if ctx is None:
        yield
        return
    token = _ACTIVE_HARVEST.set(ctx)
    try:
        yield
    finally:
        _ACTIVE_HARVEST.reset(token)


def get_active_harvest() -> HarvestContext | None:
    return _ACTIVE_HARVEST.get()


def _make_harvest_face_class():
    from app.render.zero_font import ZeroFontFace, _CAP_TOP_RATIO, _default_style

    class HarvestFontFace(ZeroFontFace):
        """Harvested-stroke face with the ZeroFontFace Pillow contract.

        _render_cached returns (tight_alpha, bbox) in 'la' anchor coordinates
        exactly like ZeroFontFace, and getlength/getbbox derive from the same
        bank line render, so composition and sizing are unchanged.
        """

        def __init__(self, size: int, bank: GlyphBank, *, dna: dict[str, Any] | None = None,
                     fidelity: bool = False):
            super().__init__(size, style_dna=dna or _default_style())
            self.bank = bank
            self.fidelity = fidelity
            self._line_cache: dict[str, tuple[np.ndarray | None, float, int]] = {}
            self._line_lock = threading.Lock()

        def getname(self):  # type: ignore[override]
            return ("HarvestFont", "Regular")

        def _line(self, text: str) -> tuple[np.ndarray | None, float, int]:
            key = str(text or "")
            with self._line_lock:
                hit = self._line_cache.get(key)
            if hit is None:
                hit = _line_alpha(self.bank, key, self._cap_h,
                                   fidelity=self.fidelity, fallback_face=self)
                with self._line_lock:
                    self._line_cache[key] = hit
            return hit

        def getlength(self, text, *args, **kwargs):  # type: ignore[override]
            s = str(text or "")
            if "\n" in s:
                raise ValueError("can't measure length of multiline text")
            if not s:
                return 0.0
            _alpha, adv, _margin = self._line(s)
            return float(adv)

        def _parametric_char_alpha(self, ch: str, head: int, total_h: int):
            """Parametric single-char alpha on the harvest canvas (glyph fallback)."""
            try:
                tight, (bx0, by0, bx1, by1) = super()._render_cached(ch)
                cap_top = int(round(self.size * _CAP_TOP_RATIO))
                canvas = np.zeros((total_h, max(1, bx1 - bx0)), np.uint8)
                oy = (by0 - cap_top) + head
                y0d, y0s = max(0, oy), max(0, -oy)
                hh = min(total_h - y0d, tight.shape[0] - y0s)
                if hh > 0:
                    canvas[y0d:y0d + hh, :] = tight[y0s:y0s + hh, :]
                return canvas, float(super().getlength(ch)), -int(bx0)
            except Exception:
                return None, 0.0, 0

        def _render_cached(self, text: str, stroke_width: int = 0):  # type: ignore[override]
            s = str(text or "")
            alpha, _adv, margin = self._line(s)
            if alpha is None or not alpha.any():
                return super()._render_cached(s, int(stroke_width or 0))
            sw = max(0, int(stroke_width or 0))
            if sw > 0:
                k = 2 * sw + 1
                alpha = cv2.dilate(alpha, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            ys, xs = np.nonzero(alpha > 12)
            if len(xs) == 0:
                return super()._render_cached(s, int(stroke_width or 0))
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            tight = np.ascontiguousarray(alpha[y0:y1, x0:x1])
            head = int(round(self._cap_h * _HEAD_RATIO))
            cap_top = int(round(self.size * _CAP_TOP_RATIO))
            bbox = (x0 - margin, y0 + (cap_top - head), x1 - margin, y1 + (cap_top - head))
            return tight, bbox

        def getbbox(self, text, *args, **kwargs):  # type: ignore[override]
            # Match ZeroFontFace's bbox convention: ink extents padded by the
            # stroke radius (sizing code derives cap-height ratio from the
            # "H" bbox height; a tight-ink bbox would inflate font size).
            from app.render.zero_font import _stroke_radius

            s = str(text or "")
            stroke_width = int(kwargs.get("stroke_width") or 0)
            anchor = kwargs.get("anchor")
            lines = s.split("\n") if "\n" in s else [s]
            if not s.strip():
                w_est = max(0, int(round(self.getlength(lines[0]))))
                dx, dy = self._anchor_offset(anchor, float(w_est))
                return (dx, dy, w_est + dx, dy)
            rad = _stroke_radius(self._cap_h, self._dna, min_rad=0.85)
            slant_pad = abs(float(self._dna.get("slant", 0.0))) * self._cap_h * 0.5
            pad = int(math.ceil(rad + slant_pad + stroke_width))
            ascent, descent = self.getmetrics()
            line_step = ascent + descent
            x0 = y0 = None
            x1 = y1 = None
            w_est = 0.0
            for li, ln in enumerate(lines):
                _tight, (lx0, ly0, lx1, ly1) = self._render_cached(ln, stroke_width)
                ly0 += li * line_step
                ly1 += li * line_step
                x0 = lx0 if x0 is None else min(x0, lx0)
                y0 = ly0 if y0 is None else min(y0, ly0)
                x1 = lx1 if x1 is None else max(x1, lx1)
                y1 = ly1 if y1 is None else max(y1, ly1)
                w_est = max(w_est, self.getlength(ln))
            x0 = min(int(x0), 0) - pad
            x1 = max(int(x1), int(math.ceil(w_est))) + pad
            # Vertical extents follow the parametric convention: the cap box
            # (cap_top .. cap_top+cap_h) is the floor; marks/dots expand it.
            from app.render.zero_font import _CAP_TOP_RATIO

            cap_top = int(round(self.size * _CAP_TOP_RATIO))
            y0 = min(int(y0), cap_top) - pad
            y1 = max(int(y1), cap_top + int(round(self._cap_h))) + pad
            dx, dy = self._anchor_offset(anchor, float(w_est))
            return (x0 + dx, y0 + dy, x1 + dx, y1 + dy)

    return HarvestFontFace


_HarvestFontFace = None
_HARVEST_CLASS_LOCK = threading.Lock()


def __getattr__(name: str):  # lazy class creation to avoid import cycles
    global _HarvestFontFace
    if name == "HarvestFontFace":
        if _HarvestFontFace is None:
            with _HARVEST_CLASS_LOCK:
                if _HarvestFontFace is None:
                    _HarvestFontFace = _make_harvest_face_class()
        return _HarvestFontFace
    raise AttributeError(name)


def get_harvest_face(size: int, ctx: HarvestContext, dna: dict[str, Any] | None = None):
    """Cached HarvestFontFace scoped to ctx.bank (thread-safe, GC-friendly)."""
    try:
        from app.render.zero_font import _dna_key

        key = (int(size), bool(ctx.fidelity), _dna_key(dna))
    except Exception:
        key = (int(size), bool(ctx.fidelity), "")
    bank = ctx.bank
    hit = bank.get_cached_face(key)
    if hit is not None:
        return hit
    face = __getattr__("HarvestFontFace")(int(size), bank, dna=dna, fidelity=ctx.fidelity)
    bank.put_cached_face(key, face)
    return face
