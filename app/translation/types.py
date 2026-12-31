"""Canonical data types, L0 deduplication, and text predicates for translation."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import re
from typing import Any

import cv2
import numpy as np

from app.bubble_evidence import derive_container_hint, has_bubble_evidence

WATERFALL_CHECKPOINT_VERSION = 2
WATERFALL_PROMPT_VERSION = "2026-12-12-forensic-2"

_PLACEHOLDER_TRANSLATIONS: frozenset[str] = frozenset({
    "translation", "<translation>", "translated text", "<translated text>",
    "bản dịch", "<bản dịch>", "text", "<text>", "vi", "<vi>",
})

VALID_L1_KINDS: frozenset[str] = frozenset({
    "speech", "thought", "shout", "narration", "ui", "title", "sfx", "skip",
})
KIND_TO_TYPOGRAPHY_ROLE: dict[str, str] = {
    "speech": "dialogue",
    "thought": "thought",
    "shout": "shout",
    "narration": "narration",
    "ui": "system_ui",
    "title": "title",
    "sfx": "sfx",
    "skip": "sfx",
}

_PURE_NUMBER_RE = re.compile(r"^[\d\s.,:%/\-+]+$")
_URL_ONLY_RE = re.compile(r"(?:https?://\S+|discord\.gg/\S+)", re.I)
_LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")

def normalize_speaker_pair(value: Any) -> str:
    """Normalize 'Speaker -> Listener' keys for resilient address_matrix lookup."""
    s = " ".join(str(value or "").strip().lower().split())
    return re.sub(r"\s*(?:->|→|=>)\s*", " -> ", s)



def is_verbatim_non_translatable(raw_text: str) -> bool:
    """True for pure numbers or standalone URLs/Discord links that never need LLM translation."""
    s = " ".join(str(raw_text or "").split())
    if not s:
        return False
    if _PURE_NUMBER_RE.match(s) and re.search(r"\d", s):
        return True
    if _URL_ONLY_RE.search(s):
        rest_words = [w.upper() for w in _LATIN_WORD_RE.findall(_URL_ONLY_RE.sub("", s))]
        if all(w in {"DISCORD", "HTTP", "HTTPS"} for w in rest_words):
            return True
    return False



def compute_layout_char_budget(
    region: dict[str, Any] | None,
    *,
    bubble_mask: dict[str, Any] | None = None,
    source_cap_px: float | int | None = None,
    container_hint: str = "box",
) -> int | None:
    """Estimate conservative max Vietnamese characters that fit inside a text region at readable size."""
    if not isinstance(region, dict):
        return None
    try:
        x1, y1 = int(region.get("x1", 0)), int(region.get("y1", 0))
        x2, y2 = int(region.get("x2", 0)), int(region.get("y2", 0))
    except (TypeError, ValueError):
        return None
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    usable_w = float(w) * (0.76 if container_hint in ("bubble", "spiky") else 0.86)
    usable_h = float(h) * (0.78 if container_hint in ("bubble", "spiky") else 0.88)
    if isinstance(bubble_mask, dict) and isinstance(bubble_mask.get("rows"), list) and bubble_mask["rows"]:
        widths: list[int] = []
        for row in bubble_mask["rows"]:
            if isinstance(row, list) and row:
                row_span = sum(max(0, int(seg[1]) - int(seg[0])) for seg in row if isinstance(seg, (list, tuple)) and len(seg) >= 2)
                if row_span > 0:
                    widths.append(row_span)
        if widths:
            avg_span = sum(widths) / len(widths)
            if avg_span > 0:
                usable_w = min(usable_w, avg_span * 0.84)
    # Derive target font size directly from Kiuyha box geometry rather than
    # noisy connected-component source_cap_px measurements.
    cap = max(14.0, min(28.0, min(w, h) * 0.22))
    lines = max(1, int(usable_h / (cap * 1.45)))
    chars_per_line = max(4, int(usable_w / (cap * 0.56)))
    return max(6, lines * chars_per_line)



def effective_char_budget(char_budget: int | None, raw_text: str) -> int:
    """Floor a layout budget at 90% of source length, capped at 2.5x capacity."""
    budget = int(char_budget or 60)
    src_len = len(str(raw_text or "").strip())
    src_floor = int(math.ceil(src_len * 0.9))
    max_cap = max(budget, int(math.ceil(budget * 2.5)))
    return max(budget, min(src_floor, max_cap))



@dataclass
class WaterfallItem:
    seq: int
    page_index: int
    obj_id: str
    region: dict[str, int]
    sig: str
    verified_balloon: bool = False
    container_hint: str = "box"
    ocr_text: str = ""
    char_budget: int | None = None
    raw_text: str = ""
    kind: str = "skip"
    spk: str = "?"
    to: str = "?"
    tone: str = ""
    cue: str = ""
    conf: str = "high"
    vi_before_qa: str = ""
    vi_text: str = ""
    qa_reason: str = ""
    l1_done: bool = False



@dataclass
class WaterfallResult:
    setting: str
    director: dict[str, Any]
    peek_pages: list[int]
    items: list[WaterfallItem]
    applied_fixes: dict[str, dict[str, str]]
    dropped_by_page: dict[int, list[str]]
    stage_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    prompt_cache: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    # Per-seq route provenance: {"<seq>": {"vision": {...}, "text": {...}}}
    # naming the provider/model that actually read and translated the line.
    route_provenance: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Stage errors are blockers, not footnotes: a job whose translate stage
    # errored must not report plain "completed". Callers merge this into
    # their blocker accounting (same content as errors today).
    blockers: list[str] = field(default_factory=list)
    # Resolved genre key (e.g. "murim", "hunter-gate", "manga") so chapter_flow
    # persists the real classified genre instead of falling back to generic-webtoon.
    genre: str = ""



def page_image_digest(image: Any) -> str:
    """Cheap sampled digest of a page image for checkpoint invalidation."""
    if image is None:
        return "no-image"
    try:
        arr = np.asarray(image)
        sample = arr[::8, ::8] if arr.ndim >= 2 else arr[::64]
        digest = hashlib.sha256()
        digest.update(f"{arr.shape}|{arr.dtype}|".encode("utf-8"))
        digest.update(np.ascontiguousarray(sample).tobytes())
        return digest.hexdigest()
    except Exception:
        return f"unhashable:{type(image).__name__}"



def is_placeholder_translation(value: Any) -> bool:
    """True for echoed format placeholders, which count as missing."""
    if not isinstance(value, str):
        return True
    text = value.strip()
    if not text:
        return True
    if text.lower() in _PLACEHOLDER_TRANSLATIONS:
        return True
    m = re.fullmatch(r"<([^<>]*)>|\{([^{}]*)\}", text)
    if m:
        inner = (m.group(1) if m.group(1) is not None else (m.group(2) or "")).strip().lower()
        return (
            not inner
            or inner in _PLACEHOLDER_TRANSLATIONS
            or inner in {"...", "…", "text", "vi", "tr", "translated_text", "bản dịch", "dịch", "nội dung", "placeholder"}
        )
    return False



def region_signature(reg: dict[str, Any]) -> str:
    return f"{int(reg['x1'])},{int(reg['y1'])},{int(reg['x2'])},{int(reg['y2'])}"



def overlap_share(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(area_a, area_b)



def dedup_chapter_items(
    pages: list[dict[str, Any]],
    indices: list[int],
    *,
    seam_mirrors_by_page: dict[int, set[str]] | None = None,
    reading_order: str | None = None,
) -> tuple[list[WaterfallItem], dict[int, list[str]], dict[str, int]]:
    """Phase 0 (L0): Local CV + stitch_core + in-page IoU deduplication (0 AI tokens)."""
    items: list[WaterfallItem] = []
    dropped_by_page: dict[int, list[str]] = {}
    stats = {"raw_objects": 0, "core_dropped": 0, "iou_dropped": 0, "speck_dropped": 0}
    mirrors_map = seam_mirrors_by_page or {}

    for pi in indices:
        if pi < 0 or pi >= len(pages):
            continue
        page = pages[pi]
        if not isinstance(page, dict) or page.get("skipped") or not page.get("original"):
            continue
        sc = page.get("stitch_core") if isinstance(page.get("stitch_core"), dict) else {}
        pg_h = int(page.get("height") or 0)
        core_y1 = int(sc["core_y1"]) if sc.get("core_y1") is not None else 0
        core_y2 = int(sc["core_y2"]) if sc.get("core_y2") is not None else (pg_h or 10**9)
        mirrors = mirrors_map.get(pi) or set()

        raw_objs = [
            o for o in (page.get("text_objects") or [])
            if isinstance(o, dict) and o.get("id") and isinstance(o.get("region"), dict)
            and not o.get("joined_into")
            and not o.get("overlap_dropped")
            and not o.get("removed")
            and str(o.get("id")) not in mirrors
        ]
        stats["raw_objects"] += len(raw_objs)
        if reading_order == "rtl_ttb":
            from app.translation.reading_order import rtl_z_order

            sorted_objs = rtl_z_order(raw_objs)
        else:
            sorted_objs = sorted(
                raw_objs,
                key=lambda o: (int(o["region"]["y1"]) // 40, int(o["region"]["x1"])),
            )
        kept_on_page: list[WaterfallItem] = []
        for obj in sorted_objs:
            reg = obj["region"]
            try:
                x1, y1, x2, y2 = int(reg["x1"]), int(reg["y1"]), int(reg["x2"]), int(reg["y2"])
            except (KeyError, TypeError, ValueError):
                continue
            if x2 <= x1 or y2 <= y1:
                continue
            oid = str(obj["id"])
            vb = bool(obj.get("verified_balloon"))
            hint = derive_container_hint(obj)
            cy = (y1 + y2) * 0.5
            # Drop out-of-core overlap duplicates cleanly using slice stitch_core.
            if sc:
                if core_y1 > 0 and cy < core_y1:
                    stats["core_dropped"] += 1
                    continue
                if pg_h > 0 and core_y2 < pg_h and cy >= core_y2:
                    stats["core_dropped"] += 1
                    continue
            # Filter tiny unverified detector specks (<12px side).
            if not has_bubble_evidence(obj) and ((x2 - x1) < 12 or (y2 - y1) < 12):
                stats["speck_dropped"] += 1
                dropped_by_page.setdefault(pi, []).append(oid)
                continue
            rect = (x1, y1, x2, y2)
            dup_idx = next(
                (
                    i for i, k in enumerate(kept_on_page)
                    if overlap_share(
                        rect,
                        (k.region["x1"], k.region["y1"], k.region["x2"], k.region["y2"]),
                    ) >= 0.70
                ),
                None,
            )
            if obj.get("source_missing"):
                # Marked duplicate by a previous run's dedup. Never kept as
                # an item, but its verified-balloon flag must still donate
                # to the kept sibling exactly as it did in that run, or the
                # resumed item set (and checkpoint fingerprint) drifts.
                if dup_idx is not None and vb and not kept_on_page[dup_idx].verified_balloon:
                    kept_on_page[dup_idx].verified_balloon = True
                if dup_idx is not None and hint in ("bubble", "spiky"):
                    kept_on_page[dup_idx].container_hint = hint
                continue
            if dup_idx is not None:
                if vb and not kept_on_page[dup_idx].verified_balloon:
                    kept_on_page[dup_idx].verified_balloon = True
                if hint in ("bubble", "spiky"):
                    kept_on_page[dup_idx].container_hint = hint
                stats["iou_dropped"] += 1
                dropped_by_page.setdefault(pi, []).append(oid)
                continue
            item = WaterfallItem(
                seq=len(items) + 1,
                page_index=pi,
                obj_id=oid,
                region={"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                sig=region_signature({"x1": x1, "y1": y1, "x2": x2, "y2": y2}),
                verified_balloon=vb,
                container_hint=hint,
                ocr_text=str(obj.get("ocr_text") or "").strip(),
                char_budget=compute_layout_char_budget(
                    {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    bubble_mask=obj.get("bubble_mask") if isinstance(obj.get("bubble_mask"), dict) else None,
                    source_cap_px=obj.get("source_cap_px"),
                    container_hint=hint,
                ),
            )
            kept_on_page.append(item)
            items.append(item)

    stats["kept"] = len(items)
    return items, dropped_by_page, stats



def _is_all_caps_alpha(text: str) -> bool:
    cased = [ch for ch in text if ch.isalpha() and ch.lower() != ch.upper()]
    return len(cased) >= 4 and all(ch == ch.upper() for ch in cased)

