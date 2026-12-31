"""Waterfall V2.5 chapter orchestration: local cleanup QC + hybrid agent L0->L5 translation."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from collections import OrderedDict
import math
import os
import re
import time


class _BoundedImageDict(OrderedDict):
    """LRU dict that caps decoded page images kept in RAM per chapter run."""

    def __init__(self, max_items: int = 6) -> None:
        super().__init__()
        self._max_items = max(1, int(max_items))

    def __getitem__(self, key):
        val = super().__getitem__(key)
        self.move_to_end(key)
        return val

    def __setitem__(self, key, value) -> None:
        if key in self:
            self.move_to_end(key)
        super().__setitem__(key, value)
        while len(self) > self._max_items:
            self.popitem(last=False)

from fastapi import HTTPException

from app.ai_mode.job_utils import append_capped, detail
from app.bubble_evidence import has_bubble_evidence, has_source_ink, item_has_bubble_evidence
from app.translation.prompt_cache import merge_prompt_cache_with_ledger
from app.translation.request_ledger import CHAPTER_REQUEST_LIMIT, request_lane

MAX_CHAPTER_REQUEST_LIMIT = 240


def chapter_request_limit(slice_count: int, planned_batches: int) -> int:
    """Scale shared chapter request cap for long chapters with 90 as the floor."""
    scaled = int(planned_batches) + max(45, int(math.ceil(max(0, int(slice_count)) * 0.85)))
    return min(MAX_CHAPTER_REQUEST_LIMIT, max(CHAPTER_REQUEST_LIMIT, scaled))


def _is_scanlator_watermark(text: str) -> bool:
    from app.region_policy import is_non_story_credit_text

    return is_non_story_credit_text(text)


def _hallucination_or_watermark_reason(
    chapter_id: str,
    pi: int,
    obj: dict,
    page: dict,
    raw_src: str,
    vi_text: str,
    raw_cache: dict[int, object],
) -> str | None:
    # Strict watermark/credit read wins over bubble geometry: detector
    # outlines at slice bottoms gave ASURASCANS.COM verified_balloon
    # evidence and it shipped as untranslated dialogue (Academy ch1).
    # The loose regex below still requires no bubble evidence, because
    # it matches ordinary story words ("zero", "night", "void").
    from app.region_policy import is_non_story_credit_text

    if is_non_story_credit_text(raw_src) or is_non_story_credit_text(vi_text):
        return "watermark"
    if has_bubble_evidence(obj):
        return None
    if _is_scanlator_watermark(raw_src) or _is_scanlator_watermark(vi_text):
        return "watermark"
    if str(obj.get("ocr_text") or "").strip():
        return None
    if len(str(vi_text or "").split()) < 3 and len(str(raw_src or "").split()) < 3:
        return None
    refs = [str(x) for x in (obj.get("source_boxes") or []) if x]
    if not refs:
        return None
    boxes_by_id = {
        str(b.get("id")): b for b in (page.get("boxes") or [])
        if isinstance(b, dict) and b.get("id")
    }
    linked = [boxes_by_id[r] for r in refs if r in boxes_by_id]
    if not linked or any(b.get("manual") or b.get("origin") == "manual" for b in linked):
        return None
    if not all(
        b.get("deferred_reason") or b.get("safe_to_inpaint") is False or float(b.get("confidence", 1.0)) < 0.72
        for b in linked
    ):
        return None
    if obj.get("letters_mask"):
        from app.mask_store import decode_mask_value

        decoded = decode_mask_value(obj.get("letters_mask"))
        if decoded is not None and int(decoded.astype(bool).sum()) >= 12:
            return None
    reg = obj.get("region")
    if not isinstance(reg, dict):
        return None
    try:
        rect = (int(reg["x1"]), int(reg["y1"]), int(reg["x2"]), int(reg["y2"]))
    except (KeyError, TypeError, ValueError):
        return None
    if rect[2] <= rect[0] or rect[3] <= rect[1]:
        return None

    if pi not in raw_cache:
        orig_im = None
        orig_p = page.get("original")
        if isinstance(orig_p, str) and orig_p.strip():
            try:
                from app.config import RAW_DIR
                from app.image_io import read_image
                from app.security import validate_managed_path

                mp = validate_managed_path(orig_p, RAW_DIR / chapter_id)
                if mp.is_file():
                    orig_im = read_image(mp)
            except Exception:
                orig_im = None
        raw_cache[pi] = orig_im
    raw_im = raw_cache.get(pi)
    if raw_im is None:
        return None
    from app.render.source_size import source_cap_px

    if source_cap_px(raw_im, rect, min_pieces=2) is None:
        return "no_glyph_hallucination"
    return None


def _region_overlaps_any(reg: dict, others: list[dict]) -> bool:
    try:
        ax1, ay1, ax2, ay2 = (int(reg[k]) for k in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError):
        return True
    for o in others:
        try:
            bx1, by1, bx2, by2 = (int(o[k]) for k in ("x1", "y1", "x2", "y2"))
        except (KeyError, TypeError, ValueError):
            continue
        if ax1 < bx2 and bx1 < ax2 and ay1 < by2 and by1 < ay2:
            return True
    return False


def _looks_like_art_text(text: str, kind: str) -> bool:
    """Strict non-speech evidence for title/sfx auto-preserve.

    SFX art is short onomatopoeia: one token, a repeated token (BOOM
    BOOM), two shouted tokens (HUFF HUFF), or short CJK/kana/hangul
    lettering. Anything sentence-like is dialogue until reviewed —
    rotation alone never decides.

    Titles are NOT artwork by default (B3a, night dig 4B): a readable
    chapter title ("Episode 1", "CHEONMA") is reader-facing content
    and must flag for review instead of silently preserving in the
    source language. Only glyph/logo evidence auto-preserves: a
    single CJK glyph (seal/logo lettering) or a read with no readable
    word tokens at all (logo garble, digits, symbols).
    """
    cleaned = str(text or "").strip()
    if not cleaned:
        return True
    cjk = sum(1 for ch in cleaned if "\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7a3")
    tokens = re.findall(r"[A-Za-zÀ-ỹ]+", cleaned)
    if kind == "title":
        if any(len(t) >= 2 for t in tokens):
            return False
        return cjk <= 1
    if cjk:
        return cjk <= 8
    if len(tokens) <= 1:
        return True
    lowered = [t.lower() for t in tokens]
    if len(set(lowered)) == 1:
        return True
    if len(tokens) == 2 and all(t.isupper() for t in tokens):
        return True
    return False


def _promote_skipped_bubble_ocr(items, ocr_fn, cancel_check=None) -> int:
    """Promote OCR into bubble items Pass 1 left unread, BEFORE Pass 2.

    Runs from the on_pass1_complete callback, which reader_first fires
    after applying Pass-1 reads and before building the Pass-2 script.
    The old post-Pass-2 block set raw_text/kind="speech" after
    translation had already run, so the recovered line could never be
    translated — it only turned a blank bubble into a
    missing_translation flag. Existing ocr_text is promoted without a
    new OCR call; otherwise ocr_fn reads the crop synchronously.
    Only empty reads are filled: a skip with a real Pass-1 read keeps
    that read (Pass 2 already includes bubble skips).
    """
    promoted = 0
    for it in items:
        if cancel_check is not None and cancel_check():
            break
        if (it.raw_text or "").strip() or not item_has_bubble_evidence(it):
            continue
        text = str(it.ocr_text or "").strip()
        if not text and ocr_fn is not None:
            try:
                text = str(ocr_fn(it) or "").strip()
            except Exception:
                continue
        if not text:
            continue
        it.ocr_text = text
        it.raw_text = text
        if it.kind in ("skip", "sfx", "title", ""):
            it.kind = "speech"
        promoted += 1
    return promoted


def _collect_pass1_skip_and_preserve(items, objs_by_page, pending_set):
    """Single source of truth for Pass-1 skip-clean boxes + preserve regions.

    Used by the parallel-clean callback after Pass 1 AND precomputed for
    the post-Pass-2 branch, so both paths apply identical conditions
    (review 3 P1.1): items L1 never read, i_t3 skipped-ink objects,
    bubbles, readable SFX-as-speech, and skip verdicts on real ink never
    get pass1_skip_clean / preserve_regions — LaMa must still erase
    those pixels. Readable titles keep pixels (preserve only, B3a)
    without a skip flag.

    Exception (Academy ch5 p000/p086): a strict whole-read credit /
    watermark (is_non_story_credit_text) that Pass 1 already judged
    non-dialogue (kind skip/sfx/title) is preserved, never cleaned.
    Erasing it only half-worked (seed retained 0.16/0.43) and shipped
    as a smear that render then had to repaint from raw; skipping the
    clean keeps the credit intact from the start. The kind gate is
    what protects dialogue: a speech/narration/system read that merely
    mentions a scans domain still cleans and translates normally.
    """
    skip_ids_by_page: dict[int, set[str]] = {}
    preserve_by_page: dict[int, list[dict]] = {}
    items_by_page: dict[int, list] = {}
    for it in items:
        if it.page_index in pending_set:
            items_by_page.setdefault(it.page_index, []).append(it)
    non_story_pages: set[int] = set()
    for pi_k, p_items in items_by_page.items():
        if len(p_items) < 2 or not all(it.l1_done for it in p_items):
            continue
        has_story_or_bubble = False
        has_skip_or_title = False
        for it in p_items:
            obj = objs_by_page.get(pi_k, {}).get(str(it.obj_id))
            if obj is not None and has_bubble_evidence(obj):
                has_story_or_bubble = True
                break
            if it.kind in ("skip", "title"):
                has_skip_or_title = True
            elif it.kind != "sfx":
                has_story_or_bubble = True
                break
        if has_skip_or_title and not has_story_or_bubble:
            # Whole page has multiple read items, zero dialogue/bubbles, and
            # at least one skip/title (credit/staff/banner page): preserve
            # non-watermark text instead of wiping it with LaMa.
            non_story_pages.add(pi_k)
    for it in items:
        if it.page_index not in pending_set:
            continue
        obj = objs_by_page.get(it.page_index, {}).get(str(it.obj_id))
        if obj is None or not it.l1_done:
            continue
        kind = it.kind
        # Strict credit/watermark read + non-dialogue Pass-1 verdict:
        # preserve raw pixels, skip CTD/LaMa entirely. This must win
        # over the watermark/bubble/skip-on-ink exclusions below —
        # detector bubble outlines on credit logos (ch5 p000
        # ASURASCANS.COM verified_balloon) and real ink are exactly
        # what used to route credits into clean. Both flags are
        # required: pass1_skip_clean alone would let the page-leftover
        # pass re-detect and re-clean the intact credit ink, since it
        # only excludes preserve_regions.
        from app.region_policy import is_non_story_credit_text

        if kind in ("skip", "sfx", "title") and is_non_story_credit_text(it.raw_text):
            preserve = skip = True
        elif obj.get("i_t3_skipped_ink"):
            continue
        elif has_bubble_evidence(obj):
            continue
        elif it.page_index in non_story_pages and kind in ("skip", "title", "sfx"):
            preserve = skip = True
        elif kind == "title":
            preserve = True
            skip = _looks_like_art_text(it.raw_text, kind)
        elif kind == "sfx":
            # SFX is translated + cleaned like dialogue; never
            # skip-clean/preserve. Strict-credit and non-story-page
            # arms above still preserve credit matter tagged sfx.
            continue
        elif kind == "skip":
            cur_vk = str(obj.get("vision_kind") or "").strip().lower()
            is_dialogue_kind = cur_vk in ("speech", "dialogue", "narration", "system", "ui")
            has_ink = has_source_ink(obj, it.raw_text)
            if has_ink or is_dialogue_kind:
                continue
            preserve = skip = True
        else:
            continue
        if skip:
            for ref in (obj.get("source_boxes") or []):
                skip_ids_by_page.setdefault(it.page_index, set()).add(str(ref))
        if preserve and isinstance(obj.get("region"), dict):
            region = dict(obj["region"])
            # Preserve the glyph ink, not the rect: a rect restore revives
            # neighbouring dialogue inside it (ch2 p15).  Objects without
            # letters yet get their ink attached during clean, when the
            # deferred CTD segmentation runs on the preserved box.
            if obj.get("letters_mask"):
                from app.mask_store import decode_mask_value
                from app.preserve_ink import attach_preserve_ink

                letters = decode_mask_value(obj["letters_mask"])
                if letters is not None:
                    attach_preserve_ink(
                        region, letters,
                        (int(region["x1"]), int(region["y1"]),
                         int(region["x2"]), int(region["y2"])),
                    )
            preserve_by_page.setdefault(it.page_index, []).append(region)
    return skip_ids_by_page, preserve_by_page


def _fast_paste_preserve_page(chapter_id: str, pi: int, regions: list[dict]) -> None:
    from app.config import PROCESSED_DIR, RAW_DIR
    from app.image_io import read_image, write_image
    from app.manifest_utils import get_manifest_lock, invalidate_page_render, load_manifest_raw, save_manifest_raw
    from app.security import validate_managed_path

    with get_manifest_lock(chapter_id):
        cur = load_manifest_raw(chapter_id)
        page = cur["pages"][pi]
        if not page.get("original") or not page.get("clean"):
            return
        orig_p = validate_managed_path(page["original"], RAW_DIR / chapter_id)
        clean_p = validate_managed_path(page["clean"], PROCESSED_DIR / chapter_id)
        orig_im = read_image(orig_p)
        clean_im = read_image(clean_p)
        if orig_im is None or clean_im is None or orig_im.shape != clean_im.shape:
            return
        h_im, w_im = clean_im.shape[:2]
        preserves = page.setdefault("preserve_regions", [])
        from app.preserve_ink import restore_preserve_region

        for reg in regions:
            x1 = max(0, min(w_im, int(reg["x1"])))
            y1 = max(0, min(h_im, int(reg["y1"])))
            x2 = max(0, min(w_im, int(reg["x2"])))
            y2 = max(0, min(h_im, int(reg["y2"])))
            if x2 > x1 and y2 > y1:
                kept = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
                if reg.get("ink_mask") and (x1, y1, x2, y2) == (
                    int(reg["x1"]), int(reg["y1"]), int(reg["x2"]), int(reg["y2"])
                ):
                    kept["ink_mask"] = reg["ink_mask"]
                restore_preserve_region(clean_im, orig_im, kept)
                preserves.append(kept)
        write_image(clean_p, clean_im)
        invalidate_page_render(cur, pi)
        save_manifest_raw(chapter_id, cur)


def _proposal_box_ink_mask(
    orig_im,
    clean_im,
    src_box: dict | None,
    rect: tuple[int, int, int, int],
    preserve_regions: list[dict] | None,
):
    """Build a non-rectangular foreground ink mask for an uncleaned proposal box (B12)."""
    import cv2
    import numpy as np
    from app.detector.ink_mask import fills_rectangle, flat_background_ink
    from app.inpaint.cleanup_verification import retained_source_ink_stats
    from app.mask_store import decode_mask_value

    x1, y1, x2, y2 = rect
    box_h, box_w = y2 - y1, x2 - x1
    if box_h <= 0 or box_w <= 0:
        return None
    if isinstance(src_box, dict):
        decoded = decode_mask_value(src_box.get("mask"))
        if (
            decoded is not None
            and decoded.shape == (box_h, box_w)
            and np.any(decoded)
            and not fills_rectangle(decoded)
        ):
            return (decoded > 0).astype(np.uint8) * 255
        letters = decode_mask_value(src_box.get("letters_mask"))
        if letters is not None and letters.shape == (box_h, box_w) and np.any(letters):
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            return cv2.dilate((letters > 0).astype(np.uint8) * 255, kernel)
    if orig_im is not None and orig_im.shape[:2] == clean_im.shape[:2]:
        ink_stats = retained_source_ink_stats(
            orig_im, clean_im, rect, preserve_regions=preserve_regions,
            bubble_mask=src_box.get("bubble_mask") if isinstance(src_box, dict) else None,
        )
        if ink_stats is not None:
            (rx1, ry1, rx2, ry2), fg_mask, ink_cnt, _, _ = ink_stats
            if ink_cnt > 0 and fg_mask.shape == (ry2 - ry1, rx2 - rx1):
                local = np.zeros((box_h, box_w), dtype=np.uint8)
                ox1, oy1 = max(x1, rx1), max(y1, ry1)
                ox2, oy2 = min(x2, rx2), min(y2, ry2)
                if ox2 > ox1 and oy2 > oy1:
                    sub = fg_mask[oy1 - ry1:oy2 - ry1, ox1 - rx1:ox2 - rx1]
                    local[oy1 - y1:oy2 - y1, ox1 - x1:ox2 - x1] = (sub > 0).astype(np.uint8) * 255
                if np.any(local):
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                    return cv2.dilate(local, kernel)
    crop = clean_im[y1:y2, x1:x2]
    ink = flat_background_ink(crop)
    if ink is not None and np.any(ink):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        return cv2.dilate((ink > 0).astype(np.uint8) * 255, kernel)
    if crop.ndim == 3 and crop.shape[0] >= 4 and crop.shape[1] >= 4:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        thresh, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        pos = gray > thresh
        fg = (~pos) if (np.count_nonzero(pos) > pos.size / 2) else pos
        cov = float(np.count_nonzero(fg)) / float(max(1, fg.size))
        if 0.005 <= cov <= 0.60:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            return cv2.dilate(fg.astype(np.uint8) * 255, kernel)
    return None


def _inpaint_proposal_regions(chapter_id: str, pi: int, proposal_rects: list[dict], pipeline) -> None:
    from app.config import PROCESSED_DIR, RAW_DIR
    from app.detector.boxes import BubbleBox
    from app.image_io import read_image, write_image
    from app.manifest_utils import get_manifest_lock, invalidate_page_render, load_manifest_raw, save_manifest_raw
    from app.security import validate_managed_path

    with get_manifest_lock(chapter_id):
        cur = load_manifest_raw(chapter_id)
        page = cur["pages"][pi]
        if not page.get("clean"):
            return
        clean_p = validate_managed_path(page["clean"], PROCESSED_DIR / chapter_id)
        clean_im = read_image(clean_p)
        if clean_im is None:
            return
        orig_im = None
        if page.get("original"):
            try:
                orig_p = validate_managed_path(page["original"], RAW_DIR / chapter_id)
                if orig_p.is_file():
                    orig_im = read_image(orig_p)
            except Exception:
                orig_im = None
        h_im, w_im = clean_im.shape[:2]
        boxes_by_id = {
            str(b.get("id")): b
            for b in (page.get("boxes") or [])
            if isinstance(b, dict) and b.get("id")
        }
        preserves = page.get("preserve_regions") or None
        dedup_ids: set[str] = set()
        inpaint_boxes: list[BubbleBox] = []
        for item in proposal_rects:
            bid = str(item.get("id") or "")
            if bid and bid in dedup_ids:
                continue
            try:
                x1 = max(0, min(w_im, int(item["x1"])))
                y1 = max(0, min(h_im, int(item["y1"])))
                x2 = max(0, min(w_im, int(item["x2"])))
                y2 = max(0, min(h_im, int(item["y2"])))
            except (KeyError, TypeError, ValueError):
                continue
            if x2 <= x1 or y2 <= y1:
                continue
            mask_arr = _proposal_box_ink_mask(
                orig_im, clean_im, boxes_by_id.get(bid), (x1, y1, x2, y2), preserves
            )
            if mask_arr is None:
                continue
            if bid:
                dedup_ids.add(bid)
            inpaint_boxes.append(
                BubbleBox(
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    confidence=0.8,
                    mask=mask_arr,
                    mask_source="local_ink",
                    safe_to_inpaint=True,
                )
            )
        if not inpaint_boxes:
            return
        # I-M1: proposal-region repaints carry the profile rim guard too.
        from app.pipelines import resolve_pipeline_profile

        updated = pipeline.inpainter.inpaint(
            clean_im,
            inpaint_boxes,
            protected_regions=preserves,
            **resolve_pipeline_profile(cur).inpaint_kwargs(),
        )
        write_image(clean_p, updated)
        for b in page.get("boxes") or []:
            if isinstance(b, dict) and str(b.get("id") or "") in dedup_ids:
                b["safe_to_inpaint"] = True
        invalidate_page_render(cur, pi)
        save_manifest_raw(chapter_id, cur)


def glossary_names_from_cast(cast_chars, learned_terms=None) -> list[dict[str, str]]:
    """Build report/series_memory glossary.names entries from cast_bible characters."""
    gloss_lookup: dict[str, str] = {}
    for item in learned_terms or []:
        if isinstance(item, dict):
            s = str(item.get("source") or "").strip()
            t = str(item.get("target") or "").strip()
            if s and t:
                gloss_lookup[s.lower()] = t
    names: list[dict[str, str]] = []
    seen: set[str] = set()
    if isinstance(cast_chars, dict):
        items = [(k, v) for k, v in cast_chars.items()]
    elif isinstance(cast_chars, list):
        items = [
            (
                entry.get("name") or entry.get("source"),
                entry.get("note") or entry.get("role") or entry.get("description") or "",
            )
            for entry in cast_chars
            if isinstance(entry, dict)
        ]
    else:
        items = []
    from app.series_memory import is_generic_cast_label

    for raw_name, raw_note in items:
        src = str(raw_name or "").strip()
        if not src or src.lower() in seen or is_generic_cast_label(src):
            continue
        seen.add(src.lower())
        names.append({
            "source": src,
            "target": gloss_lookup.get(src.lower()) or src,
            "note": str(raw_note or "").strip(),
        })
    return names


def _review_page_digest(page: dict) -> str:
    """Identity of chapter-local review inputs for one page.

    Covers everything _verify_repaint reads: clean/source revisions,
    stitch core, preserve regions, box geometry/flags, and the
    original/clean file revisions. Any change busts the checkpoint
    entry and the page is re-reviewed.
    """
    import hashlib

    def _file_rev(value) -> list:
        try:
            st = Path(str(value)).stat()
            return [int(st.st_size), int(st.st_mtime_ns)]
        except (OSError, TypeError, ValueError):
            return []

    boxes = []
    for box in page.get("boxes") or []:
        if not isinstance(box, dict) or box.get("removed"):
            continue
        boxes.append([
            str(box.get("id") or ""),
            box.get("x1"), box.get("y1"), box.get("x2"), box.get("y2"),
            bool(box.get("safe_to_inpaint")),
            str(box.get("deferred_reason") or ""),
            bool(box.get("overlap_context_only")),
        ])
    payload = json.dumps({
        "clean_revision": int(page.get("clean_revision") or 0),
        "source_revision": int(page.get("source_revision") or 0),
        "stitch_core": page.get("stitch_core"),
        "preserve_regions": page.get("preserve_regions") or [],
        "boxes": boxes,
        "original_rev": _file_rev(page.get("original")),
        "clean_rev": _file_rev(page.get("clean")),
    }, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class ChapterFlowMixin:
    async def chapter_local_review(self):
        # Seam-mirror ink erase was queued during translate (clean did
        # not exist yet); apply it now, before QC verifies residue.
        await self._apply_pending_seam_repaints()
        indices = self._active_pages()
        self.report["review_strategy"] = "local_mask_and_ctd"
        self.report["review_sheets"] = 0
        self.report["chapter_local_qc_pending"] = []
        manifest = self._manifest()
        pages = manifest.get("pages") or []
        # Per-page review checkpoint (night dig 2B R1): pages whose
        # review inputs are unchanged since a recorded outcome skip the
        # CTD/repaint re-verify on resume. Entries are digest-bound
        # hints; persistence is batched with rollback on write failure,
        # mirroring the render checkpoint.
        from app.ai_mode.checkpoint import load_review_state, save_review_state

        chapter_id = str(self.job.chapter_id or "")
        review_state = load_review_state(chapter_id) if chapter_id else None
        review_pages: dict[str, dict] = {}
        if isinstance(review_state, dict) and isinstance(review_state.get("pages"), dict):
            review_pages = dict(review_state["pages"])
        review_dirty: dict[str, dict | None] = {}
        metrics = {"hits": 0, "misses": 0, "saved": 0}
        self.report["review_checkpoint"] = metrics

        def _flush_review() -> bool:
            if not review_dirty or not chapter_id:
                return True
            state = {"version": 1, "chapter_id": chapter_id, "pages": review_pages}
            if save_review_state(chapter_id, state) is None:
                for key, previous in review_dirty.items():
                    if previous is None:
                        review_pages.pop(key, None)
                    else:
                        review_pages[key] = previous
                review_dirty.clear()
                return False
            metrics["saved"] += len(review_dirty)
            review_dirty.clear()
            return True

        for done, index in enumerate(indices, 1):
            self._check_cancel()
            page = pages[index] if 0 <= index < len(pages) else {}
            if page.get("cleanup_verified") is True:
                self._progress(done, len(indices), "Kiểm tra nền cục bộ")
                continue
            digest = _review_page_digest(page)
            entry = review_pages.get(str(index))
            if isinstance(entry, dict) and str(entry.get("page_digest") or "") == digest:
                metrics["hits"] += 1
                if entry.get("outcome") in ("residue", "error"):
                    self.report["chapter_local_qc_pending"].append(index + 1)
                self._progress(done, len(indices), "Kiểm tra nền cục bộ")
                continue
            metrics["misses"] += 1
            outcome = "verified"
            try:
                boxes = self._in_core(index, self._page_boxes(index, for_repaint=True))
                if boxes:
                    await self._verify_repaint(index, list(boxes))
                fresh = self._manifest()
                fresh_pages = fresh.get("pages") or []
                fresh_page = fresh_pages[index] if 0 <= index < len(fresh_pages) else {}
                if fresh_page.get("cleanup_verified") is not True:
                    outcome = "residue"
                    self.report["chapter_local_qc_pending"].append(index + 1)
            except (HTTPException, RuntimeError, ValueError, OSError, KeyError) as exc:
                outcome = "error"
                append_capped(self.report["qc_errors"], f"Lát {index + 1}: {detail(exc)[:160]}")
                self.report["chapter_local_qc_pending"].append(index + 1)
            if chapter_id:
                key = str(index)
                if key not in review_dirty:
                    review_dirty[key] = review_pages.get(key)
                review_pages[key] = {
                    "page_digest": digest,
                    "clean_revision": int(page.get("clean_revision") or 0),
                    "outcome": outcome,
                    "completed_at": time.time(),
                }
                # Flush per page: the checkpoint exists so a kill
                # mid-review keeps finished pages (batching would lose
                # exactly the pages the checkpoint protects).
                _flush_review()
            self._progress(done, len(indices), "Kiểm tra nền cục bộ")
        _flush_review()

    async def chapter_waterfall_translate(self):
        """Waterfall V2.5 + Hybrid Agent Session (L0->L5) chapter translation."""
        import threading
        from contextvars import copy_context
        from app import series_memory
        from app.ai_mode.checkpoint import load_waterfall_state, save_job_checkpoint, save_waterfall_state
        from app.ai_mode.seams import seam_mirror_ids
        from app.config import RAW_DIR
        from app.dependencies import pipeline
        from app.editorial_gate import record_chapter_coverage
        from app.image_io import read_image
        from app.manifest_utils import (
            get_manifest_lock,
            invalidate_page_render,
            load_manifest_raw,
            save_manifest_raw,
        )
        from app.ocr.language_detect import site_language_hint
        from app.pipelines import resolve_pipeline_profile
        from app.security import validate_managed_path
        from app.text_objects import clear_resolved_untranslated, ensure_page_text_objects
        from app.translation.context import ChapterMemory
        from app.translation.prompts import parse_setting
        from app.translation.reader_first import (
            PAGES_PER_SHEET,
            PASS2_CHUNK_SIZE,
            SESSION_MODE_ENV,
            SESSION_PAGES_PER_TURN,
            ReaderFirstClient,
        )
        from app.translation.waterfall_session import (
            KIND_TO_TYPOGRAPHY_ROLE,
            dedup_chapter_items,
        )

        manifest = self._manifest()
        source = manifest.get("source_lang") or site_language_hint(manifest.get("source_url")) or "auto"
        self.report["source_lang"] = source
        self.report["execution_mode"] = "reader_first"
        self.report["secondary_translation_policy"] = "reader_first_2pass"
        self.report["polish_policy"] = "reader_first_chapter_context"
        indices = self._active_pages()

        key = series_memory.resolve_key(getattr(self.settings, "series_key", ""), self.settings.url)
        series = self._series = series_memory.load(key)
        self._memory = ChapterMemory(
            self.settings.story_notes or series["notes"],
            series_memory.settled_glossary(series, {}),
        )
        self._memory.seed_characters(series["characters"])

        with get_manifest_lock(self.job.chapter_id):
            latest = load_manifest_raw(self.job.chapter_id)
            record_chapter_coverage(latest, {"chapter_unchecked_slices": [i + 1 for i in indices]})
            for index in indices:
                latest["pages"][index].pop("chapter_coverage_approved_render_revision", None)
                ensure_page_text_objects(latest["pages"][index])
            if series.get("typography"):
                for page in latest.get("pages", []):
                    page["typography_prior"] = series["typography"]
            save_manifest_raw(self.job.chapter_id, latest)

        profile = resolve_pipeline_profile(manifest)
        self._slice_total = len(manifest.get("pages") or [])
        await asyncio.to_thread(self._prepare_balloons_and_bounds, indices)
        if profile.use_shared_seam:
            await self._create_seam_mirrors()

        # Phase 0 (L0): Local CV + stitch_core + IoU deduplication (0 AI tokens)
        cur_manifest = self._manifest()
        cur_pages = cur_manifest.get("pages") or []
        seam_mirrors_by_page = (
            {pi: seam_mirror_ids(cur_manifest, pi) for pi in indices}
            if profile.use_shared_seam
            else {}
        )
        items, dropped_by_page, l0_stats = await asyncio.to_thread(
            dedup_chapter_items,
            cur_pages,
            indices,
            seam_mirrors_by_page=seam_mirrors_by_page,
            reading_order=profile.reading_order,
        )
        self.report["waterfall_l0"] = l0_stats
        self.report["geometry_fragments_dropped"] = sum(len(v) for v in dropped_by_page.values())

        if dropped_by_page:
            with get_manifest_lock(self.job.chapter_id):
                latest = load_manifest_raw(self.job.chapter_id)
                for pi, oids in dropped_by_page.items():
                    oid_set = set(oids)
                    for obj in latest["pages"][pi].get("text_objects") or []:
                        if isinstance(obj, dict) and str(obj.get("id")) in oid_set:
                            is_bubble_obj = has_bubble_evidence(obj)
                            obj["translation"] = ""
                            obj["translation_attempted"] = True
                            if is_bubble_obj:
                                # L0 only drops a verified/bubble object when >=0.70 covered by a
                                # surviving sibling on the same page; mark it as an explicit duplicate
                                # rather than relabeling a dialogue bubble to fragment/sfx.
                                obj["source_missing"] = True
                                obj["editorial_disposition"] = "duplicate"
                                obj["editorial_reviewed"] = True
                                obj["cleanup_disposition"] = "covered_by_duplicate"
                                obj["cleanup_reviewed"] = True
                            else:
                                obj["vision_kind"] = "fragment"
                                obj["typography_role"] = "sfx"
                save_manifest_raw(self.job.chapter_id, latest)

        ledger = self.job.request_ledger
        env_session = os.getenv(SESSION_MODE_ENV, "").strip().lower()
        session_mode = env_session not in {"0", "false", "no", "off"}
        pages_per_turn = SESSION_PAGES_PER_TURN if session_mode else PAGES_PER_SHEET
        est_pass1 = max(1, math.ceil(len(indices) / pages_per_turn))
        est_pass2 = max(1, math.ceil(len(items) / PASS2_CHUNK_SIZE))
        planned_calls = est_pass1 + est_pass2 + 10
        if ledger._limits is None:
            ledger.configure_chapter(
                budget_usd=self.settings.budget_usd,
                tracks_cost=bool(self.provider.tracks_cost)
                or bool(getattr(self.translate_provider, "tracks_cost", False)),
                cancel_check=lambda: self.job.cancel_requested,
                provider_id=self.provider.id,
                model=self.settings.model,
                total_requests=chapter_request_limit(len(indices), planned_calls),
                recovery_requests=max(CHAPTER_REQUEST_LIMIT, len(indices) * 2),
                enforce_budget=False,
            )

        if not items:
            with get_manifest_lock(self.job.chapter_id):
                latest = load_manifest_raw(self.job.chapter_id)
                self.report["translated"] = 0
                self.report["chapter_unchecked_slices"] = []
                self.report["chapter_recovery_pending"] = []
                record_chapter_coverage(latest, self.report)
                save_manifest_raw(self.job.chapter_id, latest)
            self._progress(len(indices), max(1, len(indices)), "Không có vùng chữ cần dịch")
            return

        img_lock = threading.Lock()
        img_cache: _BoundedImageDict = _BoundedImageDict(max_items=8)

        def _load_page_image(pi: int):
            with img_lock:
                if pi in img_cache:
                    return img_cache[pi]
            try:
                orig_rel = cur_pages[pi].get("original")
                if not orig_rel:
                    return None
                orig_path = validate_managed_path(orig_rel, RAW_DIR / self.job.chapter_id)
                im = read_image(orig_path)
            except (ValueError, OSError, IndexError, KeyError):
                im = None
            with img_lock:
                img_cache[pi] = im
            return im

        settled_mem = series_memory.settled_glossary(series, {})
        seen_gloss: set[tuple[str, str]] = set()
        settled_glossary: list[dict[str, str]] = []
        for bucket in ("names", "terms"):
            for g in (settled_mem.get(bucket) or []):
                if not isinstance(g, dict):
                    continue
                src = str(g.get("source") or "").strip()
                tgt = str(g.get("target") or "").strip()
                if src and tgt and (src.lower(), tgt.lower()) not in seen_gloss:
                    seen_gloss.add((src.lower(), tgt.lower()))
                    settled_glossary.append({"source": src, "target": tgt})
        settled_address = [
            dict(a) for a in (settled_mem.get("address") or [])
            if isinstance(a, dict) and a.get("from") and a.get("to")
        ]
        existing_setting = parse_setting(cur_manifest.get("setting")) or parse_setting(series.get("setting"))
        from app.translation.genre_menus import parse_genre, select_genre

        manifest_genre = parse_genre(cur_manifest.get("genre")) or parse_genre(series.get("genre"))
        if manifest_genre == "generic-webtoon":
            manifest_genre = None
        comic_format = str(cur_manifest.get("comic_format") or getattr(self.settings, "comic_format", "manhwa") or "manhwa")
        saved_state = await asyncio.to_thread(load_waterfall_state, self.job.chapter_id)

        def _save_translate_checkpoint(st) -> None:
            # Persist the job checkpoint (ledger + routes) on the same
            # cadence as the translate state: stage-boundary saves alone
            # lose mid-translate ledger rows when the server dies, which
            # would silently reset cost accounting on resume (F5).
            save_waterfall_state(self.job.chapter_id, st)
            try:
                save_job_checkpoint(self.job)
            except Exception:
                pass

        client = ReaderFirstClient(
            self.provider,
            self.settings.model,
            self.api_key,
            target_lang=self.settings.target_lang,
            workers=max(1, min(6, int(self.settings.workers or 4))),
            cancel_check=lambda: self.job.cancel_requested,
            progress_cb=lambda done, total, detail: self._progress(done, total, detail),
            checkpoint_save_cb=_save_translate_checkpoint,
            checkpoint_clear_cb=None,
            mask_l1_siblings=profile.mask_l1_sibling_regions,
            reading_order=profile.reading_order,
            sheet_layout="z" if profile.reading_order == "rtl_ttb" else "rtl",
            lane_router=getattr(self, "lane_router", None),
        )

        loop = asyncio.get_running_loop()
        parallel_clean_started = False

        series_title = str(
            series.get("title")
            or cur_manifest.get("series_title")
            or cur_manifest.get("title")
            or ""
        ).strip()
        src_lang_for_ocr = str(cur_manifest.get("source_lang") or "auto")

        def _rf_ocr_fn(it) -> str:
            im = _load_page_image(it.page_index)
            if im is None:
                return ""
            h_im, w_im = im.shape[:2]
            r = it.region
            x1 = max(0, int(r["x1"]) - 6)
            y1 = max(0, int(r["y1"]) - 6)
            x2 = min(w_im, int(r["x2"]) + 6)
            y2 = min(h_im, int(r["y2"]) + 6)
            if x2 <= x1 or y2 <= y1:
                return ""
            crop_bgr = im[y1:y2, x1:x2]
            crop_rgb = crop_bgr[:, :, ::-1] if crop_bgr.ndim == 3 and crop_bgr.shape[2] >= 3 else crop_bgr
            from app.dependencies import get_ocr

            res = get_ocr().read_detailed(crop_rgb, src_lang_for_ocr)
            if getattr(res, "quality", None) in ("good", "review"):
                return str(getattr(res, "text", "") or "").strip()
            return ""

        def _on_pass1_complete(p1_items) -> None:
            nonlocal parallel_clean_started
            # OCR promotion first, unconditionally: it must land before
            # Pass 2 builds its script and before clean skip/preserve
            # collection below reads item kinds, even when parallel
            # clean is unavailable.
            try:
                _promote_skipped_bubble_ocr(
                    p1_items, _rf_ocr_fn,
                    cancel_check=lambda: self.job.cancel_requested,
                )
            except Exception as exc:
                # Never swallow silently: a dead promotion leaves
                # verified bubbles blank with no signal anywhere.
                self.report.setdefault("translate_errors", []).append(
                    f"skipped-bubble OCR promotion failed: {type(exc).__name__}: {exc}"
                )
            if self.job.cancel_requested or not hasattr(self, "_start_parallel_clean"):
                return
            from app.config import PROCESSED_DIR

            pending_clean: list[int] = []
            with get_manifest_lock(self.job.chapter_id):
                latest = load_manifest_raw(self.job.chapter_id)
                pages_now = latest.get("pages") or []
                for idx in indices:
                    if not (0 <= idx < len(pages_now)):
                        continue
                    pg = pages_now[idx]
                    if not (
                        pg.get("clean")
                        and not pg.get("process_required")
                        and (PROCESSED_DIR / self.job.chapter_id / str(pg["clean"])).is_file()
                    ):
                        pending_clean.append(idx)
                if not pending_clean:
                    return
                pending_set = set(pending_clean)
                objs_by_page = {
                    pi: {
                        str(o.get("id")): o
                        for o in (pages_now[pi].get("text_objects") or [])
                        if isinstance(o, dict) and o.get("id")
                    }
                    for pi in pending_clean
                }
                skip_ids_by_page, preserve_by_page = _collect_pass1_skip_and_preserve(
                    p1_items, objs_by_page, pending_set
                )
                for pi_k, sids in skip_ids_by_page.items():
                    for b in pages_now[pi_k].get("boxes") or []:
                        if isinstance(b, dict) and str(b.get("id")) in sids:
                            b["pass1_skip_clean"] = True
                for pi_k, regs_k in preserve_by_page.items():
                    existing_pr = pages_now[pi_k].setdefault("preserve_regions", [])
                    existing_keys = {
                        (int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"]))
                        for r in existing_pr
                        if isinstance(r, dict) and all(k in r for k in ("x1", "y1", "x2", "y2"))
                    }
                    for r in regs_k:
                        key_r = (int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"]))
                        if key_r not in existing_keys:
                            existing_pr.append(dict(r))
                            existing_keys.add(key_r)
                save_manifest_raw(
                    self.job.chapter_id,
                    latest,
                    dirty_page_indices=set(skip_ids_by_page) | set(preserve_by_page),
                )

            if self.job.cancel_requested:
                return
            fut = asyncio.run_coroutine_threadsafe(self._start_parallel_clean(pending_clean), loop)
            try:
                if fut.result(timeout=15.0):
                    parallel_clean_started = True
            except TimeoutError:
                # The coroutine may still start clean after we give up
                # waiting; assume it did so the post-Pass-2 branch never
                # mutates boxes/preserve_regions mid-clean (review 3 P1.2).
                # Pass-1 flags are already persisted above either way.
                parallel_clean_started = True

        with request_lane("primary"):
            ctx = copy_context()
            wf_res = await asyncio.to_thread(
                ctx.run,
                client.run_chapter,
                items,
                image_loader=_load_page_image,
                dropped_by_page=dropped_by_page,
                story_notes=self.settings.story_notes or series["notes"],
                series_title=series_title,
                existing_setting=existing_setting,
                genre=manifest_genre,
                comic_format=comic_format,
                series_characters=self._memory.character_notes() or None,
                series_glossary=settled_glossary or None,
                series_address=settled_address or None,
                checkpoint_state=saved_state,
                on_pass1_complete=_on_pass1_complete,
                ocr_fn=_rf_ocr_fn,
            )

        # Waterfall errors live in ONE key. They used to be copied into
        # translate_errors + waterfall_blockers + waterfall.blockers and
        # counted three times (Academy ch1 seq-189 error). translate_
        # errors keeps non-waterfall stage errors only.
        self.report["waterfall_blockers"] = list(dict.fromkeys(wf_res.blockers))

        spk_map = (wf_res.director.get("speaker_map") or {}) if isinstance(wf_res.director, dict) else {}
        art_preserve_by_page: dict[int, list[dict]] = {}
        pass1_skip_box_ids_by_page: dict[int, set[str]] = {}
        translated_regions_by_page: dict[int, list[dict]] = {}
        uncleaned_proposals_by_page: dict[int, list[dict]] = {}
        translated_count = 0
        blank_count = 0
        touched_pages: set[int] = set()
        unchecked_pages: set[int] = set()

        with get_manifest_lock(self.job.chapter_id):
            latest = load_manifest_raw(self.job.chapter_id)
            if parse_setting(wf_res.setting) and parse_setting(latest.get("setting")) is None:
                latest["setting"] = parse_setting(wf_res.setting)
            resolved_wf_genre = parse_genre(getattr(wf_res, "genre", ""))
            if parse_genre(latest.get("genre")) in (None, "generic-webtoon"):
                latest["genre"] = resolved_wf_genre or select_genre(
                    parse_setting(latest.get("setting")) or existing_setting,
                    manifest_genre,
                    comic_format,
                )
            if wf_res.director:
                latest["cast_bible"] = {
                    k: wf_res.director[k]
                    for k in ("setting", "characters", "address_matrix", "glossary")
                    if k in wf_res.director
                }
            latest["translation_target_lang"] = self.settings.target_lang

            # Same helper as the parallel-clean callback: identical
            # skip/preserve conditions on both paths (review 3 P1.1).
            _objs_by_page = {
                pi: {
                    str(o.get("id")): o
                    for o in (latest["pages"][pi].get("text_objects") or [])
                    if isinstance(o, dict) and o.get("id")
                }
                for pi in indices
                if 0 <= pi < len(latest["pages"])
            }
            pass1_skip_box_ids_by_page, art_preserve_by_page = (
                _collect_pass1_skip_and_preserve(wf_res.items, _objs_by_page, set(indices))
            )

            raw_cache_wf: _BoundedImageDict = _BoundedImageDict(max_items=4)
            for it in wf_res.items:
                pi = it.page_index
                page = latest["pages"][pi]
                obj = next(
                    (
                        o for o in (page.get("text_objects") or [])
                        if isinstance(o, dict) and str(o.get("id")) == it.obj_id
                    ),
                    None,
                )
                if obj is None:
                    continue
                role = KIND_TO_TYPOGRAPHY_ROLE.get(it.kind, "dialogue")
                hall_reason = _hallucination_or_watermark_reason(
                    self.job.chapter_id, pi, obj, page, it.raw_text, it.vi_text, raw_cache_wf,
                )
                _bubble_evidence = has_bubble_evidence(obj)
                # SFX is reader content (Academy ch5 flip): a translated
                # sfx is lettered bubble or not; a blank sfx falls to the
                # missing_translation flag below, never self-preserved.
                # A skip item Pass 2 actually translated is a readable
                # sentence, lettered even without bubble evidence; title
                # still needs the bubble to fall through.
                _translated_bubble_item = bool(it.vi_text) and (
                    it.kind in ("skip", "sfx")
                    or (it.kind == "title" and _bubble_evidence)
                )
                if it.kind == "title" and not hall_reason and not _translated_bubble_item:
                    is_bubble = has_bubble_evidence(obj)
                    if (
                        it.kind == "title"
                        and not is_bubble
                        and not _looks_like_art_text(it.raw_text, it.kind)
                    ):
                        # B3a (night dig 4B): readable chapter title.
                        # Flag-only — lettering titles via L4 is a user
                        # policy call (B3b), not done here. Pixels stay
                        # (preserve region) so the source title remains
                        # visible, but no preserve disposition/reviewed
                        # stamp: needs_review + title_untranslated surface
                        # as title_policy_pending at finish until a human
                        # dispositions it -- a policy decision, not missing
                        # dialogue, and not an unchecked-coverage slice
                        # (that double-counted title pages). Stale
                        # auto-preserve from a pre-B3a run is cleared so
                        # the finish gate cannot skip it.
                        obj["translation"] = ""
                        obj["translation_attempted"] = True
                        obj["needs_review"] = True
                        obj["review_reason"] = "title_untranslated"
                        obj["title_untranslated"] = True
                        obj["vision_kind"] = "title"
                        obj["typography_role"] = role
                        obj["source_read"] = it.raw_text
                        obj["translation_input_text"] = str(
                            it.raw_text or obj.get("ocr_text") or "").strip()
                        obj.pop("editorial_disposition", None)
                        obj.pop("editorial_reviewed", None)
                        continue
                    if not is_bubble and not _looks_like_art_text(it.raw_text, it.kind):
                        # L1 called it sfx/title but the text reads as
                        # dialogue (rotated speech outside a verified
                        # bubble): never silently preserve speech as art
                        # (night dig 2A P1). Flag for review; I-T3 sees
                        # it via source_read/vision_kind.
                        obj["translation_attempted"] = True
                        obj["needs_review"] = True
                        obj["review_reason"] = "sfx_speech_conflict"
                        obj["vision_kind"] = "speech"
                        obj["typography_role"] = "dialogue"
                        obj["source_read"] = it.raw_text
                        obj["translation_input_text"] = str(
                            it.raw_text or obj.get("ocr_text") or "").strip()
                        unchecked_pages.add(pi + 1)
                        continue
                    # Policy: keep glyph/logo titles as preserved artwork
                    # (readable titles took the B3a flag arm above). Blank
                    # SFX never reaches here: it falls through to the
                    # missing_translation flag below instead of a
                    # self-signed preserve disposition.
                    obj["translation"] = ""
                    obj["translation_attempted"] = True
                    obj["vision_kind"] = it.kind
                    obj["typography_role"] = role
                    obj["source_read"] = it.raw_text
                    obj["translation_input_text"] = str(
                        it.raw_text or obj.get("ocr_text") or "").strip()
                    if is_bubble:
                        obj["needs_review"] = True
                        obj["i_t3_skipped_bubble"] = True
                    else:
                        # A title that now reads as glyph/logo art clears
                        # any stale B3a flag from an earlier run.
                        if obj.pop("title_untranslated", None) and (
                            obj.get("review_reason") == "title_untranslated"
                        ):
                            obj.pop("review_reason", None)
                            obj.pop("needs_review", None)
                        obj["editorial_disposition"] = "preserve"
                        obj["editorial_reviewed"] = True
                        clear_resolved_untranslated(obj)
                        blank_count += 1
                    continue
                if (it.kind == "skip" and not _translated_bubble_item) or not it.raw_text or hall_reason:
                    if not it.l1_done and not hall_reason:
                        unchecked_pages.add(pi + 1)
                        continue
                    is_bubble = has_bubble_evidence(obj)
                    obj["translation"] = ""
                    obj["translation_attempted"] = True
                    if it.raw_text:
                        obj["source_read"] = it.raw_text
                        obj["translation_input_text"] = str(it.raw_text).strip()
                    if is_bubble and not hall_reason:
                        # I-T3: never silently downgrade a real bubble to fragment/sfx.
                        cur_vk = str(obj.get("vision_kind") or "").strip().lower()
                        if not cur_vk or cur_vk in ("skip", "fragment", "sfx"):
                            obj["vision_kind"] = "speech"
                        obj["typography_role"] = "dialogue"
                        obj["needs_review"] = True
                        obj["i_t3_skipped_bubble"] = True
                    else:
                        cur_vk = str(obj.get("vision_kind") or "").strip().lower()
                        is_dialogue_kind = cur_vk in ("speech", "dialogue", "narration", "system", "ui")
                        # A skip verdict on a box with real source ink (e.g. a
                        # punctuation-only "..." / "?" crop L1 calls "no
                        # readable letters") must never silently erase the
                        # glyphs: keep pixels, flag review, let I-T3 block.
                        has_ink = has_source_ink(obj, it.raw_text)
                        if it.kind == "skip" and not hall_reason and has_ink and not is_dialogue_kind:
                            obj["vision_kind"] = "fragment"
                            obj["typography_role"] = "dialogue"
                            obj["needs_review"] = True
                            obj["i_t3_skipped_ink"] = True
                            obj.pop("editorial_disposition", None)
                            obj.pop("editorial_reviewed", None)
                        else:
                            obj["vision_kind"] = "fragment" if is_bubble else (cur_vk if is_dialogue_kind else "skip")
                            obj["typography_role"] = "dialogue" if is_dialogue_kind else "sfx"
                            if hall_reason == "watermark" or (it.kind == "skip" and not is_bubble and not is_dialogue_kind):
                                obj["editorial_disposition"] = "non_story"
                                obj["editorial_reviewed"] = True
                            elif not is_bubble and not is_dialogue_kind and not obj.get("i_t3_skipped_ink"):
                                obj["editorial_disposition"] = "preserve"
                                obj["editorial_reviewed"] = True
                        if (is_bubble or is_dialogue_kind) and not hall_reason and not str(obj.get("ocr_text") or "").strip():
                            obj["needs_review"] = True
                    if hall_reason:
                        obj["hallucination_blocked"] = hall_reason
                        self.report["hallucinations_blocked"] = int(self.report.get("hallucinations_blocked") or 0) + 1
                    blank_count += 1
                    continue
                if not it.vi_text:
                    # Mark the object so I-T3 / editorial / postprocess
                    # completeness guards can see it: an unmarked empty
                    # speech renders as a blank bubble and escapes every
                    # object-level blocker (night dig A #11).
                    obj["translation_attempted"] = True
                    obj["needs_review"] = True
                    obj["review_reason"] = "missing_translation"
                    # A stale auto-preserve stamp (pre-flip SFX policy)
                    # must not exempt this blank from the finish gate.
                    if not obj.get("human_reviewed"):
                        obj.pop("editorial_disposition", None)
                        obj.pop("editorial_reviewed", None)
                    if _bubble_evidence:
                        obj["i_t3_skipped_bubble"] = True
                    obj["vision_kind"] = it.kind
                    obj["typography_role"] = role
                    obj["source_read"] = it.raw_text
                    obj["translation_input_text"] = str(
                        it.raw_text or obj.get("ocr_text") or "").strip()
                    unchecked_pages.add(pi + 1)
                    continue
                obj["translation"] = it.vi_text
                obj["auto_translation"] = it.vi_text
                clear_resolved_untranslated(obj)
                from app.translation.vision import is_untranslated_leak

                allowed_vi_terms: set[str] = set()
                if isinstance(wf_res.director, dict):
                    if isinstance(wf_res.director.get("glossary"), dict):
                        allowed_vi_terms.update(str(v).strip() for v in wf_res.director["glossary"].values() if str(v).strip())
                    if isinstance(wf_res.director.get("characters"), dict):
                        allowed_vi_terms.update(str(k).strip() for k in wf_res.director["characters"].keys() if str(k).strip())
                if is_untranslated_leak(
                    it.vi_text,
                    it.raw_text,
                    target_lang=self.settings.target_lang,
                    allowed_terms=allowed_vi_terms,
                ):
                    obj["translation_language_issue"] = True
                    obj["needs_review"] = True
                else:
                    obj.pop("translation_language_issue", None)
                provenance = (wf_res.route_provenance or {}).get(str(it.seq)) or {}
                text_route = provenance.get("text") or {}
                vision_route = provenance.get("vision") or {}
                _router = getattr(self, "lane_router", None)
                fallback_text = _router.route_for("text") if _router is not None else None
                obj["translation_source"] = (
                    text_route.get("provider")
                    or (fallback_text.provider_id if fallback_text else self.provider.id)
                )
                obj["translation_model"] = (
                    text_route.get("model")
                    or (fallback_text.model if fallback_text else self.settings.model)
                )
                if vision_route:
                    obj["vision_source"] = vision_route.get("provider") or ""
                    obj["vision_model"] = vision_route.get("model") or ""
                if provenance:
                    obj["route_provenance"] = provenance
                obj["source_read"] = it.raw_text
                obj["translation_input_text"] = str(it.raw_text or obj.get("ocr_text") or "").strip()
                obj["vision_kind"] = it.kind
                obj["typography_role"] = role
                if str(obj.get("font_selection_mode") or "").lower() != "user":
                    obj["font_selection_mode"] = "auto"
                    obj.pop("font_ai_id", None)
                sp = str(spk_map.get(str(it.seq)) or it.spk or "").strip()
                if sp and sp != "?":
                    obj["speaker"] = sp
                translated_count += 1
                touched_pages.add(pi)
                if isinstance(obj.get("region"), dict):
                    translated_regions_by_page.setdefault(pi, []).append(dict(obj["region"]))
                page_boxes_by_id = {
                    str(b.get("id")): b for b in (page.get("boxes") or [])
                    if isinstance(b, dict) and b.get("id")
                }
                for ref in (obj.get("source_boxes") or []):
                    sb = page_boxes_by_id.get(str(ref))
                    if sb is not None and sb.get("safe_to_inpaint") is False and not sb.get("removed"):
                        uncleaned_proposals_by_page.setdefault(pi, []).append({
                            "id": str(ref),
                            "x1": sb["x1"], "y1": sb["y1"], "x2": sb["x2"], "y2": sb["y2"],
                        })

            # Persist Pass-1 skip flags and pre-clean preserve_regions so the
            # subsequent clean stage skips CTD + LaMa on all SFX/skip/title boxes.
            # When parallel clean already started after Pass 1, boxes and
            # preserve_regions were already written before clean's snapshot —
            # do not mutate them mid-flight (keeps is_processing_state_current).
            pages_already_clean: set[int] = set()
            if not parallel_clean_started and not getattr(self, "_parallel_clean_job_id", None):
                for pi_k, skip_ids in pass1_skip_box_ids_by_page.items():
                    if 0 <= pi_k < len(latest["pages"]):
                        pg_k = latest["pages"][pi_k]
                        for b in pg_k.get("boxes") or []:
                            if isinstance(b, dict) and str(b.get("id")) in skip_ids:
                                b["pass1_skip_clean"] = True
                for pi_k, regs_k in art_preserve_by_page.items():
                    if 0 <= pi_k < len(latest["pages"]):
                        pg_k = latest["pages"][pi_k]
                        if pg_k.get("clean") and not pg_k.get("process_required"):
                            pages_already_clean.add(pi_k)
                        else:
                            existing_pr = pg_k.setdefault("preserve_regions", [])
                            existing_keys = {
                                (int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"]))
                                for r in existing_pr
                                if isinstance(r, dict) and all(k in r for k in ("x1", "y1", "x2", "y2"))
                            }
                            for r in regs_k:
                                key_r = (int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"]))
                                if key_r not in existing_keys:
                                    existing_pr.append(dict(r))
                                    existing_keys.add(key_r)
                for pi_k in uncleaned_proposals_by_page:
                    if 0 <= pi_k < len(latest["pages"]):
                        pg_k = latest["pages"][pi_k]
                        if pg_k.get("clean") and not pg_k.get("process_required"):
                            pages_already_clean.add(pi_k)

            for pi in touched_pages:
                invalidate_page_render(latest, pi)
            self.report["setting"] = wf_res.setting
            self.report["translated"] = translated_count
            self.report["intentional_blanks"] = blank_count
            self.report["chapter_unchecked_slices"] = sorted(unchecked_pages)
            self.report["chapter_recovery_pending"] = []
            record_chapter_coverage(latest, self.report)
            save_manifest_raw(self.job.chapter_id, latest)

        # Only patch existing clean images (re-translate flow). On fresh runs
        # (detect -> translate -> clean), clean runs next and already skips
        # preserve_regions / pass1_skip_clean boxes before CTD and LaMa.
        for pi, proposal_rects in uncleaned_proposals_by_page.items():
            if pi not in pages_already_clean:
                continue
            try:
                await asyncio.to_thread(_inpaint_proposal_regions, self.job.chapter_id, pi, proposal_rects, pipeline)
            except (ValueError, RuntimeError, OSError):
                pass

        for pi, regions in art_preserve_by_page.items():
            if pi not in pages_already_clean:
                continue
            active_regs = translated_regions_by_page.get(pi) or []
            overlapping = [r for r in regions if _region_overlaps_any(r, active_regs)]
            isolated = [r for r in regions if not _region_overlaps_any(r, active_regs)]
            if isolated:
                try:
                    await asyncio.to_thread(_fast_paste_preserve_page, self.job.chapter_id, pi, isolated)
                except (ValueError, RuntimeError, OSError):
                    overlapping.extend(isolated)
            if overlapping:
                try:
                    await asyncio.to_thread(pipeline.preserve_and_reinpaint, self.job.chapter_id, pi, overlapping)
                except (ValueError, RuntimeError, OSError):
                    pass

        await self._sync_seams()

        director = wf_res.director if isinstance(wf_res.director, dict) else {}
        dir_chars = director.get("characters") if isinstance(director.get("characters"), dict) else {}
        dir_addr = director.get("address_matrix") if isinstance(director.get("address_matrix"), dict) else {}
        dir_gloss = director.get("glossary") if isinstance(director.get("glossary"), dict) else {}
        if self._memory is not None:
            self._memory.seed_characters(dir_chars, require_note=True)
            self._memory.seed_address(dir_addr)
        learned_terms = [
            {"source": str(k).strip(), "target": str(v).strip()}
            for k, v in dir_gloss.items()
            if str(k).strip() and str(v).strip()
        ]
        learned_names = glossary_names_from_cast(dir_chars, learned_terms)
        self.report["glossary"] = {"names": learned_names, "terms": learned_terms}
        self.report["characters"] = [{"name": str(k), "note": str(v)} for k, v in dir_chars.items()]
        self.report["address"] = [{"pair": str(k), "pronouns": str(v)} for k, v in dir_addr.items()]
        # Measure from the ledger (HTTP 200 attempts), not wf_res alone:
        # wf_res knows nothing about postprocess, which runs later and is
        # merged again at final-report time. Pass1/pass2 buckets ride along.
        self.report["prompt_cache"] = merge_prompt_cache_with_ledger(
            wf_res.prompt_cache, ledger.snapshot()
        )
        img_cache.clear()
        self.report["routes"] = (
            self.lane_router.snapshot() if getattr(self, "lane_router", None) is not None else {}
        )
        self.report["waterfall"] = {
            # Blockers live in report["waterfall_blockers"] only.
            "blocker_count": len(self.report.get("waterfall_blockers") or []),
            "peek_pages": [p + 1 for p in wf_res.peek_pages],
            "l5_fixes": len(wf_res.applied_fixes),
            "l5_fix_samples": list(wf_res.applied_fixes.items())[:10],
            "stages": wf_res.stage_stats,
            "routes": (
                self.lane_router.snapshot() if getattr(self, "lane_router", None) is not None else {}
            ),
            "route_provenance_lines": len(wf_res.route_provenance or {}),
        }
        summary = ledger.snapshot()
        self.report["chapter_requests_used"] = summary["admitted_requests"]
        self.report["chapter_requests_remaining"] = summary["remaining_requests"]
        self.job.cost_usd = summary["total_cost_usd"] if summary["requests"] else 0.0
        self.report["chapter_budget_exceeded"] = False
        done_msg = f"Hoàn tất Reader-First · {translated_count} vùng đã dịch"
        self._progress(len(indices), max(1, len(indices)), done_msg)
