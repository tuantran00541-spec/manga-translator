"""Pass 1 editorial/clean policy helpers: watermark, art-title, skip/preserve, and proposal inpaint."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np

from app.bubble_evidence import has_bubble_evidence, has_source_ink, item_has_bubble_evidence
from app.config import PROCESSED_DIR, RAW_DIR
from app.image_io import read_image, write_image
from app.inpaint.cleanup_verification import retained_source_ink_stats
from app.logging_config import logger
from app.manifest_utils import atomic_replace
from app.preserve_ink import attach_preserve_ink, restore_preserve_region
from app.region_policy import geometry_in_preserve_regions
from app.security import validate_managed_path
from app.translation.request_ledger import CHAPTER_REQUEST_LIMIT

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
        b.get("deferred_reason")
        or (b.get("safe_to_inpaint") is False and str(b.get("mask_source") or "") != "kiuyha_fast")
        or float(b.get("confidence", 1.0)) < 0.72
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
            # Policy: standalone art SFX outside bubbles is preserved untouched
            # (skip CTD/LaMa + preserve_regions); Pass 1.5 filters box clean.
            preserve = skip = True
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
                b.pop("deferred_reason", None)
                if not b.get("manual"):
                    b["needs_review"] = False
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

