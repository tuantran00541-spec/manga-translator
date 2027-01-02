"""Pre-render clean-verification rescue for translated regions that retained source ink.

Separated from rendering so render orchestration treats clean images as immutable
inputs; runs once after translation settles editorial dispositions and before
render begins.
"""
from __future__ import annotations


from app.ai_mode.job_compat import _j
from app.manifest_utils import (
    get_manifest_lock,
    get_page_lock,
    load_manifest_raw,
    save_manifest_raw,
)
from app.region_policy import geometry_in_preserve_regions, overlap_share


def recover_uncleaned_translated_regions(self, page_index: int) -> None:
    """Before rendering, rescue deferred/uncleaned translated regions via Hybrid Clean API (if enabled) or LaMa."""
    import cv2
    import numpy as np
    from app.config import PROCESSED_DIR, RAW_DIR
    from app.dependencies import pipeline
    from app.image_io import read_image
    from app.inpaint.api_inpaint import load_inpaint_settings
    from app.inpaint.cleanup_verification import retained_source_ink_stats, verify_cleanup
    from app.render.global_seam import content_digest
    from app.security import validate_managed_path
    from app.text_objects import source_box_ids

    chapter_id = self.job.chapter_id
    manifest = self._manifest()
    pages = manifest.get("pages") or []
    if not 0 <= page_index < len(pages):
        return
    page = pages[page_index]
    if page.get("skipped") or page.get("process_required"):
        return
    orig_str, clean_str = page.get("original"), page.get("clean")
    if not isinstance(orig_str, str) or not isinstance(clean_str, str) or not orig_str or not clean_str:
        return
    try:
        orig_path = validate_managed_path(orig_str, RAW_DIR / chapter_id)
        clean_path = validate_managed_path(clean_str, PROCESSED_DIR / chapter_id)
        if not orig_path.is_file() or not clean_path.is_file():
            return
        cur_clean_digest = content_digest(clean_path)
        if page.get("rescue_attempted") and page.get("rescue_clean_digest") == cur_clean_digest:
            return
        raw_im = read_image(orig_path)
        clean_im = read_image(clean_path)
    except Exception:
        return
    if raw_im is None or clean_im is None or raw_im.shape != clean_im.shape:
        return

    h, w = raw_im.shape[:2]
    boxes_by_id = {
        str(b.get("id")): b for b in (page.get("boxes") or [])
        if isinstance(b, dict) and b.get("id")
    }
    preserves = page.get("preserve_regions") or []
    residue_list = [r for r in (page.get("residue_regions") or []) if isinstance(r, dict)]
    has_any_deferred = any(
        isinstance(b, dict) and (b.get("deferred_reason") or b.get("safe_to_inpaint") is False)
        for b in boxes_by_id.values()
    )
    # Fast-path gate (Item 9): slices already verified clean with zero deferred/residue
    # flags skip per-object retained-ink measurement and stamp clean digest immediately.
    if not residue_list and not has_any_deferred and not page.get("deferred_regions") and not page.get("unverified_regions") and int(page.get("clean_revision") or 0) > 0:
        page["rescue_attempted"] = True
        page["rescue_clean_digest"] = cur_clean_digest
        return

    rescue_mask = np.zeros((h, w), dtype=np.uint8)
    rescued_box_ids: set[str] = set()
    dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for obj in page.get("text_objects") or []:
        if not isinstance(obj, dict) or not str(obj.get("translation") or "").strip():
            continue
        if obj.get("joined_into") or obj.get("overlap_dropped") or obj.get("source_missing") or obj.get("seam_owner"):
            continue
        reg = obj.get("letter_bounds") if isinstance(obj.get("letter_bounds"), dict) else obj.get("region")
        if not isinstance(reg, dict):
            continue
        try:
            rect = (int(reg["x1"]), int(reg["y1"]), int(reg["x2"]), int(reg["y2"]))
        except (KeyError, TypeError, ValueError):
            continue
        if geometry_in_preserve_regions(page, reg):
            continue
        src_ids = source_box_ids(obj)
        has_deferred = any(
            isinstance(boxes_by_id.get(sid), dict)
            and (boxes_by_id[sid].get("deferred_reason") or boxes_by_id[sid].get("safe_to_inpaint") is False)
            for sid in src_ids
        )
        overlaps_residue = any(overlap_share(reg, r) >= 0.25 for r in residue_list)
        if not (has_deferred or overlaps_residue) and int(page.get("clean_revision") or 0) > 0:
            continue
        bm = obj.get("bubble_mask")
        ink_stats = retained_source_ink_stats(
            raw_im, clean_im, rect, preserve_regions=preserves, bubble_mask=bm
        )
        if ink_stats is None:
            continue
        (rx1, ry1, rx2, ry2), fg_mask, ink_cnt, ret_cnt, mean_diff = ink_stats
        retained_ratio = (ret_cnt / ink_cnt) if ink_cnt > 0 else 0.0
        has_measured_residue = ink_cnt >= 24 and retained_ratio >= 0.20 and mean_diff < 22.0
        uncleaned_failed = ink_cnt >= 24 and retained_ratio >= 0.50 and mean_diff < 12.0
        if not (uncleaned_failed or ((has_deferred or overlaps_residue) and has_measured_residue)):
            continue
        sub = rescue_mask[ry1:ry2, rx1:rx2]
        grown = cv2.dilate((fg_mask.astype(np.uint8) * 255), dilate_k)
        bm = obj.get("bubble_mask")
        if isinstance(bm, dict) and bm.get("kind") == "bubble":
            from app.detector.mask_builder import _bubble_interior_masks

            pair = _bubble_interior_masks((h, w), bm)
            if pair is not None:
                safe_sub = pair[0][ry1:ry2, rx1:rx2]
                if np.any(safe_sub):
                    grown = np.where(safe_sub, grown, 0)
            else:
                bm_bbox = bm.get("bbox")
                if isinstance(bm_bbox, (list, tuple)) and len(bm_bbox) == 4:
                    try:
                        bx1, by1, bx2, by2 = (int(v) for v in bm_bbox)
                        pad = 4
                        local_y, local_x = np.ogrid[ry1:ry2, rx1:rx2]
                        inside_bubble = (
                            (local_x >= bx1 + pad) & (local_x < bx2 - pad)
                            & (local_y >= by1 + pad) & (local_y < by2 - pad)
                        )
                        if np.any(inside_bubble):
                            grown = np.where(inside_bubble, grown, 0)
                    except (TypeError, ValueError):
                        pass
        rescue_mask[ry1:ry2, rx1:rx2] = np.maximum(sub, grown)
        rescued_box_ids.update(str(sid) for sid in src_ids if sid)

    if int(np.count_nonzero(rescue_mask > 0)) < 24:
        # Stamp clean slices so resume skips re-measuring them.
        page["rescue_attempted"] = True
        page["rescue_clean_digest"] = cur_clean_digest
        return

    cfg = load_inpaint_settings()
    use_hybrid = bool(cfg.get("enabled") and cfg.get("hybrid_auto"))
    max_calls = int(cfg.get("max_api_calls_per_chapter") or 0)
    try_hybrid = False
    from contextlib import nullcontext
    if use_hybrid:
        lock = getattr(self, "_rescue_lock", None) or nullcontext()
        with lock:
            used = int(getattr(self, "_hybrid_rescue_calls", 0))
            if max_calls <= 0 or used < max_calls:
                self._hybrid_rescue_calls = used + 1
                try_hybrid = True

    rescued = False
    if try_hybrid:
        try:
            updated = pipeline.repaint_mask_ai(
                chapter_id,
                page_index,
                rescue_mask,
                provider_id=cfg.get("provider_id") or None,
                model=cfg.get("model") or None,
                quality=cfg.get("quality") or None,
            )
            after_clean = read_image(clean_path)
            if after_clean is not None and not np.array_equal(clean_im, after_clean):
                self.report["clean_rescue_ai"] = int(self.report.get("clean_rescue_ai") or 0) + 1
                rescued = True
        except Exception as exc:
            from app.logging_config import logger
            logger.warning("Pre-render Hybrid Clean rescue failed on p{}, falling back to LaMa: {}", page_index + 1, exc)

    if not rescued:
        try:
            pipeline.repaint_mask(chapter_id, page_index, rescue_mask, force_lama=True)
            self.report["clean_rescue_lama"] = int(self.report.get("clean_rescue_lama") or 0) + 1
        except Exception:
            return

    try:
        after_digest = content_digest(clean_path)
    except OSError:
        after_digest = cur_clean_digest
    page["rescue_attempted"] = True
    page["rescue_clean_digest"] = after_digest
    try:
        import app.manifest_utils as _mu

        page_lock_fn = _mu.get_page_lock if _mu.get_page_lock is not get_page_lock else _j("get_page_lock", get_page_lock)
        lock_fn = _mu.get_manifest_lock if _mu.get_manifest_lock is not get_manifest_lock else _j("get_manifest_lock", get_manifest_lock)
        load_fn = _mu.load_manifest_raw if _mu.load_manifest_raw is not load_manifest_raw else _j("load_manifest_raw", load_manifest_raw)
        save_fn = _mu.save_manifest_raw if _mu.save_manifest_raw is not save_manifest_raw else _j("save_manifest_raw", save_manifest_raw)
        with page_lock_fn(chapter_id, page_index), lock_fn(chapter_id):
            cur = load_fn(chapter_id)
            cur_page = (cur.get("pages") or [])[page_index]
            cur_clean = read_image(clean_path)
            if cur_clean is not None and cur_clean.shape == raw_im.shape:
                verify_cleanup(cur_page, raw_im, cur_clean, cur_page.get("preserve_regions") or [])
            if rescued_box_ids:
                still_dirty = {
                    str(r.get("box_id") or "")
                    for r in (cur_page.get("residue_regions") or [])
                    if isinstance(r, dict) and r.get("box_id")
                }
                for b in cur_page.get("boxes") or []:
                    if not isinstance(b, dict):
                        continue
                    bid = str(b.get("id") or "")
                    if bid in rescued_box_ids and bid not in still_dirty:
                        b["safe_to_inpaint"] = True
                        b.pop("deferred_reason", None)
                        if not b.get("manual"):
                            b["needs_review"] = False
            cur_page["rescue_attempted"] = True
            cur_page["rescue_clean_digest"] = after_digest
            save_fn(chapter_id, cur, dirty_page_indices=(page_index,))
    except Exception as exc:
        from app.logging_config import logger
        logger.warning("Pre-render rescue manifest update failed on p{}: {}", page_index + 1, exc)

