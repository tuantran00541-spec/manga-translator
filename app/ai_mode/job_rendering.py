from __future__ import annotations

import asyncio
import json

from fastapi import HTTPException

from app.ai_mode.job_compat import _j
from app import series_memory
from app.config import OUTPUT_DIR
from app.manifest_utils import (
    get_manifest_lock,
    invalidate_page_render,
    load_manifest_raw,
    save_manifest_raw,
)
from app.region_policy import geometry_in_preserve_regions, overlap_share


def _has_pending_overset_restore(page: dict) -> bool:
    issues = page.get("render_layout_issue_types")
    if not isinstance(issues, dict) or not issues:
        return False
    for obj in page.get("text_objects") or []:
        if not isinstance(obj, dict):
            continue
        oid = str(obj.get("id") or "")
        if (
            issues.get(oid) in ("balloon_overset", "placement_overset")
            and obj.get("auto_generated")
            and obj.get("translation")
            and obj.get("translation") == obj.get("auto_translation")
            and isinstance(obj.get("region"), dict)
            and not geometry_in_preserve_regions(page, obj.get("region"))
        ):
            return True
    return False


def _page_needs_render(chapter_id: str, page_index: int, manifest: dict) -> bool:
    from app.routers.image import _current_rendered_path

    pages = manifest.get("pages") or []
    if not 0 <= page_index < len(pages):
        return False
    pg = pages[page_index]
    if pg.get("skipped"):
        return False
    if pg.get("render_skipped_objects") or _has_pending_overset_restore(pg):
        return True
    return _current_rendered_path(chapter_id, page_index, manifest) is None


class AIModeRenderingMixin:
    """Render stage, skipped-object restore loop, and finalization for AIModeRunner."""

    def _invalidate_renders(self, indices: list[int]) -> None:
        from app.dependencies import pipeline
        from app.manifest_utils import invalidate_page_render, save_manifest_raw as current_save_manifest_raw

        with _j("get_manifest_lock", get_manifest_lock)(self.job.chapter_id):
            manifest = _j("load_manifest_raw", load_manifest_raw)(self.job.chapter_id)
            for page_index in indices:
                invalidate_page_render(manifest, page_index)
            current_save_manifest_raw(self.job.chapter_id, manifest)
            pipeline._sync_output_dir(self.job.chapter_id, manifest, indices)

    async def render(self) -> None:
        from app.render.global_seam import group_indices as _seam_group_indices

        chapter_id = self.job.chapter_id
        if not self.chapter_first:
            await self._recover_unaccounted_story()
        self.report["blanks_settled"] = await asyncio.to_thread(self._settle_blanks)
        indices = self._active_pages()
        total = len(indices)
        self._progress(0, total)
        gate = asyncio.Semaphore(min(4, max(1, int(getattr(self.settings, "workers", 2) or 2))))
        done = 0

        # Group slices that share a global_seam render so we invoke _render_one ONCE per group
        # instead of N concurrent workers colliding and re-writing all group PNGs repeatedly.
        from app.pipelines import resolve_pipeline_profile

        manifest_snap = self._manifest()
        pages_snap = manifest_snap.get("pages") or []
        use_global_seam = resolve_pipeline_profile(manifest_snap).use_global_seam
        seen_in_group: set[int] = set()
        primary_reps: list[tuple[int, list[int]]] = []
        for page_index in indices:
            if page_index in seen_in_group:
                continue
            grp = (
                _seam_group_indices(pages_snap, page_index)
                if use_global_seam and page_index < len(pages_snap)
                else ()
            )
            members = [i for i in grp if i in indices] if grp else [page_index]
            if not members:
                members = [page_index]
            for m in members:
                seen_in_group.add(m)
            primary_reps.append((members[0], members))

        async def _run_group(rep_index: int, members: list[int]) -> None:
            nonlocal done
            async with gate:
                self._check_cancel()
                manifest = self._manifest()
                if any(_page_needs_render(chapter_id, m, manifest) for m in members):
                    await self._render_one(rep_index)
                # Catch any individual member that still needs rendering (e.g. skipped-object or overset restore)
                if len(members) > 1:
                    manifest_after = self._manifest()
                    for m in members:
                        if m == rep_index:
                            continue
                        self._check_cancel()
                        if _page_needs_render(chapter_id, m, manifest_after):
                            await self._render_one(m)
            done += len(members)
            self._progress(min(done, total), total)

        await asyncio.gather(*(_run_group(rep, members) for rep, members in primary_reps))
        await self._run_postprocess_repair()
        self._progress(total, total)

    def _recover_uncleaned_translated_regions(self, page_index: int) -> None:
        """Before rendering, rescue deferred/uncleaned translated regions via Hybrid Clean API (if enabled) or LaMa."""
        import cv2
        import numpy as np
        from app.config import PROCESSED_DIR, RAW_DIR
        from app.dependencies import pipeline
        from app.image_io import read_image
        from app.inpaint.api_inpaint import load_inpaint_settings
        from app.inpaint.cleanup_verification import retained_source_ink_stats, verify_cleanup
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
        rescue_mask = np.zeros((h, w), dtype=np.uint8)
        dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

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
            ink_stats = retained_source_ink_stats(raw_im, clean_im, rect, preserve_regions=preserves)
            if ink_stats is None:
                continue
            (rx1, ry1, rx2, ry2), fg_mask, ink_cnt, ret_cnt, mean_diff = ink_stats
            uncleaned_failed = ink_cnt >= 24 and (ret_cnt / ink_cnt >= 0.50) and mean_diff < 12.0
            if not (has_deferred or overlaps_residue or uncleaned_failed):
                continue
            sub = rescue_mask[ry1:ry2, rx1:rx2]
            grown = cv2.dilate((fg_mask.astype(np.uint8) * 255), dilate_k)
            rescue_mask[ry1:ry2, rx1:rx2] = np.maximum(sub, grown)

        if int(np.count_nonzero(rescue_mask > 0)) < 24:
            return

        cfg = load_inpaint_settings()
        use_hybrid = bool(cfg.get("enabled") and cfg.get("hybrid_auto"))
        max_calls = int(cfg.get("max_api_calls_per_chapter") or 0)
        try_hybrid = False
        if use_hybrid:
            import threading
            lock = getattr(self, "_rescue_lock", None)
            if lock is None:
                lock = threading.Lock()
                self._rescue_lock = lock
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
            with get_manifest_lock(chapter_id):
                cur = load_manifest_raw(chapter_id)
                cur_page = (cur.get("pages") or [])[page_index]
                cur_clean = read_image(clean_path)
                if cur_clean is not None and cur_clean.shape == raw_im.shape:
                    verify_cleanup(cur_page, raw_im, cur_clean, cur_page.get("preserve_regions") or [])
                    save_manifest_raw(chapter_id, cur)
        except Exception:
            pass

    async def _run_postprocess_repair(self) -> None:
        """Shared AI Mode post-processing tool loop (Legacy, Contact Sheet, Waterfall)."""
        from app.ai_mode.postprocess_tools import (
            _flagged_repair_pages,
            run_postprocess_repair_for_pages,
        )

        def _skip_report(reason: str, flagged_count: int = 0) -> dict:
            return {
                "status": "skipped",
                "stop_reason": reason,
                "flagged_pages": flagged_count,
                "visited_pages": [],
                "repaired_pages": [],
                "noop_pages": [],
                "turn_capped_pages": [],
                "skipped_pages_updated": [],
                "tool_calls": 0,
                "tool_breakdown": {},
                "hybrid_clean_blocked": 0,
                "clean_changed_pixels": 0,
                "render_changed_pixels": 0,
                "resolved_flags": 0,
                "errors": [],
            }

        if self.job.cancel_requested:
            self.report["postprocess_tools"] = _skip_report("cancelled")
            return
        if not getattr(self, "api_key", None):
            self.report["postprocess_tools"] = _skip_report("missing_api_key")
            return
        manifest = self._manifest()
        flagged = _flagged_repair_pages(manifest)
        if not flagged:
            self.report["postprocess_tools"] = _skip_report("no_flagged_pages", 0)
            return
        remaining = self._remaining_budget()
        if remaining is not None and remaining < 0.005:
            self.report["postprocess_tools"] = _skip_report("budget_exhausted", len(flagged))
            return
        ledger = getattr(self.job, "request_ledger", None)
        if ledger is not None and not ledger.can_send("recovery"):
            self.report["postprocess_tools"] = _skip_report("ledger_denied", len(flagged))
            return
        stats = await asyncio.to_thread(
            run_postprocess_repair_for_pages,
            self.job.chapter_id,
            self.provider,
            self.settings.model,
            self.api_key,
            flagged,
            ledger=ledger,
            cancel_check=lambda: bool(self.job.cancel_requested),
        )
        self.report["postprocess_tools"] = stats

    async def _recover_unaccounted_story(self) -> None:
        from app.editorial_gate import editorial_preflight

        source_lang = self.report.get("source_lang")
        if not source_lang or self._memory is None or self.job.cancel_requested:
            return
        manifest = self._manifest()
        preflight = editorial_preflight(manifest, require_final_approval=False)
        grouped = {}
        for blocker in preflight.get("blockers") or []:
            if blocker.get("kind") not in {"unaccounted_story_candidate", "implicit_drop_without_disposition", "promote_missing_object"}:
                continue
            region = blocker.get("region")
            try:
                rect = tuple(int(region[key]) for key in ("x1", "y1", "x2", "y2"))
            except (KeyError, TypeError, ValueError):
                continue
            if rect[0] < rect[2] and rect[1] < rect[3]:
                grouped.setdefault(int(blocker["page_index"]), []).append(rect)
        self.report["unaccounted_recovery_pages"] = []
        for page_index, boxes in sorted(grouped.items()):
            self._check_cancel()
            remaining = self._remaining_budget()
            if remaining is not None and remaining < 0.001:
                break
            # One bounded pass using the evidence-gated missed-text path.
            self.report["unaccounted_recovery_pages"].append(page_index + 1)
            await self._add_unboxed(page_index, list(dict.fromkeys(boxes)), source_lang)

    async def _render_one(self, page_index: int) -> None:
        from app.dependencies import pipeline
        from app.routers.export import _render_request_from_page
        from app.routers.render_commit import render_page

        chapter_id = self.job.chapter_id
        await asyncio.to_thread(self._ensure_objects, page_index)
        await asyncio.to_thread(self._recover_uncleaned_translated_regions, page_index)
        append_fn = _j("_append")
        detail_fn = _j("_detail")
        restore_attempts = _j("RENDER_RESTORE_ATTEMPTS", 3)
        failed_pattern = _j("RENDER_FAILED_OBJECT")

        async def restore_skipped(
            skipped_ids: list[str],
            issue_types: dict[str, str] | None = None,
        ) -> tuple[bool, list[dict]]:
            page = self._manifest()["pages"][page_index]
            regions = []
            objs = []
            for item in page.get("text_objects") or []:
                if (isinstance(item, dict) and str(item.get("id")) in skipped_ids
                        and isinstance(item.get("region"), dict)):
                    regions.append(dict(item["region"]))
                    objs.append(item)
            if not regions:
                return True, []
            guards = {
                str(obj["id"]): str(issue_types[str(obj["id"])])
                for obj in objs
                if isinstance(issue_types, dict) and issue_types.get(str(obj["id"]))
            }
            try:
                if guards:
                    await asyncio.to_thread(
                        pipeline.preserve_and_reinpaint,
                        chapter_id,
                        page_index,
                        regions,
                        review_reason="render_failure",
                        review_guards=guards,
                    )
                else:
                    await asyncio.to_thread(
                        pipeline.preserve_and_reinpaint,
                        chapter_id,
                        page_index,
                        regions,
                        review_reason="render_failure",
                    )
            except (ValueError, RuntimeError, OSError) as exc:
                append_fn(self.report["render_errors"], f"Lát {page_index + 1}: khôi phục thất bại: {detail_fn(exc)[:150]}")
                return False, objs
            self.report["restored_regions"] += len(regions)
            for obj in objs:
                oid = str(obj["id"])
                guard = guards.get(oid) or "render_failure"
                self._append_page_capped(self.report["review_list"], {
                    "page": page_index + 1, "id": obj["id"], "guard": guard,
                    "reason": f"Bản dịch không vừa vùng chữ ({guard}); đã giữ ảnh gốc và bản dịch để chỉnh sửa",
                })
            return True, objs

        async def render_current_page():
            for conflict_attempt in range(4):
                page = self._manifest()["pages"][page_index]
                try:
                    return await asyncio.to_thread(
                        render_page, _render_request_from_page(chapter_id, page_index, page))
                except HTTPException as exc:
                    if exc.status_code != 409 or conflict_attempt == 3:
                        raise
                    await asyncio.sleep(0.05 * (conflict_attempt + 1))

        def restore_candidates(result):
            if not isinstance(result, dict):
                return []
            skipped = [str(oid) for oid in result.get("skipped_objects") or []]
            issues = result.get("layout_issue_types") or {}
            page = self._manifest()["pages"][page_index]
            for obj in page.get("text_objects") or []:
                if not isinstance(obj, dict):
                    continue
                oid = str(obj.get("id") or "")
                if (issues.get(oid) in ("balloon_overset", "placement_overset")
                        and obj.get("auto_generated") and obj.get("translation")
                        and obj.get("translation") == obj.get("auto_translation")
                        and oid not in skipped):
                    skipped.append(oid)
            return skipped

        attempt = 0
        while attempt <= restore_attempts:
            page = self._manifest()["pages"][page_index]
            try:
                result = await render_current_page()
                skipped = restore_candidates(result)
                if not skipped:
                    return
                ok, objs = await restore_skipped(skipped, (result or {}).get("layout_issue_types"))
                if not ok or not objs:
                    return
                if attempt == restore_attempts:
                    page = self._manifest()["pages"][page_index]
                    rerender = await render_current_page()
                    rerender_skipped = restore_candidates(rerender)
                    if not rerender_skipped:
                        return
                    rerender_issues = (rerender or {}).get("layout_issue_types") or {}
                    final_ok, final_objs = await restore_skipped(rerender_skipped, rerender_issues)
                    if final_ok and final_objs:
                        page = self._manifest()["pages"][page_index]
                        final_res = await render_current_page()
                        rem = restore_candidates(final_res)
                        final_issues = (final_res or {}).get("layout_issue_types") or {}
                        for oid in rem:
                            guard = str(final_issues.get(str(oid)) or "render_failure")
                            self._append_page_capped(self.report["review_list"], {
                                "page": page_index + 1, "id": str(oid), "guard": guard,
                                "reason": f"Bản dịch không vừa vùng chữ ({guard}); đã hết lần thử lại — chưa giữ ảnh gốc",
                            })
                    elif not final_ok:
                        for oid in rerender_skipped:
                            guard = str(rerender_issues.get(str(oid)) or "render_failure")
                            self._append_page_capped(self.report["review_list"], {
                                "page": page_index + 1, "id": str(oid), "guard": guard,
                                "reason": f"Bản dịch không vừa vùng chữ ({guard}); đã hết lần thử lại — chưa giữ ảnh gốc",
                            })
                    return
                attempt += 1
                continue
            except HTTPException as exc:
                detail = detail_fn(exc)
                append_fn(self.report["render_errors"], f"Lát {page_index + 1}: {detail[:200]}")
                failed = failed_pattern.search(detail)
                obj = next((
                    item for item in page.get("text_objects") or []
                    if failed and isinstance(item, dict) and str(item.get("id")) == failed.group(1)
                    and isinstance(item.get("region"), dict)
                ), None)
                if obj is None or attempt == restore_attempts:
                    return
            try:
                await asyncio.to_thread(
                    pipeline.preserve_and_reinpaint,
                    chapter_id,
                    page_index,
                    [dict(obj["region"])],
                    review_reason="render_failure",
                    review_guards={str(obj["id"]): "render_http_error"},
                )
            except (ValueError, RuntimeError, OSError) as exc:
                append_fn(self.report["render_errors"], f"Lát {page_index + 1}: khôi phục thất bại: {detail_fn(exc)[:150]}")
                return
            self.report["restored_regions"] += 1
            attempt += 1
            self._append_page_capped(self.report["review_list"], {
                "page": page_index + 1, "id": obj["id"], "guard": "render_http_error",
                "reason": "Bản dịch không vừa vùng chữ (render_http_error); đã giữ ảnh gốc và bản dịch để chỉnh sửa",
            })

    async def finish(self) -> None:
        from app.editorial_gate import record_chapter_coverage
        from app.routers.export import _preflight_copy
        from app.routers.render_commit import layout_conflict_reviews

        chapter_id = self.job.chapter_id
        with _j("get_manifest_lock", get_manifest_lock)(chapter_id):
            manifest = _j("load_manifest_raw", load_manifest_raw)(chapter_id)
            manifest["workflow"] = {"stage": "review", "page_index": 0}
            if self.chapter_first:
                record_chapter_coverage(manifest, self.report)
            _j("save_manifest_raw", save_manifest_raw)(chapter_id, manifest)
        layout_reviews = layout_conflict_reviews(manifest)
        self.report["render_layout_blockers"] = len(layout_reviews)
        for review in layout_reviews:
            self._append_page_capped(self.report["review_list"], review)
        preflight = _preflight_copy(manifest, require_final_approval=False)
        self.report["editorial_blockers"] = int(preflight.get("blocker_count") or 0)
        blockers = preflight.get("blockers") or []
        self.report["blocker_samples"] = [
            {"kind": item.get("kind"), "page": int(item.get("page_index", 0)) + 1, "reason": item.get("reason")}
            for item in blockers[:10]
        ]
        # Keep exact actionable IDs and geometry instead of losing everything
        # after the tenth sample. Never auto-approve an unresolved region.
        self.report["editorial_blocker_details"] = blockers
        self.report["render_layout_details"] = layout_reviews
        if self.chapter_first:
            # Finalization has no paid work. Close before writing the final
            # report so even a delayed worker cannot consume leftover quota.
            self.job.request_ledger.close_chapter()
        self.report["request_ledger"] = self.job.request_ledger.snapshot()
        key = series_memory.series_key(self.settings.url)
        # A chapter that failed the editorial preflight must not teach the series:
        # its translations can be blank, dropped or still unresolved, and memory
        # learned from an unapproved chapter propagates to every later chapter.
        if (self.report.get("editorial_blockers") or layout_reviews
                or self.report.get("chapter_unchecked_slices") or self.report.get("chapter_recovery_pending")
                or self.report.get("chapter_billing_blocker") or self.report.get("chapter_budget_exceeded")
                or self.report.get("translate_out_of_budget") or self.report.get("chapter_local_qc_pending")):
            self.report["series_memory_deferred"] = (
                f"Chưa học bộ nhớ truyện: {int(self.report['editorial_blockers'])} blocker "
                f"editorial và {len(layout_reviews)} lỗi layout; "
                f"{len(self.report.get('chapter_unchecked_slices') or [])} lát chưa kiểm tra coverage, "
                f"{len(self.report.get('chapter_recovery_pending') or [])} lát chưa phục hồi xong."
            )
        elif key and self._memory is not None:
            snapshot = self._memory.snapshot(settled=False)
            glossary = self.report.get("glossary") or {}

            def learn_current(current: dict) -> dict:
                learned = series_memory.learn(
                    current, glossary, snapshot["characters"], snapshot["address"],
                    self.settings.url, self.settings.story_notes,
                )
                return series_memory.learn_typography(learned, manifest.get("pages", []), self.settings.target_lang)

            series_memory.update(key, learn_current)
        output_dir = _j("OUTPUT_DIR", OUTPUT_DIR)
        report_path = output_dir / chapter_id / "ai_mode_report.json"
        self.report["manifest"] = f"data/processed/{chapter_id}/manifest.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(self.report, ensure_ascii=False, indent=1), encoding="utf-8")
        self._progress(1, 1, "Xong")
