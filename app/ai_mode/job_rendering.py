"""Lean AI Mode rendering orchestrator composing checkpoint, clean-rescue, and finish mixins."""
from __future__ import annotations

import asyncio
import threading

from fastapi import HTTPException
from loguru import logger

from app.ai_mode.clean_rescue import recover_uncleaned_translated_regions
from app.ai_mode.job_compat import _j
from app.ai_mode.job_finish import AIModeFinishMixin
from app.ai_mode.job_utils import append_capped, detail
from app.ai_mode.render_checkpoint_mixin import RenderCheckpointMixin, _has_unrecorded_skipped
from app.manifest_utils import (
    get_manifest_lock,
    load_manifest_raw,
    save_manifest_raw,
)
from app.render.identity import _signature_context, _signature_context_full

MAX_PAGE_RENDER_ATTEMPTS = 4


def _page_needs_render(chapter_id: str, page_index: int, manifest: dict,
                       *, size_bands=None, precomputed_fonts_rev=None,
                       precomputed_group_key: str | None = None) -> bool:
    from app.routers.image import _current_rendered_path

    pages = manifest.get("pages") or []
    if not 0 <= page_index < len(pages):
        return False
    pg = pages[page_index]
    if pg.get("skipped"):
        return False
    if _current_rendered_path(chapter_id, page_index, manifest,
                              size_bands=size_bands,
                              precomputed_fonts_rev=precomputed_fonts_rev,
                              precomputed_group_key=precomputed_group_key) is None:
        return True
    # I-R3: a fit failure already recorded as a blocker awaits a human fix,
    # not another render attempt. Only unrecorded skipped/overset objects
    # (e.g. from a legacy render) still need one render pass to record them.
    blocked_ids = {
        str(entry.get("object_id"))
        for entry in pg.get("render_blockers") or []
        if isinstance(entry, dict) and entry.get("object_id")
    }
    unrecorded = [
        str(oid) for oid in pg.get("render_skipped_objects") or []
        if str(oid) not in blocked_ids
    ]
    if unrecorded:
        return True
    return False



class AIModeRenderingMixin(RenderCheckpointMixin, AIModeFinishMixin):
    """Schedules per-group global-seam rendering with fault isolation and attempt caps."""

    def _active_page_total(self) -> int | None:
        try:
            return len(self._active_pages())
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
            return None


    async def render(self) -> None:
        from app.render.global_seam import group_indices as _seam_group_indices

        chapter_id = self.job.chapter_id
        self.report["render_checkpoint"] = {"hits": 0, "adopted": 0, "misses": 0, "saved": 0}
        with self._render_checkpoint_lock():
            self._render_checkpoint_state = None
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

        rendered_groups: set[int] = set()

        async def _run_group(rep_index: int, members: list[int]) -> None:
            nonlocal done
            did_render = False
            try:
                async with gate:
                    self._check_cancel()
                    manifest = self._manifest()
                    _b, _f, _gkeys = _signature_context_full(manifest)
                    if any(_page_needs_render(chapter_id, m, manifest,
                                               size_bands=_b, precomputed_fonts_rev=_f,
                                               precomputed_group_key=_gkeys.get(m))
                           for m in members):
                        # Recover any slice left unprocessed after a transient clean
                        # failure or VM restart before attempting to render the group.
                        from app.config import PROCESSED_DIR as _PROC_DIR
                        pages_live = manifest.get("pages") or []
                        uncleaned_members = [
                            m for m in members
                            if 0 <= m < len(pages_live)
                            and (
                                pages_live[m].get("process_required")
                                or not pages_live[m].get("clean")
                                or not (_j("PROCESSED_DIR", _PROC_DIR) / chapter_id / str(pages_live[m]["clean"])).is_file()
                            )
                        ]
                        if uncleaned_members:
                            try:
                                from app.dependencies import get_pipeline
                                await asyncio.to_thread(
                                    get_pipeline().process_pages,
                                    chapter_id,
                                    uncleaned_members,
                                    workers=1,
                                )
                                manifest = self._manifest()
                                pages_live = manifest.get("pages") or []
                            except Exception as clean_exc:
                                logger.warning(
                                    "Pre-render clean recovery failed for chapter {} slices {}: {}",
                                    chapter_id, uncleaned_members, clean_exc,
                                )
                        # Pre-render rescue must cover slices in a global_seam
                        # group that actually lack text_objects or have
                        # uncleaned/deferred/residue translated boxes; skip
                        # already-clean slices to avoid 113x manifest I/O.
                        for m in members:
                            if m != rep_index:
                                pg_m = pages_live[m] if 0 <= m < len(pages_live) else {}
                                has_objs = bool(pg_m.get("text_objects"))
                                needs_rescue = bool(
                                    pg_m.get("residue_regions")
                                    or pg_m.get("deferred_regions")
                                    or pg_m.get("unverified_regions")
                                    or any(
                                        isinstance(b, dict)
                                        and not b.get("pass1_skip_clean")
                                        and (b.get("deferred_reason") or b.get("safe_to_inpaint") is False)
                                        for b in (pg_m.get("boxes") or [])
                                    )
                                )
                                if not has_objs or needs_rescue:
                                    self._progress(
                                        min(done, total),
                                        total,
                                        f"Đang kiểm tra & làm sạch bổ sung lát {m + 1}/{total}...",
                                    )
                                    if not has_objs:
                                        await asyncio.to_thread(self._ensure_objects, m)
                                    if needs_rescue:
                                        await asyncio.to_thread(self._recover_uncleaned_translated_regions, m)
                        self._progress(
                            min(done, total),
                            total,
                            f"Đang render lát {rep_index + 1}/{total}...",
                        )
                        await self._render_one(rep_index)
                        did_render = True
                        rendered_groups.update(members)
                        # If a multi-member seam group fell back to single-page render
                        # for rep_index, make sure every other member also gets rendered.
                        if len(members) > 1:
                            post_manifest = self._manifest()
                            _pb, _pf, _pgkeys = _signature_context_full(post_manifest)
                            for m in members:
                                if m != rep_index and _page_needs_render(
                                    chapter_id, m, post_manifest,
                                    size_bands=_pb, precomputed_fonts_rev=_pf,
                                    precomputed_group_key=_pgkeys.get(m),
                                ):
                                    await self._render_one(m)
            except (asyncio.CancelledError,):
                raise
            except Exception as exc:
                if type(exc).__name__ == "AIModeCancelled":
                    raise
                # Per-page fault isolation: a transient I/O failure
                # (quota, lock contention) on one page group must not
                # fail the whole chapter. Completed pages stay
                # checkpointed; the failed pages surface as render
                # errors/blockers and a resume re-renders only them.
                for m in members:
                    append_capped(
                        self.report.setdefault("render_errors", []),
                        f"Lát {m + 1}: {type(exc).__name__}: {exc}"[:220],
                    )
                logger.opt(exception=True).warning(
                    "Render group {} failed (isolated): {}", members, type(exc).__name__
                )
            if did_render:
                try:
                    await asyncio.to_thread(self._checkpoint_current_pages, members)
                except Exception as exc:
                    logger.opt(exception=True).warning(
                        "Render checkpoint persist failed for {}: {}", members, type(exc).__name__
                    )
            done += len(members)
            self._progress(min(done, total), total)

        await asyncio.to_thread(self._prepare_render_checkpoint, indices, manifest_snap)
        await asyncio.gather(*(_run_group(rep, members) for rep, members in primary_reps))
        await asyncio.to_thread(self._refresh_render_checkpoint, changed_indices=rendered_groups)
        refreshed_total = self._active_page_total()
        final_total = total if refreshed_total is None else refreshed_total
        self._progress(final_total, final_total)


    def _recover_uncleaned_translated_regions(self, page_index: int) -> None:
        recover_uncleaned_translated_regions(self, page_index)

    async def _render_one(self, page_index: int) -> None:
        from app.routers.export import _render_request_from_page
        from app.routers.render_commit import render_page

        chapter_id = self.job.chapter_id

        def _next_render_attempt() -> int:
            lock = getattr(self, "_attempt_lock", None)
            if lock is None:
                lock = threading.Lock()
                self._attempt_lock = lock
            with lock:
                counts = getattr(self, "_render_attempts", None)
                if counts is None:
                    counts = {}
                    self._render_attempts = counts
                attempt = int(counts.get(page_index, 0)) + 1
                counts[page_index] = attempt
                return attempt

        attempt_num = _next_render_attempt()
        if attempt_num <= MAX_PAGE_RENDER_ATTEMPTS:
            await asyncio.to_thread(self._ensure_objects, page_index)
            await asyncio.to_thread(self._recover_uncleaned_translated_regions, page_index)

        async def render_current_page():
            for conflict_attempt in range(4):
                page = await asyncio.to_thread(lambda: self._manifest()["pages"][page_index])
                try:
                    return await asyncio.to_thread(
                        render_page, _render_request_from_page(chapter_id, page_index, page))
                except HTTPException as exc:
                    if exc.status_code != 409 or conflict_attempt == 3:
                        raise
                    await asyncio.sleep(0.05 * (conflict_attempt + 1))

        def fit_failure_ids(result, page: dict):
            if not isinstance(result, dict):
                return []
            from app.manifest_utils import collect_render_fit_blockers

            blockers = collect_render_fit_blockers(
                result.get("skipped_objects"),
                result.get("layout_issue_types"),
            )
            skipped = [str(oid) for oid in result.get("skipped_objects") or []]
            auto_ids = {
                str(obj.get("id") or "")
                for obj in page.get("text_objects") or []
                if isinstance(obj, dict)
                and obj.get("auto_generated")
                and obj.get("translation")
                and obj.get("translation") == obj.get("auto_translation")
            }
            for b in blockers:
                if b["object_id"] in auto_ids and b["object_id"] not in skipped:
                    skipped.append(b["object_id"])
            return skipped

        async def record_fit_blockers(failed_ids, issue_types) -> None:
            # I-R3: after the final fit round a placement failure is a
            # recorded blocker (slice + object + reason). Source pixels are
            # never restored over the clean image.
            from app.manifest_utils import record_render_fit_blockers

            issues = issue_types or {}
            blocker_payload = [
                {
                    "object_id": str(oid),
                    "reason": str(issues.get(str(oid)) or "render_fit_failed"),
                }
                for oid in failed_ids
            ]
            def _persist_blockers() -> list[dict]:
                mem_page = self._manifest()["pages"][page_index]
                rec = record_render_fit_blockers(
                    mem_page, blocker_payload, page_index=page_index,
                )
                try:
                    with _j("get_manifest_lock", get_manifest_lock)(chapter_id):
                        manifest = _j("load_manifest_raw", load_manifest_raw)(chapter_id)
                        disk_page = manifest["pages"][page_index]
                        if disk_page is not mem_page:
                            rec = record_render_fit_blockers(
                                disk_page, blocker_payload, page_index=page_index,
                            )
                        _j("save_manifest_raw", save_manifest_raw)(chapter_id, manifest)
                        return rec
                except HTTPException as exc:
                    if exc.status_code != 404:
                        raise
                    return rec

            recorded: list[dict] = []
            try:
                recorded = await asyncio.to_thread(_persist_blockers)
            except Exception as exc:
                append_capped(
                    self.report["render_errors"],
                    f"Lát {page_index + 1}: ghi blocker kết xuất thất bại: {detail(exc)[:150]}",
                )
            self.report["render_fit_blockers"] = (
                int(self.report.get("render_fit_blockers") or 0) + len(recorded)
            )
            for entry in recorded:
                guard = entry["reason"]
                self._append_page_capped(self.report["review_list"], {
                    "page": page_index + 1, "id": entry["object_id"], "guard": guard,
                    "reason": (
                        f"Bản dịch không vừa vùng chữ ({guard}); đã ghi blocker "
                        "kết xuất, không giữ ảnh gốc — cần chỉnh bản dịch hoặc vùng chữ"
                    ),
                })

        page = await asyncio.to_thread(lambda: self._manifest()["pages"][page_index])
        if attempt_num > MAX_PAGE_RENDER_ATTEMPTS:
            append_capped(
                self.report["render_errors"],
                f"Lát {page_index + 1}: vượt trần kết xuất ({MAX_PAGE_RENDER_ATTEMPTS} lượt) — đã chặn vòng lặp vô hạn (I-R4).",
            )
            await record_fit_blockers(["_page_render_cap"], {"_page_render_cap": "render_attempt_cap"})
            return
        try:
            result = await render_current_page()
        except HTTPException as exc:
            error_detail = detail(exc)
            append_capped(self.report["render_errors"], f"Lát {page_index + 1}: {error_detail[:200]}")
            header_oid = str((getattr(exc, "headers", None) or {}).get("X-Failed-Object-Id") or "").strip()
            obj = next((
                item for item in page.get("text_objects") or []
                if header_oid and isinstance(item, dict) and str(item.get("id")) == header_oid
            ), None)
            if obj is not None:
                await record_fit_blockers([str(obj["id"])], {str(obj["id"]): "render_http_error"})
            return
        failed_ids = fit_failure_ids(result, page)
        if failed_ids:
            latest_page = await asyncio.to_thread(lambda: self._manifest()["pages"][page_index])
            already_recorded = {
                str(e.get("object_id"))
                for e in (latest_page.get("render_blockers") or [])
                if isinstance(e, dict) and e.get("object_id")
            }
            missing_ids = [oid for oid in failed_ids if str(oid) not in already_recorded]
            if missing_ids:
                await record_fit_blockers(missing_ids, (result or {}).get("layout_issue_types"))
            else:
                issues = (result or {}).get("layout_issue_types") or {}
                self.report["render_fit_blockers"] = (
                    int(self.report.get("render_fit_blockers") or 0) + len(failed_ids)
                )
                for oid in failed_ids:
                    guard = str(issues.get(str(oid)) or "render_fit_failed")
                    self._append_page_capped(self.report["review_list"], {
                        "page": page_index + 1, "id": str(oid), "guard": guard,
                        "reason": (
                            f"Bản dịch không vừa vùng chữ ({guard}); đã ghi blocker "
                            "kết xuất, không giữ ảnh gốc — cần chỉnh bản dịch hoặc vùng chữ"
                        ),
                    })

