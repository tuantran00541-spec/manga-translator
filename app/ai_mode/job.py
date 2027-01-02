from __future__ import annotations

import asyncio
import inspect
import json
import os
import copy
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from app.ai_mode.chapter_flow import ChapterFlowMixin
from app.ai_mode.checkpoint import (
    cleanup_chapter_lock_files,
    expire_render_state,
    expire_repair_state,
    expire_review_state,
    expire_waterfall_state,
    save_job_checkpoint,
)
from app.ai_mode.job_rendering import AIModeRenderingMixin
from app.ai_mode.job_seams import AIModeSeamsMixin
from app.ai_mode.job_utils import MAX_REPORT_ITEMS, detail as _detail
from app.config import OUTPUT_DIR, PROCESSED_DIR, RAW_DIR
from app.image_io import read_image
from app.logging_config import logger
from app.manifest_utils import get_manifest_lock, get_page_lock, load_manifest_raw, save_manifest_raw
from app.parameters import PIPELINE_DEFAULT_WORKERS
from app.security import validate_managed_path
from app.translation.lane_routing import VISION, LaneRoute, LaneRouter
from app.translation.prompt_cache import merge_prompt_cache_with_ledger
from app.translation.request_ledger import RequestLedger, active_ledger

__all__ = ["OUTPUT_DIR"]


STAGES: tuple[tuple[str, str], ...] = (
    ("download", "Tải chương"),
    ("detect", "Dò khung chữ (Kiuyha)"),
    ("translate", "Đọc & dịch chương (Reader-First)"),
    ("clean", "Tách chữ & tẩy nền (CTD + LaMa)"),
    ("review", "QC nền cục bộ"),
    ("render", "Kết xuất ảnh"),
    ("finish", "Hoàn tất"),
)
POLL_SECONDS = 1.0
MAX_RETAINED_JOBS = 16


class AIModeCancelled(Exception):
    pass


class AIModeFailed(Exception):
    pass


@dataclass(frozen=True)
class AIModeSettings:
    url: str
    provider: str
    model: str
    target_lang: str = "vi"
    budget_usd: float = 0.30
    workers: int = PIPELINE_DEFAULT_WORKERS
    story_notes: str = ""
    translate_provider: str | None = None
    translate_model: str | None = None
    chapter_id: str | None = None
    comic_format: str = "manhwa"
    # Explicit series-memory key (project mode). Empty keeps the default
    # AI-mode behaviour: memory keyed by chapter URL.
    series_key: str = ""


@dataclass
class AIModeJob:
    job_id: str
    settings: AIModeSettings
    status: str = "pending"
    stage: str | None = None
    stages: dict[str, dict] = field(default_factory=dict)
    chapter_id: str | None = None
    error: str | None = None
    cost_usd: float | None = 0.0
    report: dict = field(default_factory=dict)
    cancel_requested: bool = False
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    task: asyncio.Task | None = field(default=None, repr=False)
    request_ledger: RequestLedger = field(default_factory=RequestLedger, repr=False)
    runner: Any = field(default=None, repr=False)
    # Bounded auto-resume accounting (4A): persisted in the checkpoint so
    # repeated VM restarts cannot restart a job forever.
    auto_resume_attempts: int = 0
    auto_resume_blocked: str | None = None


def pipeline_fix(chapter_id: str, page_index: int, rects: list) -> None:
    from app.dependencies import pipeline

    pipeline.apply_review_fixes(chapter_id, page_index, repaint=list(rects))


class AIModeRunner(ChapterFlowMixin, AIModeSeamsMixin, AIModeRenderingMixin):
    def __init__(
        self,
        job: AIModeJob,
        provider,
        api_key: str,
        *,
        translate_provider=None,
        translate_api_key: str = "",
    ):
        self.job = job
        self.provider = provider
        self.api_key = api_key
        self.translate_provider = translate_provider
        self.translate_api_key = translate_api_key or ""
        vision_route = LaneRoute(provider, str(job.settings.model or ""), api_key)
        if translate_provider is not None and job.settings.translate_model:
            text_route = LaneRoute(
                translate_provider, str(job.settings.translate_model), self.translate_api_key or api_key
            )
            # Explicit Pass-2 lane: swaps of the vision lane must not touch it.
            self.lane_router = LaneRouter(vision_route, text_route)
        else:
            # No Pass-2 lane configured: the text lane is implicit and must
            # follow the vision lane (LaneRouter mirrors text when text=None;
            # passing vision_route as text would mark it "explicit" and freeze
            # it at the start route after a mid-job vision swap).
            self.lane_router = LaneRouter(vision_route)
        self._rescue_lock = threading.Lock()
        self._attempt_lock = threading.Lock()
        self._render_checkpoint_lock_obj = threading.Lock()
        self._render_checkpoint_state: dict | None = None
        self._hybrid_rescue_calls = 0
        self._render_attempts: dict[int, int] = {}
        self.settings = job.settings
        self.report = job.report
        # Error lists carried from a resumed checkpoint survive init;
        # stages append to them instead of restarting from empty.
        _carried_errors = {
            key: list(self.report.get(key) or [])
            for key in ("qc_errors", "chapter_local_qc_pending", "translate_errors", "waterfall_blockers", "render_errors", "clean_errors")
        }
        self.report.update({
            "page_numbering": "1-based",
            "repainted_regions": 0, "repaint_pages": [], "qc_flagged": 0, "qc_errors": [],
            "translated": 0, "unreadable": 0, "review_flags": 0, "translate_errors": [], "render_errors": [], "clean_errors": [],
            "editorial_blockers": 0, "editorial_blocker_details": [], "blocker_samples": [], "source_lang": None,
            "restored_regions": 0, "review_list": [], "repaint_retried": 0, "residue_left": [],
            "render_fit_blockers": 0, "render_layout_blockers": 0, "render_layout_details": [],
            "finish_blockers": [], "finish_blocked": False,
            "i_t2_dropped": 0, "overlaps_dropped": 0, "geometry_fragments_dropped": 0,
            "duplicated_leading_trimmed": 0, "hallucinations_blocked": 0,
            "intentional_blanks": 0, "blanks_settled": 0, "balloon_objects_merged": 0,
            "seam_copies": 0, "seam_mirrors_created": 0,
            "clean_rescue_ai": 0, "clean_rescue_lama": 0,
            "execution_mode": "reader_first",
            "routes": self.lane_router.snapshot(),
            "secondary_translation_policy": "", "polish_policy": "",
            "setting": "", "characters": [], "address": [], "glossary": {},
            "waterfall": {}, "waterfall_l0": {}, "waterfall_blockers": [],
            "postprocess_tools": {}, "prompt_cache": {}, "request_ledger": {},
            "review_sheets": [], "review_strategy": "", "series_memory_deferred": "",
            "chapter_budget_exceeded": False, "budget_warning": False, "qc_error_count": 0, "render_error_count": 0, "chapter_local_qc_pending": [],
            "chapter_recovery_pending": [], "chapter_requests_remaining": 0,
            "chapter_requests_used": 0, "chapter_unchecked_slices": [],
            "manifest": "",
        })
        for _key, _carried in _carried_errors.items():
            if _carried:
                self.report[_key] = _carried
        self._report_page_counts: dict[tuple[int, int], int] = {}
        self._memory = None
        self._series: dict | None = None
        self._slice_total: int | None = None
        self._parallel_clean_job_id: str | None = None
        self._parallel_clean_pending: list[int] = []

    def apply_route(
        self,
        role: str,
        provider,
        model: str,
        api_key: str,
        *,
        fallback_provider=None,
        fallback_model: str | None = None,
        fallback_api_key: str = "",
        clear_fallback: bool = False,
        source: str = "route_endpoint",
    ) -> dict:
        """Swap one lane mid-job; applies to the next physical request."""
        fallback = None
        if fallback_provider is not None and fallback_model:
            fallback = LaneRoute(fallback_provider, str(fallback_model), fallback_api_key or api_key)
        event = self.lane_router.set_route(
            role,
            LaneRoute(provider, str(model), api_key),
            fallback=fallback,
            clear_fallback=clear_fallback,
            source=source,
        )
        normalized = str(role or "").strip().lower()
        if normalized in (VISION, "pass1", "pass_1", "primary"):
            self.provider = provider
            self.api_key = api_key
            self.settings = replace(self.settings, provider=str(provider.id), model=str(model))
        else:
            self.translate_provider = provider
            self.translate_api_key = api_key
            self.settings = replace(
                self.settings, translate_provider=str(provider.id), translate_model=str(model)
            )
        self.job.settings = self.settings
        if getattr(provider, "tracks_cost", False):
            if self.job.cost_usd is None:
                self.job.cost_usd = 0.0
            # Budget limits were frozen at chapter configure time from the
            # start lanes; a swap to a paid lane must enable enforcement.
            self.job.request_ledger.upgrade_cost_tracking(
                provider_id=str(provider.id), model=str(model),
            )
        self.report["routes"] = self.lane_router.snapshot()
        self.job.updated_at = time.time()
        save_job_checkpoint(self.job)
        return event

    def routes_snapshot(self) -> dict:
        return self.lane_router.snapshot()

    def _append_page_capped(self, items: list, value: dict) -> None:
        page = int(value.get("page") or 0)
        key = (id(items), page)
        if self._report_page_counts.get(key, 0) >= MAX_REPORT_ITEMS:
            return
        self._report_page_counts[key] = self._report_page_counts.get(key, 0) + 1
        items.append(value)

    def _check_cancel(self) -> None:
        if self.job.cancel_requested:
            raise AIModeCancelled()

    def _progress(self, done: int, total: int, detail: str | None = None, stage: str | None = None) -> None:
        state = self.job.stages[stage or self.job.stage]
        state["done"], state["total"] = int(done), int(total)
        if detail is not None:
            state["detail"] = detail
        self.job.updated_at = time.time()

    def _manifest(self) -> dict:
        with get_manifest_lock(self.job.chapter_id):
            return load_manifest_raw(self.job.chapter_id)

    def _active_pages(self) -> list[int]:
        return [
            index for index, page in enumerate(self._manifest().get("pages", []))
            if isinstance(page, dict) and not page.get("skipped")
        ]

    def _classify_auto_comic_format(self, raw_paths: list[Path]) -> str | None:
        from app.ai_mode.format_classifier import classify_comic_format_with_vision

        return classify_comic_format_with_vision(
            raw_paths,
            self.provider,
            self.settings.model,
            self.api_key,
        )

    async def download(self) -> None:
        comic_format = getattr(self.settings, "comic_format", "manhwa") or "manhwa"
        format_classifier = (
            self._classify_auto_comic_format
            if str(comic_format).strip().lower() == "auto"
            else None
        )
        if self.settings.chapter_id:
            self.job.chapter_id = str(self.settings.chapter_id)
            chapter_id = self.job.chapter_id
            if (PROCESSED_DIR / chapter_id / "manifest.json").is_file():
                manifest = await asyncio.to_thread(self._manifest)
                self._progress(1, 1, f"{len(manifest.get('pages') or [])} lát")
                return
            if (RAW_DIR / chapter_id / "download_state.json").is_file():
                # Partial download from an interrupted/failed run: fetch
                # only the missing pages, then build the manifest (4A).
                from app.dependencies import get_pipeline

                self._progress(0, 1, "Đang tải tiếp phần ảnh còn thiếu")
                resume_kwargs: dict[str, Any] = {
                    "workers": self.settings.workers,
                    "comic_format": comic_format,
                }
                if format_classifier is not None:
                    resume_kwargs["format_classifier"] = format_classifier
                manifest = await asyncio.to_thread(
                    get_pipeline().resume_download_chapter,
                    chapter_id,
                    **resume_kwargs,
                )
                self._progress(1, 1, f"{len(manifest.get('pages') or [])} lát")
                return
            if self.settings.url:
                # Killed before download_state.json existed (e.g. during
                # URL extraction): restart the fetch into the same
                # chapter id so the checkpoint stays resumable (4A review).
                from app.routers.chapters import create_chapter
                from app.schemas import ChapterRequest

                self._progress(0, 1, "Đang tải ảnh từ nguồn")
                create_kwargs: dict[str, Any] = {"chapter_id": chapter_id}
                if format_classifier is not None:
                    create_kwargs["format_classifier"] = format_classifier
                manifest = await asyncio.to_thread(
                    create_chapter,
                    ChapterRequest(
                        url=self.settings.url,
                        workers=self.settings.workers,
                        comic_format=comic_format,
                    ),
                    **create_kwargs,
                )
                self._progress(1, 1, f"{len(manifest.get('pages') or [])} lát")
                return
            manifest = await asyncio.to_thread(self._manifest)
            self._progress(1, 1, f"{len(manifest.get('pages') or [])} lát")
            return
        from app.routers.chapters import _allocate_chapter_id, create_chapter
        from app.schemas import ChapterRequest

        self._progress(0, 1, "Đang tải ảnh từ nguồn")
        # Allocate the chapter id BEFORE downloading and persist a
        # checkpoint immediately: a crash or partial download then
        # leaves a resumable job instead of orphaned raw pages (4A).
        chapter_id = await asyncio.to_thread(_allocate_chapter_id)
        self.job.chapter_id = chapter_id
        (PROCESSED_DIR / chapter_id).mkdir(parents=True, exist_ok=True)
        save_job_checkpoint(self.job)
        create_kwargs: dict[str, Any] = {"chapter_id": chapter_id}
        if format_classifier is not None:
            create_kwargs["format_classifier"] = format_classifier
        manifest = await asyncio.to_thread(
            create_chapter,
            ChapterRequest(
                url=self.settings.url,
                workers=self.settings.workers,
                comic_format=comic_format,
            ),
            **create_kwargs,
        )
        self.job.chapter_id = str(manifest["chapter_id"])
        self._progress(1, 1, f"{len(manifest.get('pages') or [])} lát")

    async def detect(self) -> None:
        """Fast Kiuyha-only detection pass (0 CTD, 0 LaMa) before Reader-First."""
        indices = self._active_pages()
        if not indices:
            self._progress(0, 0, "Không có lát nào cần dò khung")
            return
        manifest = self._manifest()
        pages = manifest.get("pages") or []
        from app.dependencies import get_pipeline
        from app.manifest_utils import stale_clean_by_fingerprint
        from app.page_processing import (
            compute_clean_pipeline_fingerprint,
            compute_detect_pipeline_fingerprint,
        )
        from app.pipelines import resolve_pipeline_profile

        pipeline = get_pipeline()
        profile = resolve_pipeline_profile(manifest)
        active_detector = pipeline.detector_for_profile(profile.detector)
        current_fp = compute_clean_pipeline_fingerprint(active_detector, pipeline.inpainter)
        detect_fp = compute_detect_pipeline_fingerprint(active_detector)
        stale_fp = set(stale_clean_by_fingerprint(manifest, current_fp))
        pending_indices = [
            idx for idx in indices
            if not (
                0 <= idx < len(pages)
                and (
                    (
                        pages[idx].get("detect_fast_done")
                        and pages[idx].get("detect_pipeline_fingerprint") == detect_fp
                    )
                    or (
                        pages[idx].get("clean")
                        and not pages[idx].get("process_required")
                        and idx not in stale_fp
                        and (PROCESSED_DIR / self.job.chapter_id / str(pages[idx]["clean"])).is_file()
                    )
                )
            )
        ]
        if not pending_indices:
            self._progress(len(indices), len(indices), f"Đã giữ lại khung của {len(indices)} lát")
            return
        already_done = len(indices) - len(pending_indices)
        completed_count = 0
        progress_lock = threading.Lock()

        def _on_detected(_page_idx: int) -> None:
            nonlocal completed_count
            with progress_lock:
                completed_count += 1
                self._progress(already_done + completed_count, len(indices), "Dò khung chữ (Kiuyha)")

        self._progress(already_done, len(indices), "Dò khung chữ (Kiuyha)")
        await asyncio.to_thread(
            pipeline.detect_pages,
            self.job.chapter_id,
            pending_indices,
            workers=self.settings.workers,
            progress_callback=_on_detected,
            cancel_check=lambda: self.job.cancel_requested,
        )
        self._check_cancel()

    async def _start_parallel_clean(self, pending_indices: list[int]) -> str | None:
        """Start background clean immediately after Pass 1 so it overlaps Pass 2.

        MANGA_PARALLEL_CLEAN=0 disables the overlap (clean then runs in its
        normal stage after translate): on low-RAM hosts the overlap holds
        detector+CTD+LaMa sessions plus Pass-2 state at once and thrashes
        (live 2026-12-27: RSS 5.48GB, IO pressure 98%, API dead 20+ min on
        a 6GB cell). Default stays on; production behavior unchanged.
        """
        if os.getenv("MANGA_PARALLEL_CLEAN", "1").strip().lower() in ("0", "false", "no", "off"):
            return None
        if not pending_indices or self.job.cancel_requested:
            return None
        from app.page_processing_jobs import ChapterProcessingBusy, ChapterProcessingJobManager
        from app.routers.chapters import chapter_processing_jobs

        try:
            extra_kw: dict = {}
            if isinstance(chapter_processing_jobs, ChapterProcessingJobManager):
                extra_kw["cancel_check"] = lambda: self.job.cancel_requested
            snapshot = chapter_processing_jobs.start(
                self.job.chapter_id,
                page_indices=pending_indices,
                workers=self.settings.workers,
                **extra_kw,
            )
            self._parallel_clean_job_id = snapshot["job_id"]
            self._parallel_clean_pending = list(pending_indices)
            logger.info(
                "Chapter {} started parallel clean ({} pages) overlapping Pass 2",
                self.job.chapter_id,
                len(pending_indices),
            )
            return self._parallel_clean_job_id
        except ChapterProcessingBusy:
            return None


    async def _await_clean_job(
        self, job_id, indices, pending_indices, *, already_clean, idle_detail=None
    ) -> None:
        """Poll a chapter-processing clean job to completion (shared by the
        prestarted parallel-clean branch and the normal clean branch)."""
        from app.routers.chapters import chapter_processing_jobs

        while True:
            snapshot = chapter_processing_jobs.snapshot(job_id)
            staged = int(snapshot.get("staged") or 0)
            detail = (
                f"Đã xử lý cục bộ {staged} lát · đang chờ AI tẩy nền"
                if staged > 0
                else idle_detail
            )
            self._progress(already_clean + snapshot["completed"], len(indices), detail)
            if snapshot["status"] in {"completed", "completed_with_errors", "failed", "cancelled"}:
                break
            await asyncio.sleep(POLL_SECONDS)
        self._check_cancel()
        if snapshot["status"] == "failed":
            errors = "; ".join(str(item.get("message")) for item in snapshot.get("errors") or [])
            raise AIModeFailed(f"Tẩy nền thất bại: {errors or 'lỗi không xác định'}")
        if snapshot["status"] == "completed_with_errors":
            # Mirror render's isolation (4A): committed pages proceed,
            # failed pages stay process_required and surface as
            # clean_errors blockers; a resume re-cleans only them.
            clean_errors = self.report.setdefault("clean_errors", [])
            for item in snapshot.get("errors") or []:
                if len(clean_errors) >= MAX_REPORT_ITEMS:
                    break
                page_index = item.get("page_index")
                label = f"Lát {int(page_index) + 1}" if isinstance(page_index, int) else "Tẩy nền"
                clean_errors.append(
                    f"{label}: {item.get('error_type') or 'Error'}: {item.get('message') or ''}"[:220]
                )
            logger.warning(
                "Chapter {} clean finished with {} page error(s) (isolated): {}",
                self.job.chapter_id,
                len(snapshot.get("failed_indices") or []),
                snapshot.get("failed_indices"),
            )
        if pending_indices:
            await asyncio.to_thread(self._prepare_balloons_and_bounds, pending_indices)
        self._check_cancel()

    async def clean(self) -> None:
        from app.page_processing_jobs import ChapterProcessingBusy, ChapterProcessingJobManager
        from app.routers.chapters import chapter_processing_jobs

        indices = self._active_pages()
        if not indices:
            self._progress(0, 0, "Không có lát nào cần tẩy nền")
            return

        # If Pass 1 already launched clean in parallel with Pass 2, attach to
        # that running/finished background job instead of starting a new one.
        prestarted_job_id = self._parallel_clean_job_id
        prestarted_pending = list(self._parallel_clean_pending)
        self._parallel_clean_job_id = None
        self._parallel_clean_pending = []
        if prestarted_job_id:
            pending_indices = prestarted_pending or indices
            already_clean = max(0, len(indices) - len(pending_indices))
            await self._await_clean_job(
                prestarted_job_id,
                indices,
                pending_indices,
                already_clean=already_clean,
                idle_detail="Đang hoàn tất tẩy nền song song",
            )
            return
        manifest = self._manifest()
        pages = manifest.get("pages") or []
        from app.dependencies import get_pipeline
        from app.manifest_utils import stale_clean_by_fingerprint
        from app.page_processing import compute_clean_pipeline_fingerprint

        pipeline = get_pipeline()
        # The recorded fingerprint uses the per-profile detector
        # (_process_page), so the comparison must use the same one or
        # every committed manga page looks stale on resume (4A review).
        from app.pipelines import resolve_pipeline_profile

        profile = resolve_pipeline_profile(manifest)
        current_fp = compute_clean_pipeline_fingerprint(
            pipeline.detector_for_profile(profile.detector), pipeline.inpainter
        )
        stale_fp = set(stale_clean_by_fingerprint(manifest, current_fp))
        pending_indices = [
            idx for idx in indices
            if not (
                0 <= idx < len(pages)
                and pages[idx].get("clean")
                and not pages[idx].get("process_required")
                and idx not in stale_fp
                and (PROCESSED_DIR / self.job.chapter_id / str(pages[idx]["clean"])).is_file()
            )
        ]
        if not pending_indices:
            self._progress(len(indices), len(indices), f"Đã giữ lại {len(indices)} lát đã tẩy nền")
            return
        already_clean = len(indices) - len(pending_indices)
        # Another flow may hold the chapter's processing slot with a
        # different page set: wait for it to finish, then start ours.
        # Reuse is only sound when the active job covers our pages.
        snapshot = None
        for _attempt in range(4):
            try:
                extra_kw: dict = {}
                if isinstance(chapter_processing_jobs, ChapterProcessingJobManager):
                    extra_kw["cancel_check"] = lambda: self.job.cancel_requested
                snapshot = chapter_processing_jobs.start(
                    self.job.chapter_id,
                    page_indices=pending_indices,
                    workers=self.settings.workers,
                    **extra_kw,
                )
                break
            except ChapterProcessingBusy as busy:
                busy_id = busy.snapshot["job_id"]
                while True:
                    busy_snapshot = chapter_processing_jobs.snapshot(busy_id)
                    if busy_snapshot["status"] in {"completed", "completed_with_errors", "failed", "cancelled"}:
                        break
                    self._check_cancel()
                    await asyncio.sleep(POLL_SECONDS)
                # The other job may have cleaned some of our pages.
                manifest = self._manifest()
                pages = manifest.get("pages") or []
                stale_fp = set(stale_clean_by_fingerprint(manifest, current_fp))
                pending_indices = [
                    idx for idx in indices
                    if not (
                        0 <= idx < len(pages)
                        and pages[idx].get("clean")
                        and not pages[idx].get("process_required")
                        and idx not in stale_fp
                        and (PROCESSED_DIR / self.job.chapter_id / str(pages[idx]["clean"])).is_file()
                    )
                ]
                if not pending_indices:
                    self._progress(len(indices), len(indices), f"Đã giữ lại {len(indices)} lát đã tẩy nền")
                    return
                already_clean = len(indices) - len(pending_indices)
        if snapshot is None:
            raise AIModeFailed("Tẩy nền thất bại: chương đang bận xử lý tập trang khác")
        await self._await_clean_job(
            snapshot["job_id"],
            indices,
            pending_indices,
            already_clean=already_clean,
        )

    def _images(self, page_index: int, second_key: str, second_root) -> tuple:
        page = self._manifest()["pages"][page_index]
        chapter_id = self.job.chapter_id
        original = read_image(validate_managed_path(page["original"], RAW_DIR / chapter_id))
        other = read_image(validate_managed_path(page[second_key], second_root / chapter_id))
        return original, other

    def _in_core(self, page_index: int, boxes) -> tuple:
        core = self._manifest()["pages"][page_index].get("stitch_core")
        if not isinstance(core, dict):
            return tuple(boxes)
        try:
            top, bottom = int(core["core_y1"]), int(core["core_y2"])
        except (KeyError, TypeError, ValueError):
            return tuple(boxes)
        return tuple(box for box in boxes if top <= (box[1] + box[3]) / 2 < bottom)

    def _page_boxes(self, page_index: int, *, for_repaint: bool = False) -> list[tuple[int, int, int, int]]:
        from app.region_policy import geometry_in_preserve_regions

        page = self._manifest()["pages"][page_index]
        boxes = page.get("boxes") or []
        return [
            (int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"]))
            for b in boxes
            if isinstance(b, dict)
            and not b.get("removed")
            and not (
                for_repaint
                and (
                    not b.get("safe_to_inpaint")
                    or b.get("deferred_reason")
                    or b.get("overlap_context_only")
                    or geometry_in_preserve_regions(page, b)
                )
            )
            and all(k in b for k in ("x1", "y1", "x2", "y2"))
        ]

    def _still_reading(self, page_index: int, rects: list) -> list:
        from app.detector.ctd_mask import still_reads

        clean = self._images(page_index, "clean", PROCESSED_DIR)[1]
        return [rect for rect in rects if still_reads(clean, tuple(int(v) for v in rect))]

    async def _verify_repaint(self, page_index: int, rects: list) -> None:
        from app.inpaint.cleanup_verification import verify_cleanup

        chapter_id = self.job.chapter_id
        coord_keys = ("x1", "y1", "x2", "y2")

        def inspect(targets):
            with get_page_lock(chapter_id, page_index):
                page = self._manifest()["pages"][page_index]
                revision = int(page.get("clean_revision") or 0)
                return self._still_reading(page_index, targets), revision

        left, revision = await asyncio.to_thread(inspect, rects)
        if left:
            self.report["repaint_retried"] += len(left)
            await asyncio.to_thread(pipeline_fix, chapter_id, page_index, left)
            left, revision = await asyncio.to_thread(inspect, rects)

        def persist():
            with get_page_lock(chapter_id, page_index), get_manifest_lock(chapter_id):
                manifest = load_manifest_raw(chapter_id)
                page = manifest["pages"][page_index]
                if int(page.get("clean_revision") or 0) != revision:
                    raise RuntimeError("Clean image changed during residue verification")
                original = read_image(validate_managed_path(page["original"], RAW_DIR / chapter_id))
                clean = read_image(validate_managed_path(page["clean"], PROCESSED_DIR / chapter_id))
                checked = {tuple(map(int, rect)) for rect in rects}
                evidence = dict(page, residue_regions=[])
                compared = verify_cleanup(evidence, original, clean, page.get("preserve_regions") or [])
                remaining = {}
                for rect in left:
                    remaining[tuple(map(int, rect))] = {
                        **dict(zip(coord_keys, map(int, rect))),
                        "reason": "post_repaint_residue",
                    }
                compared_box_ids = {
                    str(b.get("id"))
                    for b in page.get("boxes") or []
                    if isinstance(b, dict) and b.get("id")
                    and tuple(int(b.get(k, -1)) for k in coord_keys) in compared
                }
                for region in page.get("residue_regions") or []:
                    coords = tuple(region.get(k) for k in coord_keys)
                    reason = str(region.get("reason") or "")
                    if reason == "retained_source_ink_outside_box" and evidence["residue_checked"]:
                        # verify_cleanup already re-evaluated the annulus for
                        # every compared box; do not lock stale outside_box
                        # entries forever once repainted clean.
                        if coords in checked or str(region.get("box_id") or "") in compared_box_ids:
                            continue
                    if (
                        coords not in checked
                        or not evidence["residue_checked"]
                        or (reason == "retained_source_ink" and coords not in compared)
                    ):
                        remaining[coords] = region
                for region in evidence["residue_regions"]:
                    remaining[tuple(region[k] for k in coord_keys)] = region
                page.update(
                    residue_regions=list(remaining.values()),
                    residue_checked=evidence["residue_checked"],
                    cleanup_verified=evidence["cleanup_verified"] and not remaining,
                    needs_review=bool(evidence["needs_review"] or remaining),
                )
                save_manifest_raw(chapter_id, manifest)
                return [coords for coords in remaining if coords in checked]

        for rect in await asyncio.to_thread(persist):
            self._append_page_capped(self.report["residue_left"], {"page": page_index + 1, "rect": list(rect)})

    async def review(self) -> None:
        await self.chapter_local_review()

    async def translate(self) -> None:
        await self.chapter_waterfall_translate()


def report_has_blockers(report: dict) -> bool:
    """Blocker verdict for a finished job (S3 + bug10a).

    qc/render errors are blockers like translate/clean errors. Budget is
    NOT: chapter_flow runs with enforce_budget=False (budget = warning),
    so translate_out_of_budget / chapter_budget_exceeded alone must not
    flip a clean chapter to completed_with_blockers -- real damage from
    running out of budget already surfaces as editorial/translate errors.
    Policy-pending items (title_policy_pending) and local-QC queues
    (chapter_local_qc_pending) are tracked separately in blocker_ledger
    and never inflate hard blocker status.
    """
    from app.blocker_ledger import _POLICY_KINDS

    waterfall = report.get("waterfall") if isinstance(report.get("waterfall"), dict) else {}
    hard_finish = [
        b for b in (report.get("finish_blockers") or [])
        if not (isinstance(b, dict) and str(b.get("kind") or "") in _POLICY_KINDS)
    ]
    return bool(
        report.get("editorial_blockers")
        or hard_finish
        or report.get("render_fit_blockers")
        or report.get("render_layout_blockers")
        or report.get("translate_errors")
        or report.get("clean_errors")
        or report.get("qc_errors")
        or report.get("render_errors")
        or report.get("waterfall_blockers")
        or waterfall.get("blockers")
        or report.get("chapter_billing_blocker")
        or report.get("chapter_unchecked_slices")
        or report.get("chapter_recovery_pending")
    )


def budget_warning_from_ledger(ledger_snapshot: dict, budget_usd: float) -> bool:
    """Warning-only budget signal, decoupled from enforcement (bug10a)."""
    try:
        committed = float(ledger_snapshot.get("budget_committed_usd") or 0.0)
        budget = float(budget_usd or 0.0)
    except (TypeError, ValueError):
        return False
    return bool(budget > 0 and committed > budget + 1e-12)


class AIModeJobManager:
    def __init__(self, runner_factory=AIModeRunner):
        self._jobs: dict[str, AIModeJob] = {}
        self._runner_factory = runner_factory

    @staticmethod
    def _is_active(job: AIModeJob) -> bool:
        # L4 zombie: cancel() flips status to "cancelled" immediately but
        # the task may still be inside a stage holding the chapter/GPU.
        # Until the task actually ends the job still occupies the slot.
        if job.status in {"pending", "running"}:
            return True
        return bool(job.cancel_requested and job.task is not None and not job.task.done())

    def active_job(self) -> AIModeJob | None:
        return next((job for job in self._jobs.values() if self._is_active(job)), None)

    def start(
        self,
        settings: AIModeSettings,
        *,
        provider,
        api_key: str,
        on_finish=None,
        translate_provider=None,
        translate_api_key: str = "",
        ledger_carry: dict | None = None,
        route_updates: dict | None = None,
        report_carry: dict | None = None,
        auto_resume_attempts: int = 0,
    ) -> dict:
        if self.active_job() is not None:
            raise RuntimeError("An A.I mode job is already running")
        self._prune()
        job = AIModeJob(job_id=uuid.uuid4().hex, settings=settings)
        job.auto_resume_attempts = int(auto_resume_attempts or 0)
        if isinstance(report_carry, dict):
            for key in ("qc_errors", "chapter_local_qc_pending", "translate_errors", "waterfall_blockers", "render_errors", "clean_errors"):
                carried = report_carry.get(key)
                if isinstance(carried, list) and carried:
                    job.report[key] = list(carried)
            carried_p15 = report_carry.get("pass15_save") or report_carry.get("pass15")
            if isinstance(carried_p15, dict) and carried_p15:
                job.report["pass15_save"] = dict(carried_p15)
        job.stages = {
            key: {"label": label, "status": "pending", "done": 0, "total": 0, "detail": "", "elapsed_s": None}
            for key, label in STAGES
        }
        tracks_cost = bool(provider.tracks_cost) or bool(
            getattr(translate_provider, "tracks_cost", False)
        )
        if not tracks_cost:
            job.cost_usd = None
        if ledger_carry:
            job.request_ledger.seed_from_snapshot(ledger_carry)
            if tracks_cost:
                job.cost_usd = job.request_ledger.known_cost()
        job.request_ledger.seal_until_plan()
        self._jobs[job.job_id] = job
        try:
            runner = self._runner_factory(
                job, provider, api_key,
                translate_provider=translate_provider,
                translate_api_key=translate_api_key,
            )
        except TypeError:
            runner = self._runner_factory(job, provider, api_key)
        job.runner = runner
        if route_updates and hasattr(runner, "apply_route"):
            for role, update in route_updates.items():
                if isinstance(update, dict) and update.get("provider") is not None:
                    runner.apply_route(
                        role,
                        update["provider"],
                        str(update.get("model") or ""),
                        str(update.get("api_key") or ""),
                        fallback_provider=update.get("fallback_provider"),
                        fallback_model=update.get("fallback_model"),
                        fallback_api_key=str(update.get("fallback_api_key") or ""),
                        clear_fallback=bool(update.get("clear_fallback")),
                        source="resume_checkpoint",
                    )
        job.task = asyncio.get_running_loop().create_task(self._run(job, runner, on_finish))
        return self.snapshot(job.job_id)

    async def _run(self, job: AIModeJob, runner, on_finish=None) -> None:
        if job.cancel_requested:
            # Stop landed between start() and the task's first step (L4):
            # never overwrite "cancelled" with "running" and run stages.
            job.status = "cancelled"
            job.request_ledger.close_chapter()
            job.updated_at = time.time()
            save_job_checkpoint(job)
            if on_finish is not None:
                try:
                    await asyncio.to_thread(on_finish, job)
                except Exception as exc:
                    logger.warning("A.I mode finish hook failed: {}", type(exc).__name__)
            return
        job.status = "running"
        ledger_token = active_ledger.set(job.request_ledger)
        try:
            for key, _label in STAGES:
                if job.cancel_requested:
                    raise AIModeCancelled()
                job.stage = key
                job.stages[key]["status"] = "running"
                started = job.updated_at = time.time()
                save_job_checkpoint(job)
                try:
                    await getattr(runner, key)()
                finally:
                    job.stages[key]["elapsed_s"] = round(time.time() - started, 1)
                if job.cancel_requested:
                    raise AIModeCancelled()
                job.stages[key]["status"] = "done"
                job.updated_at = time.time()
                save_job_checkpoint(job)
            report = runner.__dict__.get("report") or {}
            report["qc_error_count"] = len(report.get("qc_errors") or [])
            report["render_error_count"] = len(report.get("render_errors") or [])
            report["budget_warning"] = bool(
                report.get("translate_out_of_budget")
                or report.get("chapter_budget_exceeded")
                or budget_warning_from_ledger(
                    job.request_ledger.snapshot(), job.settings.budget_usd)
            )
            has_blockers = report_has_blockers(report)
            # Hard deliverable invariant: a chapter with active pages MUST NEVER
            # be reported as completed/completed_with_blockers when any rendered
            # output PNG is missing from OUTPUT_DIR/<chapter_id>/ (prevents
            # 0-output "done" chapters after VM restarts or isolated render crashes).
            from app.ai_mode.job_finish import missing_rendered_output_pages
            expected_out, missing_out = (
                await asyncio.to_thread(missing_rendered_output_pages, job.chapter_id)
                if job.chapter_id and isinstance(runner, AIModeRunner)
                else (0, [])
            )
            if expected_out > 0:
                report["expected_output_page_count"] = expected_out
                report["output_page_count"] = expected_out - len(missing_out)
                report["missing_output_pages"] = missing_out
                report["missing_output_count"] = len(missing_out)
            if expected_out > 0 and missing_out:
                preview = ", ".join(str(p) for p in missing_out[:10])
                if len(missing_out) > 10:
                    preview += f" (+{len(missing_out) - 10} lát)"
                job.status = "failed"
                job.error = (
                    f"Thiếu {len(missing_out)}/{expected_out} trang ảnh output "
                    f"(lát: {preview}) — từ chối đánh dấu hoàn tất."
                )
                try:
                    report_path = OUTPUT_DIR / job.chapter_id / "ai_mode_report.json"
                    report_path.parent.mkdir(parents=True, exist_ok=True)
                    report_path.write_text(
                        json.dumps(report, ensure_ascii=False, indent=1),
                        encoding="utf-8",
                    )
                except Exception:
                    pass
            else:
                job.status = "completed_with_blockers" if has_blockers else "completed"
            if job.chapter_id and job.status == "completed":
                if not report.get("translate_errors"):
                    await asyncio.to_thread(expire_waterfall_state, job.chapter_id)
                await asyncio.to_thread(expire_repair_state, job.chapter_id)
                await asyncio.to_thread(expire_render_state, job.chapter_id)
                await asyncio.to_thread(expire_review_state, job.chapter_id)
        except (AIModeCancelled, asyncio.CancelledError) as exc:
            job.cancel_requested = True
            job.status = "cancelled"
            if job.stage:
                job.stages[job.stage]["status"] = "cancelled"
            if isinstance(exc, asyncio.CancelledError):
                raise
        except Exception as exc:
            if job.cancel_requested:
                job.status = "cancelled"
                if job.stage:
                    job.stages[job.stage]["status"] = "cancelled"
            else:
                logger.opt(exception=True).error(
                    "A.I mode job {} failed at {}: {}", job.job_id, job.stage, type(exc).__name__
                )
                job.status = "failed"
                job.error = _detail(exc)[:500]
                if job.stage:
                    job.stages[job.stage]["status"] = "failed"
        finally:
            job.request_ledger.close_chapter()
            active_ledger.reset(ledger_token)
            job.updated_at = time.time()
            ledger = job.request_ledger.snapshot()
            if ledger["requests"]:
                job.cost_usd = ledger["total_cost_usd"]
            # Persist the postprocess-inclusive cache measurement even when
            # the job ended before the render finalize step could write it.
            job.report["prompt_cache"] = merge_prompt_cache_with_ledger(
                job.report.get("prompt_cache"), ledger
            )
            save_job_checkpoint(job)
            if job.chapter_id and job.status in ("completed", "completed_with_blockers", "failed", "cancelled"):
                # Terminal: per-page lock files have no holder left;
                # reclaim their inodes (one per page, never unlinked).
                await asyncio.to_thread(cleanup_chapter_lock_files, job.chapter_id)
                # _agent_crops are regenerable compare composites; prune
                # at every terminal state, not only successful finalize
                # (night dig 3A).
                try:
                    from app.ai_mode.postprocess_compare import prune_agent_crops

                    await asyncio.to_thread(prune_agent_crops, job.chapter_id, keep_latest=0)
                except Exception:
                    pass
            if on_finish is not None:
                try:
                    await asyncio.to_thread(on_finish, job)
                except Exception as exc:
                    logger.warning("A.I mode finish hook failed: {}", type(exc).__name__)

    def cancel(self, job_id: str) -> dict:
        job = self._get(job_id)
        if job.status in {"pending", "running"}:
            job.cancel_requested = True
            job.status = "cancelled"
            if job.stage:
                state = job.stages.get(job.stage)
                if isinstance(state, dict) and state.get("status") == "running":
                    state["status"] = "cancelled"
            job.updated_at = time.time()
            save_job_checkpoint(job)
        return self.snapshot(job_id)

    def route(self, job_id: str, updates: dict) -> dict:
        """Apply mid-job lane swaps; returns the job snapshot."""
        job = self._get(job_id)
        if job.status not in {"pending", "running"}:
            raise RuntimeError(f"Job is {job.status}; routes can only change while it runs")
        runner = getattr(job, "runner", None)
        if runner is None or not hasattr(runner, "apply_route"):
            raise RuntimeError("Job runner does not support lane routing")
        for role, update in updates.items():
            runner.apply_route(
                role,
                update["provider"],
                str(update.get("model") or ""),
                str(update.get("api_key") or ""),
                fallback_provider=update.get("fallback_provider"),
                fallback_model=update.get("fallback_model"),
                fallback_api_key=str(update.get("fallback_api_key") or ""),
                clear_fallback=bool(update.get("clear_fallback")),
                source="route_endpoint",
            )
        return self.snapshot(job_id)

    def snapshot(self, job_id: str) -> dict:
        job = self._get(job_id)
        ledger = job.request_ledger.snapshot()
        cost = ledger["total_cost_usd"] if ledger["requests"] else job.cost_usd
        report = copy.deepcopy(job.report)
        progress = report.get("chapter_progress")
        if isinstance(progress, dict) and progress.get("phase") != "done":
            phase = progress["phase"]
            timings = progress.setdefault("elapsed_by_phase_s", {})
            if job.stage == "translate":
                until = time.time() if job.status == "running" else job.updated_at
                timings[phase] = round(timings.get(phase, 0.0) + max(0.0, until - progress["sampled_at"]), 3)
        runner = getattr(job, "runner", None)
        routes = (
            runner.routes_snapshot()
            if runner is not None and hasattr(runner, "routes_snapshot")
            else {}
        )
        if routes:
            report["routes"] = routes
        # Live-merge so the UI shows postprocess cache while it is still
        # running, not only after the final report is written.
        report["prompt_cache"] = merge_prompt_cache_with_ledger(
            report.get("prompt_cache"), ledger
        )
        report["qc_error_count"] = len(report.get("qc_errors") or [])
        report["render_error_count"] = len(report.get("render_errors") or [])
        report["budget_warning"] = bool(
            report.get("budget_warning")
            or report.get("translate_out_of_budget")
            or budget_warning_from_ledger(ledger, job.settings.budget_usd)
        )
        return {
            "job_id": job.job_id,
            "status": job.status,
            "stage": job.stage,
            "stages": [{"key": key, **copy.deepcopy(job.stages.get(key) or {})} for key, _ in STAGES],
            "chapter_id": job.chapter_id,
            "url": job.settings.url,
            "provider": job.settings.provider,
            "model": job.settings.model,
            "translate_provider": job.settings.translate_provider,
            "translate_model": job.settings.translate_model,
            "routes": routes,
            "target_lang": job.settings.target_lang,
            "cost_usd": None if cost is None else round(cost, 6),
            "budget_usd": job.settings.budget_usd,
            "request_ledger": ledger,
            "execution_mode": "reader_first",
            "cancel_requested": job.cancel_requested,
            "error": job.error,
            "report": report,
            "created_at": job.created_at,
            "updated_at": job.updated_at,
        }

    def get_job(self, job_id: str) -> AIModeJob:
        return self._get(job_id)

    def find_job(self, job_id: str) -> AIModeJob | None:
        return self._jobs.get(job_id)

    async def wait_for_job(self, job_id: str) -> dict:
        """Await a job task, or poll its snapshot until terminal."""
        job = self.find_job(job_id)
        if job is not None and job.task is not None:
            try:
                await job.task
            except asyncio.CancelledError:
                try:
                    self.cancel(job_id)
                except KeyError:
                    pass
                if not job.task.cancelled():
                    raise
            except Exception:
                pass
        else:
            while True:
                snap = self.snapshot(job_id)
                if snap.get("status") not in {"pending", "running"}:
                    return snap
                await asyncio.sleep(0.05)
        return self.snapshot(job_id)

    def _get(self, job_id: str) -> AIModeJob:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        return job

    def _prune(self) -> None:
        finished = [job_id for job_id, job in self._jobs.items() if not self._is_active(job)]
        while len(self._jobs) >= MAX_RETAINED_JOBS and finished:
            self._jobs.pop(finished.pop(0), None)
