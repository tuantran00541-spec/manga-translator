from __future__ import annotations

from app.translation.prompts import DISCOVER_TEXT_PROMPT
from app.translation.request_ledger import RequestLedger, active_ledger
from app.ai_mode.chapter_flow import ChapterFlowMixin
from contextvars import copy_context

import asyncio
import copy
import functools
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from fastapi import HTTPException

from app.ai_mode import decider
from app.ai_mode.checkpoint import save_job_checkpoint
from app.ai_mode.clean_review import _covered
from app.ai_mode.job_rendering import AIModeRenderingMixin
from app.ai_mode.job_seams import AIModeSeamsMixin
from app import series_memory
from app.ai_mode.page_scan import scan_slices
from app.config import OUTPUT_DIR, PROCESSED_DIR, RAW_DIR
from app.image_io import read_image
from app.logging_config import logger
from app.manifest_utils import get_manifest_lock, get_page_lock, load_manifest_raw, save_manifest_raw
from app.parameters import PIPELINE_DEFAULT_WORKERS
from app.security import validate_managed_path
__all__ = ["OUTPUT_DIR"]


STAGES: tuple[tuple[str, str], ...] = (
    ("download", "Tải chương"),
    ("scan", "Bước 1: Lọc trang giới thiệu, trang trống và giữ biểu trưng"),
    ("clean", "Bước 2: Tẩy nền và làm sạch ảnh"),
    ("review", "Bước 3: Đối chiếu ảnh gốc và nền sạch"),
    ("translate", "Bước 4: Dịch thuật và chọn phông chữ"),
    ("polish", "Nâng cao: Hiệu đính câu dịch"),
    ("render", "Kết xuất ảnh"),
    ("finish", "Hoàn tất"),
)
SCAN_CONCURRENCY = 1
SCAN_MIN_INTERVAL_SECONDS = 4.0
GLOSSARY_TEXT_SLICES = 12
CREDIT_MAX_SHARE = 0.25
CREDIT_MAX_ABSOLUTE = 3
TEXTLESS_MAX_SHARE = 0.5
REVIEW_CONCURRENCY = 3
TRANSLATE_CONCURRENCY = 2
TRANSLATE_BATCH_MAX_PAGES = 3
TRANSLATE_BATCH_MAX_BOXES = 8
RETRY_BATCH = 4
RETRY_ROUNDS = 3
RENDER_RESTORE_ATTEMPTS = 3
POLISH_ROUNDS = 2
POLISH_CONCURRENCY = 3
MAX_GRADED_KEPT = 400
RENDER_FAILED_OBJECT = re.compile(r"\(vùng ([^\s)]+)\)")
POLL_SECONDS = 1.0
_AI_CALLS = ThreadPoolExecutor(max_workers=16, thread_name_prefix="ai-mode-call")
MAX_RETAINED_JOBS = 16
MAX_REPORT_ITEMS = 50


def decide_skips(scan_credits, scan_textless, storyless, chances, active_count):
    credits = sorted(scan_credits)
    textless = sorted(scan_textless)
    skip_kept, skip_unjudged, skip_vetoed = [], [], []
    if storyless is not None:
        storyless = set(storyless)
        skip_kept = sorted((set(credits) | set(textless)) - storyless)
        skip_unjudged = sorted(index for index, chance in (chances or {}).items() if chance is None)
        skip_vetoed = sorted(storyless - set(credits) - set(textless))
        credits = [index for index in credits if index in storyless]
        textless = [index for index in textless if index in storyless]
    limit = max(CREDIT_MAX_ABSOLUTE, int(CREDIT_MAX_SHARE * active_count))
    credit_rejected = credits if len(credits) > limit else []
    if credit_rejected:
        credits = []
    textless = [index for index in textless if index not in credits]
    textless_rejected = textless if len(textless) > TEXTLESS_MAX_SHARE * active_count else []
    if textless_rejected:
        textless = []
    return {"credits": credits, "textless": textless, "credit_rejected": credit_rejected,
            "textless_rejected": textless_rejected, "skip_kept": skip_kept,
            "skip_unjudged": skip_unjudged, "skip_vetoed": skip_vetoed,
            "judge_available": storyless is not None,
            "single_judge_skips": sorted(set(credits) | set(textless)) if storyless is None else []}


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
    polish: bool = False
    images_per_request: int = 2
    translate_provider: str | None = None
    translate_model: str | None = None
    chapter_id: str | None = None
    execution_mode: str = "legacy"
    comic_format: str = "manhwa"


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


def _detail(exc: Exception) -> str:
    if isinstance(exc, HTTPException):
        detail = exc.detail
        return str(detail.get("message", detail)) if isinstance(detail, dict) else str(detail)
    return str(exc) or type(exc).__name__


async def _ai_call(fn, *args, **kwargs):
    context = copy_context()
    return await asyncio.get_running_loop().run_in_executor(
        _AI_CALLS, context.run, functools.partial(fn, *args, **kwargs))


async def _cancel_and_wait(task: asyncio.Task | None) -> None:
    if task is None:
        return
    task.cancel()
    try:
        await task
    except (asyncio.CancelledError, Exception):
        pass


def _append(items: list, value) -> None:
    if len(items) < MAX_REPORT_ITEMS:
        items.append(value)


def _one_based(indices) -> list[int]:
    return [int(index) + 1 for index in indices]


def pipeline_fix(chapter_id: str, page_index: int, rects: list) -> None:
    from app.dependencies import pipeline

    pipeline.apply_review_fixes(chapter_id, page_index, repaint=list(rects))


class AIModeRunner(ChapterFlowMixin, AIModeSeamsMixin, AIModeRenderingMixin):

    def __init__(self, job: AIModeJob, provider, api_key: str):
        self.job = job
        self.provider = provider
        self.api_key = api_key
        self._cost_lock = threading.Lock()
        self._reserved_usd = 0.0
        self.settings = job.settings
        self.report = job.report
        self.report.update({
            "page_numbering": "1-based",
            "credit_pages": [], "credit_rejected": [], "logo_regions": 0, "scan_errors": [],
            "repainted_regions": 0, "repaint_pages": [], "qc_flagged": 0, "qc_errors": [],
            "translated": 0, "unreadable": 0, "review_flags": 0, "translate_errors": [], "render_errors": [],
            "editorial_blockers": 0, "blocker_samples": [], "source_lang": None,
            "textless_pages": [], "textless_rejected": [], "kept_regions": 0, "missed_added": 0,
            "retried_pages": [], "restored_regions": 0, "sfx_kept": 0, "review_list": [], "unboxed_pages": [],
            "repaint_retried": 0, "residue_left": [], "art_kept": 0, "skip_kept": [], "skip_unjudged": [],
            "skip_vetoed": [], "judge": {}, "single_judge_skips": [],
            "polish": {"judged": 0, "flagged": 0, "rewritten": 0, "still_flagged": 0, "gate_dropped": 0,
                       "errors": [], "samples": []},
        })
        self._art_restore_reviewed: set[tuple[int, str]] = set()
        self._report_page_counts: dict[tuple[int, int], int] = {}
        self._memory = None
        self._series: dict | None = None
        self._glossary_task: asyncio.Task | None = None
        self._review_queue: asyncio.Queue | None = None
        self._review_task: asyncio.Task | None = None
        self._scan_logos: dict[int, list[tuple[int, int, int, int]]] = {}
        self._transcripts: dict[int, tuple[tuple[str, str], ...]] = {}
        self._slice_total: int | None = None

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

    def _add_cost(self, cost: float | None) -> None:
        with self._cost_lock:
            if cost is None:
                self.job.cost_usd = None
            elif self.job.cost_usd is not None:
                self.job.cost_usd += float(cost)

    def _reserve_budget(self, cap: float | None) -> float | None:
        """Atomically reserve budget before a paid request is sent.

        Checking the remaining budget and adding the cost afterwards let two
        concurrent requests both see the same remainder and spend it twice.
        A reservation makes the window safe: the amount is deducted from the
        visible remainder while the request is in flight.
        """
        with self._cost_lock:
            if not self.provider.tracks_cost:
                return cap
            if self.job.cost_usd is None:
                return None
            ledger = getattr(self.job, "request_ledger", None)
            remaining = self.settings.budget_usd - max(self.job.cost_usd, ledger.known_cost() if ledger else 0.0) - self._reserved_usd
            if remaining < 0.001:
                return None
            amount = min(float(cap), remaining)
            self._reserved_usd += amount
            return amount

    def _settle_reservation(self, reserved: float | None) -> None:
        if reserved is None:
            return
        with self._cost_lock:
            self._reserved_usd = max(0.0, self._reserved_usd - reserved)

    async def _wait_for_budget(self, cap: float) -> float | None:
        """A fully reserved budget is not an exhausted budget."""
        while True:
            self._check_cancel()
            amount = self._reserve_budget(cap)
            if amount is not None:
                return amount
            with self._cost_lock:
                pending = self._reserved_usd > 0 and self.job.cost_usd is not None
            if not pending:
                return None
            await asyncio.sleep(0.05)

    def _settle_paid_request(self, reserved: float, costs: list[float | None]) -> None:
        """Release the reservation and account for the entire response atomically."""
        if not self.provider.tracks_cost:
            return
        with self._cost_lock:
            if any(cost is None for cost in costs):
                self.job.cost_usd = None
            elif self.job.cost_usd is not None:
                self.job.cost_usd += sum(float(cost) for cost in costs)
            self._reserved_usd = max(0.0, self._reserved_usd - reserved)

    def _record_translation_stages(self, run: dict) -> None:
        from app.ai_mode.vision_json import sum_usage_dicts

        totals = self.report.setdefault("translation_stage_usage", {})
        costs = self.report.setdefault("translation_stage_cost_usd", {})
        for stage, values in (run.get("usage_by_stage") or {}).items():
            sum_usage_dicts(totals.setdefault(stage, {}), values)
        for stage, value in (run.get("cost_by_stage") or {}).items():
            previous = costs.get(stage, 0.0)
            costs[stage] = previous + value if previous is not None and value is not None else None

    def _remaining_budget(self) -> float | None:
        if not self.provider.tracks_cost:
            return None
        with self._cost_lock:
            if self.job.cost_usd is None:
                return 0.0
            ledger = getattr(self.job, "request_ledger", None)
            return max(0.0, self.settings.budget_usd -
                       max(self.job.cost_usd, ledger.known_cost() if ledger else 0.0) - self._reserved_usd)

    def _manifest(self) -> dict:
        with get_manifest_lock(self.job.chapter_id):
            return load_manifest_raw(self.job.chapter_id)

    def _active_pages(self) -> list[int]:
        return [
            index for index, page in enumerate(self._manifest().get("pages", []))
            if isinstance(page, dict) and not page.get("skipped")
        ]

    async def download(self) -> None:
        if self.settings.chapter_id:
            self.job.chapter_id = str(self.settings.chapter_id)
            manifest = await asyncio.to_thread(self._manifest)
            self._progress(1, 1, f"{len(manifest.get('pages') or [])} lát")
            return
        from app.routers.chapters import create_chapter
        from app.schemas import ChapterRequest

        self._progress(0, 1, "Đang tải ảnh từ nguồn")
        manifest = await asyncio.to_thread(
            create_chapter,
            ChapterRequest(
                url=self.settings.url,
                workers=self.settings.workers,
                comic_format=getattr(self.settings, "comic_format", "manhwa") or "manhwa",
            ),
        )
        self.job.chapter_id = str(manifest["chapter_id"])
        self._progress(1, 1, f"{len(manifest.get('pages') or [])} lát")

    async def scan(self) -> None:
        if self.chapter_first:
            self._progress(0, 0, "Đọc toàn bộ chapter trong lượt dịch chính")
            return
        from app.dependencies import pipeline
        from app.routers.chapters import _set_page_preserve_regions
        from app.schemas import RegionModel

        chapter_id = self.job.chapter_id
        pages = self._manifest().get("pages", [])
        active = [index for index, page in enumerate(pages) if not page.get("skipped")]
        size = max(1, self.settings.images_per_request)
        batches = [active[i:i + size] for i in range(0, len(active), size)]
        scans = []
        def scan_call(batch: list[int]):
            images = [
                (index, read_image(validate_managed_path(pages[index]["original"], RAW_DIR / chapter_id)))
                for index in batch
            ]
            return scan_slices(self.provider, self.settings.model, self.api_key, images)

        async def scan_images(batch: list[int]) -> None:
            found, cost, malformed = await _ai_call(scan_call, batch)
            self._add_cost(cost)
            scans.extend(found)
            for bad in malformed:
                slice_value = bad.get("slice")
                _append(self.report["scan_errors"], {
                    "pages": ([int(slice_value) + 1] if isinstance(slice_value, int)
                              and not isinstance(slice_value, bool) else []),
                    "error": f"Malformed scan entry (slice {slice_value!r}): {bad.get('reason')}",
                })

        gate = asyncio.Semaphore(1 if self.provider.tracks_cost else SCAN_CONCURRENCY)
        finished = 0

        last_scan_started = 0.0

        async def _pace_scan() -> None:
            nonlocal last_scan_started
            import os

            if SCAN_MIN_INTERVAL_SECONDS > 0 and not os.getenv("PYTEST_CURRENT_TEST"):
                now = time.monotonic()
                wait = SCAN_MIN_INTERVAL_SECONDS - (now - last_scan_started)
                if last_scan_started > 0 and wait > 0:
                    await asyncio.sleep(wait)
                last_scan_started = time.monotonic()

        async def scan_one(index: int) -> None:
            nonlocal finished
            async with gate:
                if self.job.cancel_requested:
                    return
                remaining = self._remaining_budget()
                if remaining is not None and remaining < 0.001:
                    _append(self.report["scan_errors"], {"pages": [index + 1], "error": "Scan budget exhausted"})
                    return
                await _pace_scan()
                try:
                    await scan_images([index])
                except (RuntimeError, ValueError, OSError) as exc:
                    _append(self.report["scan_errors"], {"pages": [index + 1], "error": _detail(exc)[:300]})
            finished += 1
            self._progress(finished, len(active))

        def _is_rate_limit_err(exc: BaseException) -> bool:
            msg = _detail(exc).lower()
            return "429" in msg or "rate limit" in msg or "too many requests" in msg or "quota" in msg

        async def scan_batch(batch: list[int]) -> bool:
            nonlocal finished
            async with gate:
                if self.job.cancel_requested:
                    return True
                remaining = self._remaining_budget()
                if remaining is not None and remaining < 0.001:
                    _append(self.report["scan_errors"], {"pages": _one_based(batch), "error": "Scan budget exhausted"})
                    return True
                await _pace_scan()
                try:
                    await scan_images(batch)
                except (RuntimeError, ValueError, OSError) as exc:
                    if _is_rate_limit_err(exc):
                        await asyncio.sleep(max(4.0, SCAN_MIN_INTERVAL_SECONDS))
                        try:
                            await scan_images(batch)
                        except (RuntimeError, ValueError, OSError) as exc2:
                            _append(self.report["scan_errors"], {"pages": _one_based(batch), "error": _detail(exc2)[:300]})
                    elif len(batch) > 1:
                        return False
                    else:
                        _append(self.report["scan_errors"], {"pages": _one_based(batch), "error": _detail(exc)[:300]})
            finished += len(batch)
            self._progress(finished, len(active))
            return True

        def load(index: int):
            return read_image(validate_managed_path(pages[index]["original"], RAW_DIR / chapter_id))

        judge_status = decider.judge_status(self.provider, self.api_key)
        self._progress(0, len(active))
        if batches and not await scan_batch(batches[0]):
            await asyncio.gather(*(scan_one(index) for index in active))
        elif batches:
            results = await asyncio.gather(*(scan_batch(batch) for batch in batches[1:]))
            rejected = [index for batch, ok in zip(batches[1:], results) if not ok for index in batch]
            await asyncio.gather(*(scan_one(index) for index in rejected))
        self._check_cancel()

        scan_credits = {scan.page_index for scan in scans if scan.is_credit}
        scan_textless = {scan.page_index for scan in scans if scan.no_text}
        skip_candidates = sorted(scan_credits | scan_textless)
        storyless = None
        remaining = self._remaining_budget()
        budget_exhausted = remaining is not None and remaining < 0.001
        if budget_exhausted:
            judge_status = {**judge_status, "available": False, "reason": "scan budget exhausted"}
        if judge_status["available"] and skip_candidates:
            arguments = (self.provider, self.api_key, skip_candidates, load, self.settings.model, self._add_cost)
            if self.provider.tracks_cost:
                storyless = await asyncio.to_thread(
                    decider.storyless_slices, *arguments,
                    can_call=lambda: (self._remaining_budget() or 0.0) >= 0.001,
                )
            else:
                storyless = await asyncio.to_thread(decider.storyless_slices, *arguments)
        elif judge_status["available"]:
            storyless = ([], {})
        elif budget_exhausted:
            storyless = ([], {})
        else:
            logger.warning("Decider judge unavailable (provider {}: {}); the scan alone decides skips",
                           judge_status["provider"], judge_status["reason"])
        self._check_cancel()

        storyless_set, chances = storyless if storyless is not None else (None, None)
        decision = decide_skips(
            scan_credits,
            scan_textless,
            storyless_set, chances, len(active),
        )
        self.report["judge"] = {**judge_status, "single_judge_skips": [],
                                "single_judge_candidates": _one_based(decision["single_judge_skips"])}
        self.report["skip_kept"] = _one_based(decision["skip_kept"])
        self.report["skip_unjudged"] = _one_based(decision["skip_unjudged"])
        self.report["skip_vetoed"] = _one_based(decision["skip_vetoed"])
        self.report["single_judge_skips"] = []
        self.report["single_judge_candidates"] = _one_based(decision["single_judge_skips"])
        self.report["credit_rejected"] = _one_based(decision["credit_rejected"])
        # Thumbnail-only predictions cannot irrevocably remove story content.
        credits = decision["credits"] if storyless is not None else []
        if credits:
            await asyncio.to_thread(pipeline.mark_skipped, chapter_id, credits, True)
        self.report["credit_pages"] = _one_based(credits)

        textless = decision["textless"] if storyless is not None else []
        self.report["textless_rejected"] = _one_based(decision["textless_rejected"])
        if textless:
            await asyncio.to_thread(pipeline.mark_skipped, chapter_id, textless, True)
        self.report["textless_pages"] = _one_based(textless)

        logos = 0
        for scan in scans:
            if not scan.logos or scan.page_index in credits:
                continue
            page = self._manifest()["pages"][scan.page_index]
            regions = [RegionModel(**region) for region in page.get("preserve_regions") or []]
            regions += [RegionModel(x1=x1, y1=y1, x2=x2, y2=y2) for x1, y1, x2, y2 in scan.logos]
            await asyncio.to_thread(_set_page_preserve_regions, chapter_id, scan.page_index, regions)
            self._scan_logos[scan.page_index] = list(scan.logos)
            logos += len(scan.logos)
        self.report["logo_regions"] = logos
        self._transcripts = {scan.page_index: scan.lines for scan in scans if scan.page_index not in credits}
        self._progress(len(active), len(active),
                       f"{len(credits)} trang giới thiệu, {len(textless)} lát không chữ, {logos} biểu trưng")

    async def clean(self) -> None:
        from app.routers.chapters import chapter_processing_jobs
        from app.page_processing_jobs import ChapterProcessingJobManager

        indices = self._active_pages()
        if not self.chapter_first:
            self._glossary_task = asyncio.create_task(self._read_glossary(indices))
        try:
            if not indices:
                self._progress(0, 0, "Không có lát nào cần tẩy nền")
                return
            manifest = self._manifest()
            pages = manifest.get("pages") or []
            pending_indices = [
                idx for idx in indices
                if not (
                    0 <= idx < len(pages)
                    and pages[idx].get("clean")
                    and not pages[idx].get("process_required")
                    and (PROCESSED_DIR / self.job.chapter_id / str(pages[idx]["clean"])).is_file()
                )
            ]
            if not pending_indices:
                self._progress(len(indices), len(indices), f"Đã giữ lại {len(indices)} lát đã tẩy nền")
                return
            already_clean = len(indices) - len(pending_indices)
            screen = None if self.chapter_first else self._art_screen()
            snapshot = chapter_processing_jobs.start(
                self.job.chapter_id, page_indices=pending_indices, workers=self.settings.workers,
                **({"screen": screen} if screen is not None else {}),
                **({"cancel_check": lambda: self.job.cancel_requested}
                   if isinstance(chapter_processing_jobs, ChapterProcessingJobManager) else {}),
            )
            job_id = snapshot["job_id"]
            if not self.chapter_first:
                self._start_review(len(pending_indices))
            wanted, fed = set(pending_indices), 0
            while True:
                snapshot = chapter_processing_jobs.snapshot(job_id)
                self._progress(already_clean + snapshot["completed"], len(indices))
                done = snapshot.get("done_indices") or []
                for page_index in done[fed:]:
                    if page_index in wanted and self._review_queue is not None:
                        self._review_queue.put_nowait(page_index)
                fed = len(done)
                # Wait for the child worker to quiesce before exposing a terminal
                # cancelled status; it may have an ONNX/API call already in flight.
                if snapshot["status"] in {"completed", "failed", "cancelled"}:
                    break
                await asyncio.sleep(POLL_SECONDS)
            self._check_cancel()
            if snapshot["status"] == "failed":
                errors = "; ".join(str(item.get("message")) for item in snapshot.get("errors") or [])
                raise AIModeFailed(f"Tẩy nền thất bại: {errors or 'lỗi không xác định'}")
            self._check_cancel()
        except BaseException:
            await _cancel_and_wait(self._glossary_task)
            await _cancel_and_wait(self._review_task)
            raise
        if self._review_queue is not None:
            self._review_queue.put_nowait(None)

    def _art_screen(self):
        from app.ai_mode.decider import screen_for

        if self.provider.tracks_cost:
            screen = screen_for(self.provider, self.api_key, self.settings.model, self._add_cost,
                                can_call=lambda: (self._remaining_budget() or 0.0) >= 0.001)
        else:
            screen = screen_for(self.provider, self.api_key, self.settings.model, self._add_cost)
        if screen is None:
            status = decider.judge_status(self.provider, self.api_key)
            logger.warning("Decider art screen unavailable (provider {}: {}); "
                           "detector boxes are erased without the lettering check",
                           status["provider"], status["reason"])
            return None
        lock = threading.Lock()

        def counted(image, boxes) -> set[int]:
            token = active_ledger.set(self.job.request_ledger)
            try:
                art = screen(image, boxes)
            finally:
                active_ledger.reset(token)
            with lock:
                self.report["art_kept"] += len(art)
            return art
        return counted

    async def _read_glossary(self, indices: list[int]) -> dict:
        from app.ai_mode.glossary import merge_glossaries, read_glossary, read_glossary_text
        from app.translation.cost import language_name

        pages = self._manifest().get("pages", [])
        gate = asyncio.Semaphore(SCAN_CONCURRENCY)

        target = language_name(self.settings.target_lang)

        def read_batch(batch: list[int]):
            if all(index in self._transcripts for index in batch):
                return read_glossary_text(self.provider, self.settings.model, self.api_key, target,
                                          self.settings.target_lang, {i: self._transcripts[i] for i in batch})
            images = [(index, read_image(validate_managed_path(pages[index]["original"], RAW_DIR / self.job.chapter_id)))
                      for index in batch]
            return read_glossary(self.provider, self.settings.model, self.api_key, target, self.settings.target_lang,
                                 images)

        async def read(batch: list[int]) -> dict:
            from app.translation.token_budget import ContextOverflow, OutputTruncated

            retry = False
            async with gate:
                if self.job.cancel_requested:
                    return {}
                reserved = await self._wait_for_budget(0.10)
                if reserved is None:
                    return {}
                cost = None
                try:
                    data, cost = await _ai_call(read_batch, batch)
                    return data
                except (RuntimeError, ValueError, OSError) as exc:
                    cost = getattr(exc, "cost", None)
                    retry = isinstance(exc, (OutputTruncated, ContextOverflow)) and len(batch) > 1
                    if not retry:
                        _append(self.report["translate_errors"], f"Bảng thuật ngữ lát {batch[0] + 1}: {_detail(exc)[:150]}")
                finally:
                    self._settle_paid_request(reserved, [cost])
            if retry:
                mid = len(batch) // 2
                return merge_glossaries([await read(batch[:mid]), await read(batch[mid:])])
            return {}

        known = [index for index in indices if index in self._transcripts]
        unknown = [index for index in indices if index not in self._transcripts]
        batches = [known[i:i + GLOSSARY_TEXT_SLICES] for i in range(0, len(known), GLOSSARY_TEXT_SLICES)]
        batches = [batch for batch in batches if any(self._transcripts[index] for index in batch)]
        size = max(1, self.settings.images_per_request)
        batches += [unknown[i:i + size] for i in range(0, len(unknown), size)]
        self.report["glossary_text_slices"] = len(known)
        self.report["glossary_image_slices"] = len(unknown)
        glossary = merge_glossaries(list(await asyncio.gather(*(read(batch) for batch in batches))))
        self.report["glossary"] = glossary
        return glossary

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
        from app.region_policy import geometry_in_preserve_regions, page_preserve_regions
        page = self._manifest()["pages"][page_index]
        boxes = page.get("boxes") or []
        preserve_check_page = page
        if for_repaint and self._scan_logos.get(page_index):
            scan_logos = {tuple(int(v) for v in rect) for rect in self._scan_logos[page_index]}
            non_logo = [
                r for r in page_preserve_regions(page)
                if (int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])) not in scan_logos
            ]
            preserve_check_page = {"preserve_regions": non_logo}
        return [(int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])) for b in boxes
                if isinstance(b, dict) and not b.get("removed")
                and not (for_repaint and self.chapter_first and not b.get("safe_to_inpaint"))
                and not (for_repaint and (b.get("deferred_reason") or b.get("safe_to_inpaint") is False
                     or b.get("overlap_context_only") or geometry_in_preserve_regions(preserve_check_page, b)))
                and all(k in b for k in ("x1", "y1", "x2", "y2"))]

    def _start_review(self, total: int) -> None:
        self._review_queue = asyncio.Queue()
        self._review_task = asyncio.create_task(self._review_stream(total))

    async def _review_stream(self, total: int) -> None:
        from app.ai_mode import clean_review

        crops: list = []
        finished = 0

        def cut(page_index: int) -> list:
            original, clean = self._images(page_index, "clean", PROCESSED_DIR)
            boxes = self._page_boxes(page_index, for_repaint=True)
            return clean_review.crops_for(page_index, original, clean, self._in_core(page_index, boxes))

        self._progress(0, total, stage="review")
        while (page_index := await self._review_queue.get()) is not None:
            try:
                crops.extend(await asyncio.to_thread(cut, page_index))
            except (HTTPException, RuntimeError, ValueError, OSError, KeyError) as exc:
                _append(self.report["qc_errors"], f"Lát {page_index + 1}: {_detail(exc)[:200]}")
            finished += 1
            self._progress(finished, total, stage="review")
        sheets = await asyncio.to_thread(clean_review.pack, crops)
        gate = asyncio.Semaphore(REVIEW_CONCURRENCY)

        async def check(sheet, placed) -> list:
            from app.translation.token_budget import ContextOverflow, OutputTruncated

            retry = False
            async with gate:
                remaining = self._remaining_budget()
                if self.job.cancel_requested or (remaining is not None and remaining < 0.001):
                    return []
                reserved = await self._wait_for_budget(0.10)
                if reserved is None:
                    return []
                cost = None
                try:
                    found, cost = await _ai_call(clean_review.review_sheet, self.provider, self.settings.model,
                                                 self.api_key, sheet, placed)
                    return found
                except (RuntimeError, ValueError, OSError) as exc:
                    cost = getattr(exc, "cost", None)
                    retry = isinstance(exc, (OutputTruncated, ContextOverflow)) and len(placed) > 1
                    if not retry:
                        _append(self.report["qc_errors"], f"Bảng ảnh đối chiếu: {_detail(exc)[:200]}")
                finally:
                    self._settle_paid_request(reserved, [cost])
            if retry:
                mid = len(placed) // 2
                recovered = []
                for chunk in (placed[:mid], placed[mid:]):
                    for sub_sheet, sub_crops in await asyncio.to_thread(clean_review.pack, chunk):
                        recovered.extend(await check(sub_sheet, sub_crops))
                return recovered
            return []

        flagged = [crop for found in await asyncio.gather(*(check(s, p) for s, p in sheets)) for crop in found]
        self.report["review_sheets"] = len(sheets)
        self.report["review_crops"] = len(crops)
        by_page: dict[int, list] = {}
        for crop in flagged:
            by_page.setdefault(crop.page_index, []).append(crop.rect)
        workers = asyncio.Semaphore(max(1, int(self.settings.workers or 1)))

        async def repaint(page_index: int, rects: list) -> None:
            async with workers:
                try:
                    if self._scan_logos.get(page_index):
                        await asyncio.to_thread(self._free_logos_with_text, page_index, rects)
                    await asyncio.to_thread(pipeline_fix, self.job.chapter_id, page_index, rects)
                    self.report["repainted_regions"] += len(rects)
                    _append(self.report["repaint_pages"], page_index + 1)
                    await self._verify_repaint(page_index, rects)
                except (HTTPException, RuntimeError, ValueError, OSError, KeyError) as exc:
                    _append(self.report["qc_errors"], f"Lát {page_index + 1}: {_detail(exc)[:200]}")

        await asyncio.gather(*(repaint(page_index, rects) for page_index, rects in sorted(by_page.items())))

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
                        **dict(zip(coord_keys, map(int, rect))), "reason": "post_repaint_residue"}
                for region in page.get("residue_regions") or []:
                    coords = tuple(region.get(k) for k in coord_keys)
                    if (coords not in checked or not evidence["residue_checked"]
                            or (region.get("reason") == "retained_source_ink" and coords not in compared)):
                        remaining[coords] = region
                for region in evidence["residue_regions"]:
                    remaining[tuple(region[k] for k in coord_keys)] = region
                page.update(residue_regions=list(remaining.values()), residue_checked=evidence["residue_checked"],
                            cleanup_verified=evidence["cleanup_verified"] and not remaining,
                            needs_review=bool(evidence["needs_review"] or remaining))
                save_manifest_raw(chapter_id, manifest)
                return [coords for coords in remaining if coords in checked]

        for rect in await asyncio.to_thread(persist):
            self._append_page_capped(self.report["residue_left"], {"page": page_index + 1, "rect": list(rect)})

    def _free_logos_with_text(self, page_index: int, residue) -> None:
        freed = [logo for logo in self._scan_logos[page_index] if _covered(logo, list(residue))]
        if not freed:
            return
        with get_manifest_lock(self.job.chapter_id):
            manifest = load_manifest_raw(self.job.chapter_id)
            page = manifest["pages"][page_index]
            keep = [region for region in page.get("preserve_regions") or []
                    if (region.get("x1"), region.get("y1"), region.get("x2"), region.get("y2")) not in freed]
            if len(keep) != len(page.get("preserve_regions") or []):
                page["preserve_regions"] = keep
                save_manifest_raw(self.job.chapter_id, manifest)
        self._scan_logos[page_index] = [logo for logo in self._scan_logos[page_index] if logo not in freed]
        self.report["logos_freed"] = self.report.get("logos_freed", 0) + len(freed)

    async def review(self) -> None:
        if self.chapter_first:
            await self.chapter_local_review()
            return
        indices = self._active_pages()
        if self._review_task is None:
            self._start_review(len(indices))
            for page_index in indices:
                self._review_queue.put_nowait(page_index)
            self._review_queue.put_nowait(None)
        await self._review_task
        self._check_cancel()
        self._progress(len(indices), len(indices),
                       f"{self.report.get('review_sheets', 0)} bảng đối chiếu, đã vá nền {self.report['repainted_regions']} vùng")

    async def translate(self) -> None:
        if self.chapter_first:
            await self.chapter_translate()
            return
        from app.ocr.language_detect import site_language_hint
        from app.routers import translation as translation_router
        from app.routers.translation import TranslateVisionPageRequest, translate_page_in_context, translate_pages_batch_in_context
        from app.translation.context import ChapterMemory

        manifest = self._manifest()
        source_lang = manifest.get("source_lang") or site_language_hint(manifest.get("source_url")) or "auto"
        self.report["source_lang"] = source_lang
        indices = self._active_pages()
        if indices and not manifest.get("setting"):
            try:
                from app.translation.vision import VisionPageTranslator
                pages = manifest.get("pages") or []
                with_text = [
                    idx for idx in indices
                    if idx < len(pages) and (pages[idx].get("text_objects") or pages[idx].get("boxes"))
                ]
                pool = with_text or list(indices)
                if len(pool) <= 3:
                    sample_indices = pool
                else:
                    picks = [pool[0], pool[min(2, max(1, len(pool) // 3))], pool[len(pool) // 2]]
                    sample_indices = list(dict.fromkeys(picks))[:3]
                originals = [
                    validate_managed_path(pages[idx]["original"], RAW_DIR / self.job.chapter_id)
                    for idx in sample_indices
                ]
                probe = VisionPageTranslator(self.provider, self.settings.model)
                reserved = await self._wait_for_budget(0.10)
                setting = None
                if reserved is not None:
                    costs = []
                    try:
                        setting = await asyncio.to_thread(probe.detect_setting, originals, self.api_key,
                                                          on_cost=costs.append, max_attempts=1)
                    finally:
                        self._settle_paid_request(reserved, costs or [None])
                if setting:
                    with get_manifest_lock(self.job.chapter_id):
                        stored = load_manifest_raw(self.job.chapter_id)
                        stored["setting"] = setting
                        save_manifest_raw(self.job.chapter_id, stored)
                    manifest["setting"] = setting
                    self.report["setting"] = setting
            except Exception as exc:
                logger.warning("Setting detection failed; using the general register: {}", _detail(exc)[:150])
        try:
            glossary = await self._glossary_task if self._glossary_task else {}
        except Exception as exc:
            _append(self.report["translate_errors"], f"Bảng thuật ngữ: {_detail(exc)[:150]}")
            glossary = {}
        key = series_memory.series_key(self.settings.url)
        series = self._series = series_memory.load(key)
        if series.get("typography") or any(page.get("typography_prior") for page in manifest.get("pages", [])):
            with get_manifest_lock(self.job.chapter_id):
                stored = load_manifest_raw(self.job.chapter_id)
                for page in stored.get("pages", []):
                    if series.get("typography"):
                        page["typography_prior"] = series["typography"]
                    else:
                        page.pop("typography_prior", None)
                save_manifest_raw(self.job.chapter_id, stored)
        from app.translation.retrieval import protected_glossary_sources

        protected = protected_glossary_sources(glossary or {}, series.get("manual_keys"))
        # A chapter-wide scan has no per-slice provenance for address changes.
        # Keep it in the report, but let accepted scene observations update address.
        glossary = series_memory.settled_glossary(series, {**(glossary or {}), "address": []})
        memory = self._memory = ChapterMemory(self.settings.story_notes or series["notes"], glossary,
                                             protected_sources=protected)
        for character in series["characters"]:
            memory.characters[character["name"]] = character["note"]
        self.report["series"] = {"key": key, **{k: len(series[k]) for k in ("names", "terms", "address", "characters", "chapters")}}
        slice_total = self._slice_total = len(self._manifest().get("pages", []))
        gate = asyncio.Semaphore(TRANSLATE_CONCURRENCY)
        finished = 0
        out_of_budget = False

        async def translate_one(page_index: int) -> None:
            nonlocal finished, out_of_budget
            async with gate:
                if self.job.cancel_requested or out_of_budget:
                    return
                reservation = await self._wait_for_budget(0.25)
                if reservation is None:
                    out_of_budget = True
                    return
                run = None
                failed_cost = None
                try:
                    data = await translate_page_in_context(TranslateVisionPageRequest(
                        chapter_id=self.job.chapter_id, page_index=page_index,
                        source_lang=source_lang, target_lang=self.settings.target_lang,
                        budget_usd=max(0.001, reservation),
                        provider=self.provider.id, model=self.settings.model,
                        translate_provider=self.settings.translate_provider,
                        translate_model=self.settings.translate_model,
                    ), memory=memory, slice_total=slice_total, skip_seam_mirrors=True)
                    run = data.get("translation_run") or {}
                except HTTPException as exc:
                    failed_cost = getattr(exc, "cost", None)
                    _append(self.report["translate_errors"], f"Lát {page_index + 1}: {_detail(exc)[:200]}")
                finally:
                    self._settle_paid_request(reservation, [run.get("estimated_cost_usd")] if run is not None else [failed_cost])
                if run is not None:
                    self._record_translation_stages(run)
                    await self._keep_art(page_index, run)
                    self.report["translated"] += int(run.get("translated") or 0)
                    self.report["unreadable"] += max(
                        0, int(run.get("unreadable") or 0) - len(run.get("blank_ids") or []))
                    self.report["review_flags"] += int(run.get("review") or 0)
                    if run.get("render_error"):
                        _append(self.report["render_errors"], f"Lát {page_index + 1}: {run['render_error']}")
                if run is not None and run.get("unboxed"):
                    await self._add_unboxed(page_index, run["unboxed"], source_lang)
                if run is None or run.get("remaining") or run.get("missing_ids") or run.get("story_blank_ids") or run.get("language_issue_ids") or run.get("stale"):
                    only = None if run is None or run.get("remaining") or run.get("stale") else (
                        set(run.get("missing_ids") or []) | set(run.get("story_blank_ids") or []) | set(run.get("language_issue_ids") or []))
                    await self._retry_untranslated(page_index, source_lang, only)
                finished += 1
                self._progress(finished, len(indices))

        await asyncio.to_thread(self._join_stacked_lines, indices)
        await self._create_seam_mirrors()
        pages_now = self._manifest().get("pages") or []

        def _page_box_count(pidx: int) -> int | None:
            if pidx >= len(pages_now):
                return None
            p = pages_now[pidx]
            if not isinstance(p, dict) or ("boxes" not in p and "text_objects" not in p):
                return None
            objs = [o for o in (p.get("text_objects") or []) if isinstance(o, dict) and not o.get("source_missing")]
            if objs:
                return len(objs)
            return len([b for b in (p.get("boxes") or []) if isinstance(b, dict) and not b.get("removed") and not b.get("deferred_reason")])

        non_empty = [idx for idx in indices if (_page_box_count(idx) is None or (_page_box_count(idx) or 0) > 0)]
        # Empty detection output is not negative proof. Ask Vision to discover
        # story text on the raw slice without relying on detector box IDs.
        from app.ai_mode.vision_json import request_vision_json
        from app.translation.vision import _safe_unboxed_box
        for pidx in (idx for idx in indices if idx not in non_empty):
            self._check_cancel()
            if not pages_now[pidx].get("clean"):
                continue
            reserved = await self._wait_for_budget(0.10)
            if reserved is None:
                out_of_budget = True
                break
            cost = None
            boxes = []
            try:
                raw = await asyncio.to_thread(read_image, validate_managed_path(
                    pages_now[pidx]["original"], RAW_DIR / self.job.chapter_id))
                result = await _ai_call(request_vision_json, self.provider, self.settings.model, self.api_key,
                    DISCOVER_TEXT_PROMPT,
                    [("RAW", raw)], max_tokens=33000, stage="translate")
                cost = result.estimated_cost_usd
                boxes = [box for entry in result.data.get("unboxed") or []
                         if (box := _safe_unboxed_box(entry, raw.shape[1], raw.shape[0])) is not None]
            except (RuntimeError, ValueError, OSError) as exc:
                cost = getattr(exc, "cost", None)
                _append(self.report["translate_errors"], f"Lát {pidx + 1}: tìm chữ sót: {_detail(exc)[:150]}")
            finally:
                self._settle_paid_request(reserved, [cost])
            if boxes:
                await self._add_unboxed(pidx, boxes, source_lang)
        finished = len(indices) - len(non_empty)
        self._progress(finished, len(indices))

        use_batch = (
            getattr(translation_router.translate_page_in_context, "__module__", "") == "app.routers.translation"
            and not (self.settings.translate_provider and self.settings.translate_model)
        )
        if not use_batch:
            await asyncio.gather(*(translate_one(page_index) for page_index in non_empty))
        else:
            max_pages = max(1, min(TRANSLATE_BATCH_MAX_PAGES, int(self.settings.images_per_request or 2)))
            t_batches: list[list[int]] = []
            cur_batch: list[int] = []
            cur_boxes = 0
            for pidx in non_empty:
                bc = _page_box_count(pidx) or 1
                if cur_batch and (len(cur_batch) >= max_pages or cur_boxes + bc > TRANSLATE_BATCH_MAX_BOXES):
                    t_batches.append(cur_batch)
                    cur_batch = []
                    cur_boxes = 0
                cur_batch.append(pidx)
                cur_boxes += bc
            if cur_batch:
                t_batches.append(cur_batch)

            async def translate_batch_group(batch: list[int]) -> None:
                nonlocal finished, out_of_budget
                if len(batch) == 1:
                    await translate_one(batch[0])
                    return
                async with gate:
                    if self.job.cancel_requested or out_of_budget:
                        return
                    # The batch router enforces a single shared request budget.
                    reservation = await self._wait_for_budget(0.25)
                    if reservation is None:
                        out_of_budget = True
                        return
                    results_map = {}
                    failed_cost = None
                    try:
                        reqs = [
                            TranslateVisionPageRequest(
                                chapter_id=self.job.chapter_id, page_index=pidx,
                                source_lang=source_lang, target_lang=self.settings.target_lang,
                                budget_usd=max(0.001, min(0.25, reservation)),
                                provider=self.provider.id, model=self.settings.model,
                                translate_provider=self.settings.translate_provider,
                                translate_model=self.settings.translate_model,
                            )
                            for pidx in batch
                        ]
                        try:
                            results_map = await translate_pages_batch_in_context(
                                reqs, memory=memory, slice_total=slice_total, skip_seam_mirrors=True,
                            )
                        except HTTPException as exc:
                            failed_cost = getattr(exc, "cost", None)
                            for pidx in batch:
                                _append(self.report["translate_errors"], f"Lát {pidx + 1}: {_detail(exc)[:200]}")
                            results_map = {}
                    finally:
                        costs = [(data.get("translation_run") or {}).get("estimated_cost_usd")
                                 for data in results_map.values() if data.get("translation_run") is not None]
                        self._settle_paid_request(reservation, costs or [failed_cost])
                    for pidx in batch:
                        data = results_map.get(pidx) or {}
                        run = data.get("translation_run")
                        if run is not None:
                            self._record_translation_stages(run)
                            await self._keep_art(pidx, run)
                            self.report["translated"] += int(run.get("translated") or 0)
                            self.report["unreadable"] += max(
                                0, int(run.get("unreadable") or 0) - len(run.get("blank_ids") or []))
                            self.report["review_flags"] += int(run.get("review") or 0)
                            if run.get("render_error"):
                                _append(self.report["render_errors"], f"Lát {pidx + 1}: {run['render_error']}")
                        if run is not None and run.get("unboxed"):
                            await self._add_unboxed(pidx, run["unboxed"], source_lang)
                        if run is None or run.get("remaining") or run.get("missing_ids") or run.get("story_blank_ids") or run.get("language_issue_ids") or run.get("stale"):
                            only = None if run is None or run.get("remaining") or run.get("stale") else (
                                set(run.get("missing_ids") or []) | set(run.get("story_blank_ids") or []) | set(run.get("language_issue_ids") or []))
                            await self._retry_untranslated(pidx, source_lang, only)
                        finished += 1
                        self._progress(finished, len(indices))

            await asyncio.gather(*(translate_batch_group(b) for b in t_batches))
        self._check_cancel()
        if out_of_budget:
            self.report["translate_out_of_budget"] = True
            _append(self.report["translate_errors"], "Hết ngân sách, các lát còn lại chưa dịch")
        await self._sync_seams()
        sheet = memory.snapshot()
        self.report["characters"] = sheet["characters"][:MAX_REPORT_ITEMS]
        self.report["address"] = sheet["address"][:MAX_REPORT_ITEMS]
        self._progress(len(indices), len(indices), f"Dịch {self.report['translated']} vùng")


class AIModeJobManager:
    def __init__(self, runner_factory=AIModeRunner):
        self._jobs: dict[str, AIModeJob] = {}
        self._runner_factory = runner_factory

    def active_job(self) -> AIModeJob | None:
        return next((job for job in self._jobs.values() if job.status in {"pending", "running"}), None)

    def start(self, settings: AIModeSettings, *, provider, api_key: str, on_finish=None) -> dict:
        if self.active_job() is not None:
            raise RuntimeError("An A.I mode job is already running")
        self._prune()
        job = AIModeJob(job_id=uuid.uuid4().hex, settings=settings)
        job.stages = {key: {"label": label, "status": "pending", "done": 0, "total": 0, "detail": "", "elapsed_s": None}
                      for key, label in STAGES}
        if not provider.tracks_cost:
            job.cost_usd = None
        mode = getattr(settings, "execution_mode", "legacy")
        if mode in ("waterfall", "chapter", "contact_sheet"):
            job.request_ledger.seal_until_plan()
            is_waterfall = mode == "waterfall"
            is_sheet = mode == "contact_sheet"
            labels = {
                "scan": "Chuẩn bị chapter",
                "clean": "Detector và tẩy nền",
                "review": "QC nền cục bộ",
                "translate": (
                    "Thác nước V2.5 · Hybrid Agent Session (L0→L5)"
                    if is_waterfall
                    else (
                        "Dịch Contact Sheet song song & đồng bộ thuật ngữ"
                        if is_sheet
                        else "Dịch chapter và phục hồi có giới hạn"
                    )
                ),
                "polish": (
                    "Đã soát lỗi trong L5 Agent QA"
                    if is_waterfall
                    else ("Đồng bộ thuật ngữ cấp chapter" if is_sheet else "Không hiệu đính dư thừa")
                ),
            }
            for key, label in labels.items():
                job.stages[key]["label"] = label
        self._jobs[job.job_id] = job
        runner = self._runner_factory(job, provider, api_key)
        job.task = asyncio.get_running_loop().create_task(self._run(job, runner, on_finish))
        return self.snapshot(job.job_id)

    async def _run(self, job: AIModeJob, runner, on_finish=None) -> None:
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
                job.stages[key]["status"] = "done"
                job.updated_at = time.time()
                save_job_checkpoint(job)
            report = runner.__dict__.get("report") or {}
            waterfall_report = report.get("waterfall") if isinstance(report.get("waterfall"), dict) else {}
            # Translate-stage errors (incl. waterfall stage blockers) are
            # blockers, not footnotes on a plain "completed".
            has_blockers = bool(
                report.get("editorial_blockers") or report.get("render_layout_blockers")
                or report.get("translate_errors")
                or report.get("waterfall_blockers") or waterfall_report.get("blockers")
                or report.get("translate_out_of_budget")
                or report.get("chapter_billing_blocker")
                or report.get("chapter_budget_exceeded")
                or report.get("chapter_unchecked_slices")
                or report.get("chapter_recovery_pending")
                or report.get("chapter_local_qc_pending")
            )
            job.status = "completed_with_blockers" if has_blockers else "completed"
        except (AIModeCancelled, asyncio.CancelledError) as exc:
            job.cancel_requested = True
            job.status = "cancelled"
            if job.stage:
                job.stages[job.stage]["status"] = "cancelled"
            if isinstance(exc, asyncio.CancelledError):
                raise
        except Exception as exc:
            logger.opt(exception=True).error("A.I mode job {} failed at {}: {}", job.job_id, job.stage, type(exc).__name__)
            job.status = "failed"
            job.error = _detail(exc)[:500]
            if job.stage:
                job.stages[job.stage]["status"] = "failed"
        finally:
            if getattr(job.settings, "execution_mode", "legacy") in ("waterfall", "chapter", "contact_sheet"):
                job.request_ledger.close_chapter()
            active_ledger.reset(ledger_token)
            job.updated_at = time.time()
            if getattr(job.settings, "execution_mode", "legacy") in ("waterfall", "chapter", "contact_sheet"):
                ledger = job.request_ledger.snapshot()
                job.cost_usd = ledger["total_cost_usd"] if ledger["requests"] else 0.0
            elif job.cost_usd is not None:
                job.cost_usd = max(job.cost_usd, job.request_ledger.known_cost())
            save_job_checkpoint(job)
            if on_finish is not None:
                try:
                    await asyncio.to_thread(on_finish, job)
                except Exception as exc:
                    logger.warning("A.I mode finish hook failed: {}", type(exc).__name__)

    def cancel(self, job_id: str) -> dict:
        job = self._get(job_id)
        if job.status in {"pending", "running"}:
            job.cancel_requested = True
        return self.snapshot(job_id)

    def snapshot(self, job_id: str) -> dict:
        job = self._get(job_id)
        ledger = job.request_ledger.snapshot()
        cost = job.cost_usd
        if getattr(job.settings, "execution_mode", "legacy") in ("waterfall", "chapter", "contact_sheet"):
            cost = ledger["total_cost_usd"] if ledger["requests"] else 0.0
        report = copy.deepcopy(job.report)
        progress = report.get("chapter_progress")
        if isinstance(progress, dict) and progress.get("phase") != "done":
            # Include time spent inside an ongoing request or local operation,
            # even while the last completed unit counter stays unchanged.
            phase = progress["phase"]
            timings = progress.setdefault("elapsed_by_phase_s", {})
            if job.stage == "translate":
                until = time.time() if job.status == "running" else job.updated_at
                timings[phase] = round(timings.get(phase, 0.0) + max(0.0, until - progress["sampled_at"]), 3)
        return {
            "job_id": job.job_id,
            "status": job.status,
            "stage": job.stage,
            "stages": [{"key": key, **copy.deepcopy(job.stages[key])} for key, _ in STAGES],
            "chapter_id": job.chapter_id,
            "url": job.settings.url,
            "provider": job.settings.provider,
            "model": job.settings.model,
            "target_lang": job.settings.target_lang,
            "cost_usd": None if cost is None else round(cost, 6),
            "budget_usd": job.settings.budget_usd,
            "request_ledger": ledger,
            "execution_mode": getattr(job.settings, "execution_mode", "legacy"),
            "cancel_requested": job.cancel_requested,
            "error": job.error,
            "report": report,
            "created_at": job.created_at,
            "updated_at": job.updated_at,
        }

    def _get(self, job_id: str) -> AIModeJob:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        return job

    def _prune(self) -> None:
        finished = [job_id for job_id, job in self._jobs.items() if job.status not in {"pending", "running"}]
        while len(self._jobs) >= MAX_RETAINED_JOBS and finished:
            self._jobs.pop(finished.pop(0), None)
