from __future__ import annotations

import asyncio
import math
import os

from typing import Literal
from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, field_validator, model_validator

from app import cloud, series_memory
from app.ai_mode.job import AIModeJobManager, AIModeSettings
from app.ai_mode.queue import AIModeQueueManager, MAX_QUEUE_URLS
from app.ai_providers import bind_cloud_job, normalize_provider_id, unbind_cloud_job, validate_model_name
from app.downloader.series_toc import discover_chapter_urls
from app.manifest_utils import load_manifest_raw
from app.parameters import PIPELINE_DEFAULT_WORKERS
from app.translation.helpers import resolve_text_provider, resolve_vision_provider, validate_lang_code
from app.secret_store import SecretStoreUnavailable, get_provider_api_key
from app.security import MAX_REMOTE_URL_LENGTH, contains_secret_token, validate_chapter_id, validate_url

router = APIRouter(prefix="/api/ai_mode", tags=["ai-mode"])
ai_mode_jobs = AIModeJobManager()
ai_mode_queues = AIModeQueueManager(ai_mode_jobs)
_START_LOCK = asyncio.Lock()


class _AIModeBaseRequest(BaseModel):
    provider: str = "deepseek"
    model: str | None = None
    target_lang: str = "vi"
    budget_usd: float = 0.30
    workers: int = Field(default=PIPELINE_DEFAULT_WORKERS, ge=1, le=8)
    story_notes: str = Field(default="", max_length=1500)
    polish: bool = False
    execution_mode: str = Field(default="waterfall")
    images_per_request: int = Field(default=2, ge=1, le=8)
    translate_provider: str | None = None
    translate_model: str | None = None
    comic_format: Literal["auto", "manhwa", "manga"] = "manhwa"

    @field_validator("execution_mode")
    @classmethod
    def _execution_mode(cls, value: str | None) -> str:
        raw = str(value or "waterfall").strip().lower()
        if raw in ("reader_first", "reader-first", "reader"):
            return "reader_first"
        if raw in ("waterfall", "chapter", "contact_sheet", "legacy", ""):
            return "waterfall"
        raise ValueError(f"Unsupported execution_mode: {value}")

    @field_validator("translate_provider")
    @classmethod
    def _translate_provider(cls, value: str | None) -> str | None:
        return normalize_provider_id(value) if value else None

    @field_validator("translate_model")
    @classmethod
    def _translate_model(cls, value: str | None) -> str | None:
        value = (value or "").strip()
        return validate_model_name(value, default="") if value else None

    @field_validator("provider")
    @classmethod
    def _provider(cls, value: str) -> str:
        return normalize_provider_id(value)

    @field_validator("model")
    @classmethod
    def _model(cls, value: str | None) -> str | None:
        value = (value or "").strip()
        return validate_model_name(value, default="") if value else None

    @field_validator("target_lang")
    @classmethod
    def _lang(cls, value: str) -> str:
        return validate_lang_code(value)

    @field_validator("story_notes")
    @classmethod
    def _story_notes(cls, value: str) -> str:
        if contains_secret_token(str(value or "")):
            raise ValueError("story_notes must not contain API keys or credentials")
        return value

    @field_validator("budget_usd")
    @classmethod
    def _budget(cls, value: float) -> float:
        value = float(value)
        if not math.isfinite(value) or value < 0.01 or value > 2.0:
            raise ValueError("budget_usd must be between 0.01 and 2.0")
        return value


class AIModeStartRequest(_AIModeBaseRequest):
    url: str | None = None
    chapter_id: str | None = None

    @field_validator("url")
    @classmethod
    def _url(cls, value: str | None) -> str | None:
        value = str(value or "").strip()
        if len(value) > MAX_REMOTE_URL_LENGTH:
            raise ValueError("Chapter URL is too long")
        return value or None

    @model_validator(mode="after")
    def _one_source(self) -> "AIModeStartRequest":
        if bool(self.url) == bool(self.chapter_id):
            raise ValueError("Provide exactly one of url and chapter_id")
        return self


class AIModeDiscoverRequest(BaseModel):
    url: str = Field(min_length=1, max_length=MAX_REMOTE_URL_LENGTH)

    @field_validator("url")
    @classmethod
    def _url(cls, value: str) -> str:
        cleaned = str(value or "").strip()
        if not cleaned:
            raise ValueError("URL không được để trống.")
        return cleaned


class AIModeQueueStartRequest(_AIModeBaseRequest):
    urls: list[str] = Field(min_length=1, max_length=MAX_QUEUE_URLS)
    continue_on_error: bool = True

    @field_validator("urls")
    @classmethod
    def _clean_urls(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in values:
            url = str(raw or "").strip()
            if not url:
                continue
            if len(url) > MAX_REMOTE_URL_LENGTH:
                raise ValueError("Chapter URL is too long")
            key = url.rstrip("/")
            if key in seen:
                continue
            seen.add(key)
            cleaned.append(url)
        if not cleaned:
            raise ValueError("Cần ít nhất 1 liên kết chương hợp lệ.")
        if len(cleaned) > MAX_QUEUE_URLS:
            raise ValueError(f"Mỗi hàng đợi tối đa {MAX_QUEUE_URLS} chương.")
        return cleaned


def _snapshot_or_404(job_id: str) -> dict:
    try:
        return ai_mode_jobs.snapshot(job_id)
    except KeyError as exc:
        raise HTTPException(404, "Không tìm thấy tác vụ Chế độ AI.") from exc


def _queue_snapshot_or_404(queue_id: str) -> dict:
    try:
        return ai_mode_queues.snapshot(queue_id)
    except KeyError as exc:
        raise HTTPException(404, "Không tìm thấy hàng đợi Chế độ AI.") from exc


def _cloud_finish_hook(job_token: str):
    def finish(job) -> None:
        cloud.finish_job(
            job_token,
            job.status if job.status in {"completed", "completed_with_blockers", "cancelled"} else "failed",
        )

    return finish


def _ensure_idle() -> None:
    if ai_mode_jobs.active_job() is not None or ai_mode_queues.active_queue() is not None:
        raise HTTPException(409, "Một tác vụ hoặc hàng đợi Chế độ AI khác đang chạy.")


def _free_inodes() -> int:
    from app.config import PROCESSED_DIR

    try:
        st = os.statvfs(PROCESSED_DIR)
        return int(st.f_favail) if st.f_files else -1
    except (OSError, AttributeError):
        return -1


def _download_resumable(chapter_id: str) -> bool:
    """True when a chapter has partial-download state but no manifest yet (4A)."""
    from app.config import PROCESSED_DIR, RAW_DIR

    return (
        not (PROCESSED_DIR / chapter_id / "manifest.json").is_file()
        and (RAW_DIR / chapter_id / "download_state.json").is_file()
    )


def _download_state_comic_format(chapter_id: str) -> str:
    import json as _json

    from app.config import RAW_DIR

    try:
        state = _json.loads(
            (RAW_DIR / chapter_id / "download_state.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return ""
    return str(state.get("comic_format") or "") if isinstance(state, dict) else ""


def _validate_cloud_translate(req: _AIModeBaseRequest) -> tuple[str | None, str | None]:
    if not (req.translate_provider and req.translate_model):
        return (None, None)
    if req.translate_provider != cloud.CLOUD_PROVIDER_ID:
        raise HTTPException(400, "Chế độ AI trên Manga Cloud sẽ dịch lại thông qua Manga Cloud.")
    return (cloud.CLOUD_PROVIDER_ID, validate_model_name(req.translate_model, default=""))


def _resolve_direct_execution(req: _AIModeBaseRequest) -> tuple[object, str, AIModeSettings, object, str]:
    try:
        provider = resolve_vision_provider(req.provider)
        model = validate_model_name(req.model, default=str(provider.default_qc_model or ""))
        api_key = get_provider_api_key(provider.id, provider_label=provider.label)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except SecretStoreUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    if not api_key:
        raise HTTPException(409, f"Chưa cấu hình khóa API cho {provider.label}.")

    translate_provider_id = translate_model_name = None
    text_provider = None
    text_api_key = ""
    if req.translate_provider and req.translate_model:
        try:
            text_provider = resolve_text_provider(req.translate_provider)
            translate_model_name = validate_model_name(req.translate_model, default="")
            text_api_key = get_provider_api_key(text_provider.id, provider_label=text_provider.label)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except SecretStoreUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        if not text_api_key:
            raise HTTPException(409, f"Chưa cấu hình khóa API cho {text_provider.label}.")
        translate_provider_id = text_provider.id

    settings = AIModeSettings(
        url="",
        provider=provider.id,
        model=model,
        target_lang=req.target_lang,
        budget_usd=req.budget_usd,
        workers=req.workers,
        story_notes=req.story_notes,
        polish=req.polish,
        images_per_request=req.images_per_request,
        execution_mode=req.execution_mode,
        comic_format=req.comic_format,
        translate_provider=translate_provider_id,
        translate_model=translate_model_name,
    )
    return provider, api_key, settings, text_provider, text_api_key


async def _start_cloud_job(
    url: str,
    req: _AIModeBaseRequest,
    translate_provider_id: str | None,
    translate_model_name: str | None,
    ledger_carry: dict | None = None,
    route_updates: dict | None = None,
) -> dict:
    reservation = await run_in_threadpool(cloud.reserve_job)
    provider = cloud.cloud_provider(str(reservation.get("model") or ""))
    settings = AIModeSettings(
        url=url,
        chapter_id=None,
        provider=provider.id,
        model=provider.default_qc_model,
        target_lang=req.target_lang,
        budget_usd=float(reservation.get("cost_cap_usd") or req.budget_usd),
        workers=req.workers,
        story_notes=req.story_notes,
        execution_mode=req.execution_mode,
        comic_format=req.comic_format,
        translate_provider=translate_provider_id,
        translate_model=translate_model_name,
    )
    job_token = str(reservation["job_token"])
    if route_updates:
        for update in route_updates.values():
            if isinstance(update, dict):
                if not update.get("api_key"):
                    update["api_key"] = job_token
                if update.get("fallback_provider") is not None and not update.get("fallback_api_key"):
                    update["fallback_api_key"] = job_token
    bound = bind_cloud_job(provider, job_token)
    try:
        return ai_mode_jobs.start(
            settings, provider=provider, api_key=job_token,
            on_finish=_cloud_finish_hook(job_token),
            translate_provider=provider if translate_provider_id else None,
            translate_api_key=job_token if translate_provider_id else "",
            ledger_carry=ledger_carry,
            route_updates=route_updates,
        )
    except Exception:
        await run_in_threadpool(cloud.finish_job, job_token, "cancelled")
        raise
    finally:
        unbind_cloud_job(bound)


@router.post("/start")
async def start_ai_mode(req: AIModeStartRequest) -> dict:
    return await _start_ai_mode(req)


async def _start_ai_mode(
    req: AIModeStartRequest,
    *,
    ledger_carry: dict | None = None,
    route_updates: dict | None = None,
    resume_source_url: str = "",
    report_carry: dict | None = None,
    auto_resume_attempts: int = 0,
) -> dict:
    if req.chapter_id:
        await run_in_threadpool(validate_chapter_id, req.chapter_id)
        if not await run_in_threadpool(_download_resumable, req.chapter_id):
            try:
                await run_in_threadpool(load_manifest_raw, req.chapter_id)
            except HTTPException:
                # Resume of a job killed before download state existed:
                # the saved source URL restarts the download (4A review).
                if not resume_source_url:
                    raise
    else:
        await run_in_threadpool(validate_url, req.url)
    # Model preflight (local execution only; cloud runs models
    # server-side): a chapter that cannot finish (missing detector /
    # LaMa weights, e.g. a fresh worktree) must fail at start with the
    # missing list, not die mid-clean after burning API calls.
    if req.provider != cloud.CLOUD_PROVIDER_ID:
        from app.config import PROCESSED_DIR, check_models

        missing_models = await run_in_threadpool(check_models, req.comic_format)
        if missing_models:
            raise HTTPException(
                503,
                "Thiếu model bắt buộc: " + ", ".join(missing_models)
                + ". Chạy trình cài đặt để tải model rồi thử lại.",
            )
        # File-count (inode) preflight: a chapter writes thousands of
        # small files (masks, locks, state); starting one with a nearly
        # exhausted file quota kills it mid-stage with Errno 122.
        free_inodes = await run_in_threadpool(_free_inodes)
        if 0 <= free_inodes < 5000:
            raise HTTPException(
                503,
                f"Sắp hết quota file trên đĩa (còn {free_inodes} file). "
                "Hãy dọn dữ liệu chương cũ rồi thử lại.",
            )
    async with _START_LOCK:
        _ensure_idle()
        if req.provider == cloud.CLOUD_PROVIDER_ID:
            if req.chapter_id:
                raise HTTPException(400, "chapter_id chỉ dùng cục bộ; Manga Cloud bắt đầu từ URL.")
            translate_provider_id, translate_model_name = _validate_cloud_translate(req)
            try:
                return await _start_cloud_job(
                    req.url or "", req, translate_provider_id, translate_model_name,
                    ledger_carry=ledger_carry, route_updates=route_updates,
                )
            except RuntimeError as exc:
                raise HTTPException(409, str(exc)) from exc

        provider, api_key, base_settings, text_provider, text_api_key = await run_in_threadpool(
            _resolve_direct_execution, req
        )
        settings = AIModeSettings(
            # A resumed chapter_id job keeps its original source URL in
            # settings (series-memory keying) even though the start
            # request itself carries chapter_id as its one source.
            url=req.url or resume_source_url or "",
            chapter_id=req.chapter_id,
            provider=base_settings.provider,
            model=base_settings.model,
            target_lang=base_settings.target_lang,
            budget_usd=base_settings.budget_usd,
            workers=base_settings.workers,
            story_notes=base_settings.story_notes,
            polish=base_settings.polish,
            images_per_request=base_settings.images_per_request,
            execution_mode=base_settings.execution_mode,
            comic_format=base_settings.comic_format,
            translate_provider=base_settings.translate_provider,
            translate_model=base_settings.translate_model,
        )
        try:
            return ai_mode_jobs.start(
                settings, provider=provider, api_key=api_key,
                translate_provider=text_provider,
                translate_api_key=text_api_key,
                ledger_carry=ledger_carry,
                route_updates=route_updates,
                report_carry=report_carry,
                auto_resume_attempts=auto_resume_attempts,
            )
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc


@router.post("/queue/discover")
async def discover_queue_chapters(req: AIModeDiscoverRequest) -> dict:
    await run_in_threadpool(validate_url, req.url)
    chapters = await run_in_threadpool(discover_chapter_urls, req.url)
    return {"url": req.url, "chapters": chapters}


@router.post("/queue/start")
async def start_ai_mode_queue(req: AIModeQueueStartRequest) -> dict:
    for url in req.urls:
        await run_in_threadpool(validate_url, url)
    async with _START_LOCK:
        _ensure_idle()

        if req.provider == cloud.CLOUD_PROVIDER_ID:
            translate_provider_id, translate_model_name = _validate_cloud_translate(req)
            base_settings = AIModeSettings(
                url=req.urls[0],
                provider=cloud.CLOUD_PROVIDER_ID,
                model="",
                target_lang=req.target_lang,
                budget_usd=req.budget_usd,
                workers=req.workers,
                story_notes=req.story_notes,
                execution_mode=req.execution_mode,
                comic_format=req.comic_format,
                translate_provider=translate_provider_id,
                translate_model=translate_model_name,
            )

            async def starter(item_settings: AIModeSettings) -> dict:
                return await _start_cloud_job(item_settings.url, req, translate_provider_id, translate_model_name)
        else:
            provider, api_key, base_settings, text_provider, text_api_key = await run_in_threadpool(
                _resolve_direct_execution, req
            )

            async def starter(item_settings: AIModeSettings) -> dict:
                return ai_mode_jobs.start(
                    item_settings, provider=provider, api_key=api_key,
                    translate_provider=text_provider, translate_api_key=text_api_key,
                )

        try:
            return ai_mode_queues.start(
                req.urls,
                base_settings,
                item_starter=starter,
                continue_on_error=req.continue_on_error,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc


@router.get("/active")
async def active_ai_mode_job() -> dict:
    job = ai_mode_jobs.active_job()
    return {
        "job": ai_mode_jobs.snapshot(job.job_id) if job else None,
        "queue": ai_mode_queues.active_snapshot(),
    }


@router.get("/resumable")
async def list_resumable_ai_mode_jobs() -> dict:
    from app.ai_mode.checkpoint import list_resumable_jobs

    active = ai_mode_jobs.active_job()
    active_ids = {active.chapter_id} if (active and active.chapter_id) else set()
    items = await run_in_threadpool(list_resumable_jobs, active_chapter_ids=active_ids)
    return {"items": items}


@router.post("/resumable/{chapter_id}/resume")
async def resume_ai_mode_job(chapter_id: str) -> dict:
    return await _resume_chapter_job(chapter_id)


async def _resume_chapter_job(
    chapter_id: str, *, auto_resume_attempts: int | None = None
) -> dict:
    """Resume a checkpointed job without HTTP, shared by manual and auto resume (4A)."""
    from app.ai_mode.checkpoint import load_job_checkpoint

    await run_in_threadpool(validate_chapter_id, chapter_id)
    checkpoint = await run_in_threadpool(load_job_checkpoint, chapter_id)
    if not checkpoint or not isinstance(checkpoint.get("settings"), dict):
        raise HTTPException(404, "Không tìm thấy điểm lưu Chế độ AI cho chương này.")
    if str(checkpoint.get("status") or "").lower() == "completed":
        raise HTTPException(409, "Chương này đã hoàn tất, không thể tiếp tục từ điểm lưu cũ.")
    saved = checkpoint["settings"]
    manifest: dict = {}
    state_comic_format = ""
    if await run_in_threadpool(_download_resumable, chapter_id):
        state_comic_format = await run_in_threadpool(
            _download_state_comic_format, chapter_id
        )
    elif not str(saved.get("url") or ""):
        manifest = await run_in_threadpool(load_manifest_raw, chapter_id)
    else:
        # Killed before download state existed: the saved URL restarts
        # the download into the same chapter id (4A review).
        try:
            manifest = await run_in_threadpool(load_manifest_raw, chapter_id)
        except HTTPException:
            manifest = {}
    try:
        budget_usd = float(saved.get("budget_usd") if saved.get("budget_usd") is not None else 0.30)
        workers = int(saved.get("workers") if saved.get("workers") is not None else 2)
        images_per_request = int(saved.get("images_per_request") if saved.get("images_per_request") is not None else 2)
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, f"Điểm lưu Chế độ AI có tham số số không hợp lệ: {exc}") from exc
    req = AIModeStartRequest(
        url=None,
        chapter_id=chapter_id,
        provider=str(saved.get("provider") or "gemini"),
        model=str(saved.get("model") or ""),
        target_lang=str(saved.get("target_lang") or "vi"),
        budget_usd=budget_usd,
        workers=workers,
        story_notes=str(saved.get("story_notes") or ""),
        polish=bool(saved.get("polish") or False),
        images_per_request=images_per_request,
        execution_mode=str(saved.get("execution_mode") or "waterfall"),
        comic_format=str(
            saved.get("comic_format") or state_comic_format
            or manifest.get("comic_format") or "manhwa"
        ),
        translate_provider=saved.get("translate_provider") or None,
        translate_model=saved.get("translate_model") or None,
    )
    # Restore lane fallbacks recorded in the checkpoint; current lane
    # provider/model already ride in the saved settings above.
    route_updates: dict = {}
    saved_routes = checkpoint.get("routes")
    if isinstance(saved_routes, dict) and isinstance(saved_routes.get("roles"), dict):
        targets: dict[str, AIModeRouteTarget] = {}
        for role, role_state in saved_routes["roles"].items():
            if role not in ("vision", "text") or not isinstance(role_state, dict):
                continue
            fallback = role_state.get("fallback")
            if not isinstance(fallback, dict) or not fallback.get("provider") or not fallback.get("model"):
                continue
            if role == "vision":
                cur_provider, cur_model = req.provider, req.model or ""
            else:
                cur_provider = req.translate_provider or req.provider
                cur_model = req.translate_model or req.model or ""
            if cur_provider and cur_model:
                targets[role] = AIModeRouteTarget(
                    provider=str(cur_provider),
                    model=str(cur_model),
                    fallback_provider=str(fallback["provider"]),
                    fallback_model=str(fallback["model"]),
                )
        if targets:
            route_updates = await run_in_threadpool(
                _route_updates_from_targets,
                targets,
                job_provider_id=req.provider,
                cloud_key="",
            )
    return await _start_ai_mode(
        req,
        ledger_carry=checkpoint.get("request_ledger"),
        route_updates=route_updates or None,
        resume_source_url=str(saved.get("url") or ""),
        report_carry=checkpoint.get("report_errors") if isinstance(checkpoint.get("report_errors"), dict) else None,
        auto_resume_attempts=(
            int(checkpoint.get("auto_resume_attempts") or 0)
            if auto_resume_attempts is None
            else int(auto_resume_attempts)
        ),
    )


def _auto_resume_preflight(saved: dict) -> str | None:
    """Return None, "transient", or "validation" before consuming an attempt (4A)."""
    from app.config import check_models

    if check_models(str(saved.get("comic_format") or "manhwa")):
        return "transient"
    free_inodes = _free_inodes()
    if 0 <= free_inodes < 5000:
        return "transient"
    try:
        provider = resolve_vision_provider(str(saved.get("provider") or ""))
        validate_model_name(str(saved.get("model") or ""), default=str(provider.default_qc_model or ""))
        api_key = get_provider_api_key(provider.id, provider_label=provider.label)
    except ValueError:
        return "validation"
    except SecretStoreUnavailable:
        return "transient"
    except HTTPException as exc:
        # e.g. a custom provider whose saved chat_url no longer validates.
        return "validation" if exc.status_code in (400, 404) else "transient"
    if not api_key:
        return "transient"
    return None


async def _auto_resume_interrupted() -> None:
    """Restart interrupted jobs once at startup, attempt-capped (4A)."""
    from pydantic import ValidationError

    from app.ai_mode.checkpoint import (
        MAX_AUTO_RESUME_ATTEMPTS,
        bump_auto_resume_attempts,
        list_resumable_jobs,
        mark_auto_resume_blocked,
        refund_auto_resume_attempt,
    )
    from app.logging_config import logger

    try:
        while True:
            if ai_mode_jobs.active_job() is not None or ai_mode_queues.active_queue() is not None:
                return
            items = await run_in_threadpool(list_resumable_jobs, active_chapter_ids=set())
            candidates = [
                item for item in items
                if item.get("status") == "interrupted"
                and not item.get("auto_resume_blocked")
                and int(item.get("auto_resume_attempts") or 0) < MAX_AUTO_RESUME_ATTEMPTS
                and isinstance(item.get("settings"), dict)
                and str(item["settings"].get("provider") or "") != cloud.CLOUD_PROVIDER_ID
            ]
            if not candidates:
                return
            candidate = candidates[0]
            chapter_id = str(candidate.get("chapter_id") or "")
            if not chapter_id:
                return
            preflight = await run_in_threadpool(
                _auto_resume_preflight, candidate["settings"]
            )
            if preflight == "transient":
                logger.info(
                    "Auto-resume for chapter {} deferred (preflight: transient)", chapter_id
                )
                return
            if preflight == "validation":
                await run_in_threadpool(mark_auto_resume_blocked, chapter_id, "validation")
                continue
            attempts = await run_in_threadpool(bump_auto_resume_attempts, chapter_id)
            if attempts is None:
                return
            try:
                await _resume_chapter_job(chapter_id, auto_resume_attempts=attempts)
            except HTTPException as exc:
                if exc.status_code in (400, 404):
                    await run_in_threadpool(
                        mark_auto_resume_blocked, chapter_id, "validation"
                    )
                    continue
                # Lost the start race (409) or a transient gate (503):
                # the job never ran, so the attempt must not burn the cap.
                await run_in_threadpool(refund_auto_resume_attempt, chapter_id)
                logger.warning(
                    "Auto-resume for chapter {} stopped: HTTP {}", chapter_id, exc.status_code
                )
                return
            except ValidationError:
                await run_in_threadpool(
                    mark_auto_resume_blocked, chapter_id, "validation"
                )
                continue
            except Exception:
                logger.opt(exception=True).warning(
                    "Auto-resume for chapter {} failed unexpectedly", chapter_id
                )
                return
            logger.info(
                "Auto-resumed interrupted chapter {} (attempt {}/{})",
                chapter_id, attempts, MAX_AUTO_RESUME_ATTEMPTS,
            )
            # One job at a time: wait for it to finish before the next.
            while ai_mode_jobs.active_job() is not None:
                await asyncio.sleep(2)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.opt(exception=True).warning("Auto-resume loop stopped unexpectedly")


@router.delete("/resumable/{chapter_id}")
async def dismiss_resumable_ai_mode_job(chapter_id: str) -> dict:
    from app.ai_mode.checkpoint import clear_job_checkpoint

    await run_in_threadpool(validate_chapter_id, chapter_id)
    removed = await run_in_threadpool(clear_job_checkpoint, chapter_id)
    return {"ok": True, "removed": removed}


@router.get("/queue/{queue_id}")
async def ai_mode_queue_status(queue_id: str) -> dict:
    return _queue_snapshot_or_404(queue_id)


@router.post("/queue/{queue_id}/cancel")
async def cancel_ai_mode_queue(queue_id: str) -> dict:
    try:
        return ai_mode_queues.cancel(queue_id)
    except KeyError as exc:
        raise HTTPException(404, "Không tìm thấy hàng đợi Chế độ AI.") from exc


class AIModeRouteTarget(BaseModel):
    provider: str
    model: str
    fallback_provider: str | None = None
    fallback_model: str | None = None
    clear_fallback: bool = False

    @field_validator("provider", "fallback_provider")
    @classmethod
    def _provider(cls, value: str | None) -> str | None:
        return normalize_provider_id(value) if value else None

    @field_validator("model")
    @classmethod
    def _model(cls, value: str) -> str:
        value = (value or "").strip()
        if not value:
            raise ValueError("model must not be blank")
        return validate_model_name(value, default="")

    @field_validator("fallback_model")
    @classmethod
    def _fallback_model(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("fallback_model must not be blank")
        return validate_model_name(value, default="")


class AIModeRouteRequest(BaseModel):
    """Mid-job lane swap: per-pass targets, or one target with ``pass``."""

    vision: AIModeRouteTarget | None = None
    text: AIModeRouteTarget | None = None
    lane: Literal["vision", "text"] | None = Field(default=None, alias="pass")
    provider: str | None = None
    model: str | None = None
    fallback_provider: str | None = None
    fallback_model: str | None = None
    clear_fallback: bool = False

    model_config = {"populate_by_name": True}

    @field_validator("provider", "fallback_provider")
    @classmethod
    def _provider(cls, value: str | None) -> str | None:
        return normalize_provider_id(value) if value else None

    @field_validator("model", "fallback_model")
    @classmethod
    def _model(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("model must not be blank")
        return validate_model_name(value, default="")

    @model_validator(mode="after")
    def _at_least_one_lane(self) -> "AIModeRouteRequest":
        if self.vision is None and self.text is None and not (self.lane and self.provider and self.model):
            raise ValueError("Provide vision/text targets, or pass + provider + model")
        return self

    def targets(self) -> dict[str, AIModeRouteTarget]:
        out: dict[str, AIModeRouteTarget] = {}
        if self.vision is not None:
            out["vision"] = self.vision
        if self.text is not None:
            out["text"] = self.text
        if self.lane and self.provider and self.model:
            out[self.lane] = AIModeRouteTarget(
                provider=self.provider,
                model=self.model,
                fallback_provider=self.fallback_provider,
                fallback_model=self.fallback_model,
                clear_fallback=self.clear_fallback,
            )
        return out


def _resolve_lane(role: str, provider_id: str, model: str, *, job_provider_id: str, cloud_key: str = ""):
    """Resolve one lane target to (provider, api_key) with route-endpoint errors."""
    if job_provider_id == cloud.CLOUD_PROVIDER_ID and provider_id != cloud.CLOUD_PROVIDER_ID:
        # A cloud job's lanes stay on the cloud gateway: routing to a local
        # provider would spend local keys against a cloud reservation and
        # permanently break resume (cloud validation rejects local lanes).
        raise HTTPException(400, "Cloud jobs can only route lanes to Manga Cloud")
    if provider_id == cloud.CLOUD_PROVIDER_ID:
        if job_provider_id != cloud.CLOUD_PROVIDER_ID:
            raise HTTPException(400, "Manga Cloud chỉ dùng được cho tác vụ Manga Cloud.")
        return cloud.cloud_provider(model), cloud_key
    try:
        provider = (
            resolve_vision_provider(provider_id)
            if role == "vision"
            else resolve_text_provider(provider_id)
        )
        api_key = get_provider_api_key(provider.id, provider_label=provider.label)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except SecretStoreUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    if not api_key:
        raise HTTPException(409, f"Chưa cấu hình khóa API cho {provider.label}.")
    return provider, api_key


def _route_updates_from_targets(
    targets: dict[str, AIModeRouteTarget], *, job_provider_id: str, cloud_key: str = ""
) -> dict:
    updates: dict = {}
    for role, target in targets.items():
        provider, api_key = _resolve_lane(
            role, target.provider, target.model,
            job_provider_id=job_provider_id, cloud_key=cloud_key,
        )
        update: dict = {
            "provider": provider,
            "model": target.model,
            "api_key": api_key,
            "clear_fallback": target.clear_fallback,
        }
        if target.fallback_provider and target.fallback_model:
            fb_provider, fb_key = _resolve_lane(
                role, target.fallback_provider, target.fallback_model,
                job_provider_id=job_provider_id, cloud_key=cloud_key,
            )
            update["fallback_provider"] = fb_provider
            update["fallback_model"] = target.fallback_model
            update["fallback_api_key"] = fb_key
        updates[role] = update
    return updates


@router.post("/jobs/{job_id}/route")
async def route_ai_mode_job(job_id: str, req: AIModeRouteRequest) -> dict:
    """Swap vision/text lanes mid-job; applies to the next physical request."""
    try:
        job = ai_mode_jobs.get_job(job_id)
    except KeyError as exc:
        raise HTTPException(404, "Không tìm thấy tác vụ Chế độ AI.") from exc
    runner = getattr(job, "runner", None)
    # Cloud identity is immutable (job.cloud, set at start); settings.provider
    # is rewritten by vision swaps and must not decide cloud-ness.
    job_provider_id = (
        cloud.CLOUD_PROVIDER_ID if getattr(job, "cloud", False) else job.settings.provider
    )
    cloud_key = str(getattr(runner, "api_key", "") or "") if job_provider_id == cloud.CLOUD_PROVIDER_ID else ""
    updates = await run_in_threadpool(
        _route_updates_from_targets,
        req.targets(),
        job_provider_id=job_provider_id,
        cloud_key=cloud_key,
    )
    try:
        return ai_mode_jobs.route(job_id, updates)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/jobs/{job_id}")
async def ai_mode_job_status(job_id: str) -> dict:
    return _snapshot_or_404(job_id)


@router.post("/jobs/{job_id}/cancel")
async def cancel_ai_mode_job(job_id: str) -> dict:
    try:
        return ai_mode_jobs.cancel(job_id)
    except KeyError as exc:
        raise HTTPException(404, "Không tìm thấy tác vụ Chế độ AI.") from exc


class SeriesMemoryRequest(BaseModel):
    url: str = Field(max_length=MAX_REMOTE_URL_LENGTH)
    text: str | None = Field(default=None, max_length=60000)
    notes: str | None = Field(default=None, max_length=1500)

    @field_validator("text", "notes")
    @classmethod
    def _reject_secrets(cls, value: str | None) -> str | None:
        if value and contains_secret_token(value):
            raise ValueError("Series memory must not contain API keys or credentials")
        return value


def _series_key(url: str) -> str:
    key = series_memory.series_key(url)
    if not key:
        raise HTTPException(400, "This URL does not name a series")
    return key


@router.get("/series")
def list_series_memory() -> list[dict]:
    return series_memory.list_series()


@router.post("/series/read")
def read_series_memory(req: SeriesMemoryRequest) -> dict:
    key = _series_key(req.url)
    data = series_memory.load(key)
    return {"key": key, "text": series_memory.to_text(data), "notes": data["notes"], "chapters": len(data["chapters"])}


@router.post("/series/save")
def save_series_memory(req: SeriesMemoryRequest) -> dict:
    key = _series_key(req.url)

    def edit(current: dict) -> dict:
        data = series_memory.from_text(req.text if req.text is not None else series_memory.to_text(current), current)
        if req.notes is not None:
            data["notes"] = req.notes
        return series_memory.lock_manual_entries(data) if req.text is not None else data

    data = series_memory.update(key, edit)
    return {"key": key, "text": series_memory.to_text(data), "notes": data["notes"], "chapters": len(data["chapters"])}
