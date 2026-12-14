from __future__ import annotations

import copy

from fastapi import HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, field_validator

from app.config import PROCESSED_DIR, RAW_DIR
from app.ai_providers import (
    PROVIDERS,
    cloud_job_provider,
    normalize_provider_id,
    resolve_provider,
    validate_model_name,
)
from app.manifest_utils import (
    get_manifest_lock,
    invalidate_page_render,
    load_manifest_raw,
    save_manifest_raw,
    urlify_manifest,
)
from app.detector.bubble_mask import mask_inscribed_rect
from app.render.balloon_layout import box_bounds
from app.render.font_catalog import FontNotFoundError, resolve_font_id
from app.render.page_renderer import letter_box
from app.secret_store import (
    SecretStoreUnavailable,
    get_provider_api_key,
    get_provider_config,
)
from app.security import validate_chapter_id, validate_url, validate_managed_path
from app.schemas import RenderRequest
from app.routers.render_commit import render_page
from app.text_objects import auto_object_id, clear_resolved_untranslated, ensure_page_text_objects, language_retry_required
from app.region_policy import text_object_in_preserve_region
from app.translation.cost import preflight_cost_usd
from app.pipelines import resolve_pipeline_profile
from app.translation.reading_order import ordered_translation_items, z_order
from app.translation.vision import VisionPageTranslator, _filter_foreign_lines, collapse_repeated_lines, drawn_in_art
from app.translation.context import ChapterMemory, DeferredChapterMemory


def validate_lang_code(value: str) -> str:
    value = (value or "").strip().lower()
    if not value or len(value) > 20 or not all(c.isalnum() or c in "-_" for c in value):
        raise ValueError("Invalid language code")
    return value


class TranslateChapterRequest(BaseModel):
    chapter_id: str
    source_lang: str = "ja"
    target_lang: str = "vi"
    budget_usd: float = 0.02
    force: bool = False
    provider: str = "deepseek"
    model: str | None = None

    @field_validator("provider")
    @classmethod
    def _provider(cls, value: str) -> str:
        return normalize_provider_id(value)

    @field_validator("model")
    @classmethod
    def _model(cls, value: str | None) -> str | None:
        return None if value is None else validate_model_name(value, default="")

    @field_validator("source_lang", "target_lang")
    @classmethod
    def _lang(cls, value: str) -> str:
        return validate_lang_code(value)

    @field_validator("budget_usd")
    @classmethod
    def _budget(cls, value: float) -> float:
        if value < 0.001 or value > 0.25:
            raise ValueError("budget_usd must be between 0.001 and 0.25")
        return float(value)


def _find_object(page: dict, object_id: str) -> dict | None:
    return next(
        (
            obj
            for obj in (page.get("text_objects") or [])
            if isinstance(obj, dict) and str(obj.get("id")) == object_id
        ),
        None,
    )


def _apply_ai_font_choice(obj: dict, choice: dict | None) -> None:
    if not isinstance(choice, dict):
        return
    font_id = str(choice.get("font_id") or "").strip()
    font_mode = str(choice.get("font_mode") or "ai").strip().lower()
    if not font_id:
        return
    if font_id == "auto":
        if obj.get("font_selection_mode") != "user":
            obj["font_ai_id"] = "auto"
            obj["font_selection_mode"] = "auto"
            obj.setdefault("style", {})["font"] = "auto"
        return
    try:
        resolve_font_id(font_id)
    except (FontNotFoundError, OSError, ValueError):
        obj["font_ai_rejection"] = {"font_id": font_id, "reason": "unknown_catalog_id"}
        return
    if font_mode == "ai" and obj.get("font_selection_mode") != "user":
        obj["font_ai_id"] = font_id
        obj["font_selection_mode"] = "ai"


class TranslateVisionPageRequest(TranslateChapterRequest):
    page_index: int = Field(ge=0)
    max_objects: int | None = Field(default=None, ge=1, le=100)
    object_ids: list[str] | None = Field(default=None, max_length=100)
    translate_provider: str | None = None
    translate_model: str | None = None

    @field_validator("translate_provider")
    @classmethod
    def _translate_provider(cls, value: str | None) -> str | None:
        return normalize_provider_id(value) if value else None

    @field_validator("translate_model")
    @classmethod
    def _translate_model(cls, value: str | None) -> str | None:
        return None if value is None else validate_model_name(value, default="")


def _resolve_vision_provider(provider_id: str):
    normalized = normalize_provider_id(provider_id)
    cloud = cloud_job_provider(normalized)
    if cloud is not None:
        provider = cloud
    elif normalized in PROVIDERS:
        provider = PROVIDERS[normalized]
    else:
        stored = get_provider_config(normalized)
        if not isinstance(stored, dict):
            raise ValueError(f"Custom AI provider is not configured: {normalized}")
        provider = resolve_provider(
            normalized, label=stored.get("label"), protocol=stored.get("protocol"),
            api_base=stored.get("api_base"),
        )
        validate_url(str(provider.chat_url))
    if not provider.supports_visual_qc:
        raise ValueError(f"{provider.label} does not support image inputs")
    return provider


def _resolve_text_provider(provider_id: str):
    normalized = normalize_provider_id(provider_id)
    cloud = cloud_job_provider(normalized)
    if cloud is not None:
        provider = cloud
    elif normalized in PROVIDERS:
        provider = PROVIDERS[normalized]
    else:
        stored = get_provider_config(normalized)
        if not isinstance(stored, dict):
            raise ValueError(f"Custom AI provider is not configured: {normalized}")
        provider = resolve_provider(
            normalized, label=stored.get("label"), protocol=stored.get("protocol"),
            api_base=stored.get("api_base"),
        )
        validate_url(str(provider.chat_url))
    return provider


def _record_language_validation(obj: dict, value: str, source: str, target_lang: str) -> bool:
    obj["translation_target_lang"] = target_lang
    failed = (target_lang.lower() in {"vi", "vie", "vietnamese"}
              and _filter_foreign_lines(value, source).strip() != value.strip())
    if failed:
        obj["translation_language_issue"] = value.strip()
        obj["needs_review"] = True
    else:
        obj.pop("translation_language_issue", None)
    return failed


def _vision_candidates(page: dict, *, force: bool, reading_order: str | None = None) -> list[dict]:
    from app.ocr.visual_metadata import has_raw_color_profile

    candidates: list[dict] = []
    seen: set[str] = set()
    completed: set[str] = set()
    for obj in page.get("text_objects") or []:
        if not isinstance(obj, dict) or not obj.get("id") or obj.get("source_missing") or obj.get("joined_into"):
            continue
        if text_object_in_preserve_region(page, obj):
            continue
        obj_id = str(obj["id"])
        if obj_id in seen:
            raise ValueError(f"Duplicate text-object ID: {obj_id}")
        seen.add(obj_id)
        if not force and str(obj.get("translation") or "").strip() and not language_retry_required(obj):
            completed.add(obj_id)
        region = obj.get("region")
        if not isinstance(region, dict):
            continue
        try:
            rect = [int(region[key]) for key in ("x1", "y1", "x2", "y2")]
        except (KeyError, ValueError, TypeError):
            continue
        if rect[2] <= rect[0] or rect[3] <= rect[1]:
            continue
        candidate = {
            "id": obj_id,
            "text": str(obj.get("ocr_text") or "").strip(),
            "region": rect,
            "fit_region": list(letter_box(obj, tuple(rect)) or rect),
            "initial_translation": str(obj.get("translation") or ""),
        }
        profile = obj.get("ocr_color_profile")
        if has_raw_color_profile(profile):
            candidate["source_ink"] = profile["fill"]
        mask = obj.get("bubble_mask")
        source = box_bounds(obj.get("letter_bounds"))
        if source and obj.get("verified_balloon") and isinstance(mask, dict) and mask.get("kind") == "bubble":
            inscribed = mask_inscribed_rect(mask)
            fit_region = (
                list(inscribed)
                if inscribed[2] > inscribed[0] and inscribed[3] > inscribed[1]
                else candidate["fit_region"]
            )
            candidate.update(
                balloon_mask=mask, balloon_sources=list(obj.get("source_boxes") or []),
                source_region=list(source),
                fit_region=fit_region, source_cap_px=obj.get("source_cap_px"),
            )
        candidates.append(candidate)
    # Assign ranks before filtering completed or explicitly selected objects.
    ordered = ordered_translation_items(candidates, reading_order=reading_order)
    return [{**candidate, "_reading_rank": rank}
            for rank, candidate in enumerate(ordered)
            if candidate["id"] not in completed]


def prepare_page_balloons(chapter_id: str, page_index: int) -> int:
    from app.image_io import read_image
    from app.render.balloon_layout import plan_balloon_regions
    from app.region_policy import page_preserve_regions

    with get_manifest_lock(chapter_id):
        manifest = load_manifest_raw(chapter_id)
        pages = manifest.get("pages", [])
        if not 0 <= page_index < len(pages):
            return 0
        page = pages[page_index]
        if ("balloons" in page or page.get("process_required") or page.get("skipped")
                or not page.get("original") or not page.get("clean")):
            return 0
        original_path = validate_managed_path(page["original"], RAW_DIR / chapter_id)
        clean_path = validate_managed_path(page["clean"], PROCESSED_DIR / chapter_id)
        checks = ("original", "clean", "source_revision", "clean_revision", "process_revision",
                  "process_required", "skipped", "preserve_regions", "stitch_core", "boxes")
        snapshot = {key: page.get(key) for key in checks}
        allow_merge = resolve_pipeline_profile(manifest).allow_multi_box_balloon_merge

    if not original_path.is_file() or not clean_path.is_file():
        return 0
    boxes = snapshot["boxes"] or []
    if boxes:
        try:
            original, clean = read_image(original_path), read_image(clean_path)
        except (OSError, ValueError):
            return 0
        if original.shape[:2] != clean.shape[:2]:
            return 0
        stitch = snapshot["stitch_core"] if isinstance(snapshot["stitch_core"], dict) else {}
        y0 = int(stitch.get("source_y1") or 0)
        cy1 = stitch.get("core_source_y1")
        cy2 = stitch.get("core_source_y2")
        core = ((int(cy1) if cy1 is not None else y0) - y0,
                (int(cy2) if cy2 is not None else y0 + original.shape[0]) - y0)
        plans = plan_balloon_regions(original, clean, boxes, core=core,
                                     preserve_regions=page_preserve_regions(page),
                                     allow_multi_box_merge=allow_merge)
    else:
        plans = []

    with get_manifest_lock(chapter_id):
        manifest = load_manifest_raw(chapter_id)
        pages = manifest.get("pages", [])
        if page_index >= len(pages) or any(pages[page_index].get(key) != val for key, val in snapshot.items()):
            return 0
        page = pages[page_index]
        if "balloons" in page:
            return 0
        count_before = len(page.get("text_objects") or [])
        page["balloons"] = plans
        created, changed = ensure_page_text_objects(page)
        if changed:
            invalidate_page_render(manifest, page_index)
        save_manifest_raw(chapter_id, manifest)
        if changed:
            from app.dependencies import pipeline

            pipeline._sync_output_dir(chapter_id, manifest, [page_index])
        return max(0, count_before + created - len(page.get("text_objects") or []))


_SFX_LIKE_ROLES = frozenset({"sfx", "free_text"})


def _norm_text(value: str) -> str:
    return " ".join(str(value or "").split()).lower()


def _rects_overlap(a: list[int], b: list[int]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _duplicate_reason(value: str, source: str, rect: list[int],
                      other_value: str, other_source: str, other_rect: list[int]) -> str | None:
    if _norm_text(value) != _norm_text(other_value) or not _norm_text(value):
        return None
    if _rects_overlap(rect, other_rect):
        a, b = _norm_text(source), _norm_text(other_source)
        # Require substantial overlap AND matching source evidence.
        x1,y1,x2,y2 = rect
        a1,b1,a2,b2 = other_rect
        intersection = max(0,min(x2,a2)-max(x1,a1))*max(0,min(y2,b2)-max(y1,b1))
        if intersection >= .8*min(max(1,(x2-x1)*(y2-y1)), max(1,(a2-a1)*(b2-b1))) and a and a == b:
            return "overlap"
    return None


def _independent_balloons(a, b):
    return bool(a and b and set(a).isdisjoint(b))


def _duplicate_translation_ids(candidates: list[dict], translated) -> dict[str, str]:
    sources = getattr(translated, "sources", {}) or {}
    translations = getattr(translated, "translations", {}) or {}
    by_value: dict[str, list[dict]] = {}
    for candidate in candidates:
        value = _norm_text(translations.get(candidate["id"]))
        if value:
            by_value.setdefault(value, []).append(candidate)
    duplicates: dict[str, str] = {}
    for group in by_value.values():
        if len(group) < 2:
            continue
        group.sort(key=lambda c: -((c["region"][2] - c["region"][0])
                                    * (c["region"][3] - c["region"][1])))
        kept = [group[0]]
        for other in group[1:]:
            other_source = str(sources.get(other["id"]) or other.get("text") or "")
            other_rect = list(other.get("source_region") or other.get("fit_region") or other["region"])
            reason = None
            for keeper in kept:
                if _independent_balloons(keeper.get("balloon_sources"), other.get("balloon_sources")):
                    continue
                keeper_source = str(sources.get(keeper["id"]) or keeper.get("text") or "")
                keeper_rect = list(keeper.get("source_region") or keeper.get("fit_region") or keeper["region"])
                reason = _duplicate_reason(
                    str(translations.get(other["id"]) or ""), other_source, other_rect,
                    str(translations.get(keeper["id"]) or ""), keeper_source, keeper_rect)
                if reason is None:
                    roles = getattr(translated, "roles", {}) or {}
                    other_role = str(roles.get(other["id"]) or "").strip().lower()
                    keeper_role = str(roles.get(keeper["id"]) or "").strip().lower()
                    if (
                        other_role in _SFX_LIKE_ROLES
                        and keeper_role in _SFX_LIKE_ROLES
                        and _norm_text(other_source)
                        and _norm_text(other_source) == _norm_text(keeper_source)
                    ):
                        reason = "source"
                if reason is not None:
                    break
            if reason is not None:
                duplicates[str(other["id"])] = reason
            else:
                kept.append(other)
    return duplicates


def _committed_duplicate(page: dict, candidate: dict, value: str, source: str) -> str | None:
    rect = list(candidate.get("source_region") or candidate.get("fit_region") or candidate["region"])
    for obj in page.get("text_objects") or []:
        if (not isinstance(obj, dict) or str(obj.get("id")) == str(candidate["id"])
                or obj.get("source_missing") or obj.get("joined_into") or obj.get("overlap_dropped")
                or text_object_in_preserve_region(page, obj)):
            continue
        if _independent_balloons(candidate.get("balloon_sources"), obj.get("source_boxes")):
            # Two balloons on disjoint source boxes are independent objects:
            # identical wording (repeated shouts) is not evidence that one of
            # them has no content, so both must survive the duplicate check.
            continue
        other_value = str(obj.get("translation") or "")
        if not other_value.strip():
            continue
        other_rect = obj.get("letter_bounds")
        if isinstance(other_rect, dict):
            try:
                other_rect = [int(other_rect[k]) for k in ("x1", "y1", "x2", "y2")]
            except (KeyError, TypeError, ValueError):
                other_rect = None
        if other_rect is None:
            region = obj.get("region")
            other_rect = ([int(region[k]) for k in ("x1", "y1", "x2", "y2")]
                          if isinstance(region, dict) else None)
        if other_rect is None:
            continue
        other_source = str(obj.get("source_read") or obj.get("ocr_text") or "")
        reason = _duplicate_reason(value, source, rect, other_value, other_source, other_rect)
        if (
            reason is None
            and not candidate.get("balloon_sources")
            and not obj.get("source_boxes")
            and _norm_text(value)
            and _norm_text(value) == _norm_text(other_value)
            and _norm_text(source)
            and _norm_text(source) == _norm_text(other_source)
        ):
            reason = "source"
        if reason is not None:
            return reason
    return None


def _add_fit_budgets(original_path, candidates: list[dict]) -> None:
    from app.render.font_catalog import resolve_font_id
    from app.render.font_guide import DEFAULT_LETTERING_FONT
    from app.ocr.visual_metadata import sample_source_text_color_profile
    from app.render.source_size import char_budget, source_cap_px

    from app.image_io import read_image

    raw = read_image(original_path)
    font_path = resolve_font_id(DEFAULT_LETTERING_FONT)
    for candidate in candidates:
        source_region = candidate.get("source_region") or candidate["region"]
        if not candidate.get("source_ink"):
            region = dict(zip(("x1", "y1", "x2", "y2"), source_region))
            profile = sample_source_text_color_profile(raw, region, None)
            if profile:
                candidate["source_ink"] = profile["fill"]
        short = len("".join(str(candidate.get("text") or "").split())) <= 2
        cap_bounds = source_region if candidate.get("balloon_mask") else candidate.get("fit_region")
        cap = candidate.get("source_cap_px") or source_cap_px(
            raw, candidate["region"], min_pieces=1 if short else 3, bounds=cap_bounds,
        ) or source_cap_px(
            raw, candidate["region"], min_pieces=1, bounds=cap_bounds,
        )
        if cap:
            candidate["source_cap_px"] = cap
        if cap or candidate.get("balloon_mask"):
            preferred = cap or round(34 * max(1, raw.shape[1] / 800) * .68)
            candidate["max_chars"] = char_budget(font_path, candidate.get("fit_region") or candidate["region"], preferred)


def _guard_and_evaluate_vision_candidate(
    chapter_id: str,
    page_index: int,
    page: dict,
    obj: dict,
    candidate: dict,
    translated,
    duplicate_ids: dict,
    raw_cache: dict[int, object],
) -> tuple[str, str | None, str, str | None, str | None]:
    """Evaluate hallucination/watermark, SFX-in-art, and duplicate guards for a committed vision candidate."""
    from app.ai_mode.chapter_flow import _hallucination_or_watermark_reason

    value = collapse_repeated_lines(translated.translations.get(candidate["id"], ""))
    if isinstance(value, str):
        value = value.strip()
    role = getattr(translated, "roles", {}).get(candidate["id"])
    source = getattr(translated, "sources", {}).get(candidate["id"]) or candidate["text"]
    hall_reason = _hallucination_or_watermark_reason(
        chapter_id, page_index, obj, page, source, value or "", raw_cache
    )
    if hall_reason:
        obj["hallucination_blocked"] = hall_reason
        value = ""
    elif role == "sfx" and not obj.get("verified_balloon") and drawn_in_art(source):
        value = ""
    duplicate_reason = duplicate_ids.get(candidate["id"])
    if duplicate_reason is not None:
        value = ""
    elif value:
        duplicate_reason = _committed_duplicate(page, candidate, value, source)
        if duplicate_reason is not None:
            value = ""
    return value, role, source, duplicate_reason, hall_reason


async def translate_page_in_context(
    req: TranslateVisionPageRequest, memory: ChapterMemory | None = None, slice_total: int | None = None,
    skip_seam_mirrors: bool = False,
    discover_empty: bool = False, render_after: bool = True,
) -> dict:
    validate_chapter_id(req.chapter_id)
    try:
        provider = _resolve_vision_provider(req.provider)
        model = validate_model_name(req.model, default=str(provider.default_qc_model or ""))
        api_key = get_provider_api_key(provider.id, provider_label=provider.label)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except SecretStoreUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    if not api_key:
        raise HTTPException(409, f"{provider.label} API key is not configured")

    translate_provider = translate_model = translate_api_key = None
    if req.translate_provider and req.translate_model:
        try:
            translate_provider = _resolve_text_provider(req.translate_provider)
            translate_model = validate_model_name(req.translate_model, default="")
            translate_api_key = get_provider_api_key(translate_provider.id, provider_label=translate_provider.label)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except SecretStoreUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        if not translate_api_key:
            raise HTTPException(409, f"{translate_provider.label} API key is not configured")

    await run_in_threadpool(prepare_page_balloons, req.chapter_id, req.page_index)

    def prepare_snapshot():
        with get_manifest_lock(req.chapter_id):
            manifest = load_manifest_raw(req.chapter_id)
            pages = manifest.get("pages", [])
            if req.page_index >= len(pages):
                raise HTTPException(404, "Page is not present in this chapter")
            page = pages[req.page_index]
            if page.get("skipped") or page.get("process_required") or not page.get("clean"):
                raise HTTPException(409, "Page must finish inpainting before vision translation")
            if not page.get("original"):
                raise HTTPException(409, "Original image is missing")
            if req.force and req.object_ids is None:
                _, ensured = ensure_page_text_objects(page, regroup_machine=True)
            else:
                _, ensured = ensure_page_text_objects(page)
            if ensured:
                invalidate_page_render(manifest, req.page_index)
                save_manifest_raw(req.chapter_id, manifest)
            try:
                candidates = _vision_candidates(
                    page,
                    force=req.force,
                    reading_order=resolve_pipeline_profile(manifest).reading_order,
                )
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
            elsewhere: list[list[int]] = []
            if skip_seam_mirrors:
                from app.ai_mode.seams import seam_mirror_ids

                mirrors = seam_mirror_ids(manifest, req.page_index)
                elsewhere = [candidate["region"] for candidate in candidates if candidate["id"] in mirrors]
                candidates = [candidate for candidate in candidates if candidate["id"] not in mirrors]
            if req.object_ids is not None:
                wanted = set(req.object_ids)
                candidates = [
                    candidate for candidate in candidates if candidate["id"] in wanted
                    or wanted.intersection(auto_object_id(box_id) for box_id in candidate.get("balloon_sources", ()))
                ]
            if len(candidates) > 100:
                raise HTTPException(400, "Too many text objects on one slice (maximum 100)")
            total_candidates = len(candidates)
            if req.max_objects is not None:
                candidates = candidates[:req.max_objects]
            original_path = validate_managed_path(page["original"], RAW_DIR / req.chapter_id)
            clean_path = validate_managed_path(page["clean"], PROCESSED_DIR / req.chapter_id)
            snapshot = {
                key: copy.deepcopy(page.get(key))
                for key in ("original", "clean", "source_revision", "clean_revision",
                            "skipped", "process_required")
            }
            page_number = req.page_index

        return (manifest, ensured, candidates, elsewhere, total_candidates, original_path,
                clean_path, snapshot, page_number)

    (manifest, ensured, candidates, elsewhere, total_candidates, original_path,
     clean_path, snapshot, page_number) = await run_in_threadpool(prepare_snapshot)

    if ensured:
        from app.dependencies import pipeline
        await run_in_threadpool(pipeline._sync_output_dir, req.chapter_id, manifest, [req.page_index])

    if not candidates and not discover_empty:
        result = urlify_manifest(manifest)
        result["translation_run"] = {
            "translated": 0, "unreadable": 0, "stale": 0, "model": model,
            "rendered_pages": [], "estimated_cost_usd": 0.0 if provider.tracks_cost else None,
        }
        return result
    if not original_path.is_file() or not clean_path.is_file():
        raise HTTPException(404, "Original or cleaned image is unavailable")

    if provider.tracks_cost and preflight_cost_usd(candidates) > req.budget_usd:
        raise HTTPException(409, "Text-only lower-bound estimate exceeds remaining budget")
    await run_in_threadpool(_add_fit_budgets, original_path, candidates)
    translator = VisionPageTranslator(
        provider, model, translate_provider=translate_provider,
        translate_model=translate_model, translate_api_key=translate_api_key,
    )
    # Buffer memory updates: they may only enter chapter memory after the
    # commit below accepted the translations they describe.
    deferred_memory = DeferredChapterMemory(memory, full_context=bool(req.object_ids or req.max_objects or req.force)) if memory is not None else None
    try:
        translated = await run_in_threadpool(
            translator.translate_page, original_path, clean_path, candidates,
            api_key=api_key, source_lang=req.source_lang, target_lang=req.target_lang,
            memory=deferred_memory, slice_number=req.page_index + 1, slice_total=slice_total, elsewhere=elsewhere,
            setting=manifest.get("setting"),
            **({"discover_empty": True} if discover_empty else {}),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        failure = HTTPException(502, str(exc))
        failure.cost = getattr(exc, "cost", None)
        failure.usage = getattr(exc, "usage", {})
        raise failure from exc

    committed = stale = unreadable = review = hallucinations_blocked = 0
    accepted_ids: set[str] = set()
    settled_blank_ids: set[str] = set()
    language_issue_ids: list[str] = []
    blank_ids: list[str] = []
    story_blank_ids: list[str] = []
    art_regions: list[dict] = []
    duplicate_ids = _duplicate_translation_ids(candidates, translated)
    raw_cache: dict[int, object] = {}
    def commit_snapshot():
        nonlocal committed, stale, unreadable, review, hallucinations_blocked
        with get_manifest_lock(req.chapter_id):
            latest = load_manifest_raw(req.chapter_id)
            pages = latest.get("pages", [])
            if page_number >= len(pages) or any(
                pages[page_number].get(key) != value for key, value in snapshot.items()
            ):
                raise HTTPException(409, "Slice changed while AI was translating; no text was overwritten")
            page = pages[page_number]
            changed = False
            for candidate in candidates:
                obj = _find_object(page, candidate["id"])
                if (
                    obj is None or obj.get("source_missing")
                    or text_object_in_preserve_region(page, obj)
                    or str(obj.get("ocr_text") or "").strip() != candidate["text"]
                    or str(obj.get("translation") or "") != candidate["initial_translation"]
                    or not isinstance(obj.get("region"), dict)
                    or [obj["region"].get(k) for k in ("x1", "y1", "x2", "y2")]
                       != candidate["region"]
                    or ("balloon_mask" in candidate and (
                        not obj.get("verified_balloon") or obj.get("bubble_mask") != candidate["balloon_mask"]
                        or obj.get("source_boxes") != candidate["balloon_sources"]))
                ):
                    stale += 1
                    continue
                value, role, source, duplicate_reason, hall_reason = _guard_and_evaluate_vision_candidate(
                    req.chapter_id, page_number, page, obj, candidate, translated, duplicate_ids, raw_cache
                )
                if not value:
                    unreadable += 1
                    if hall_reason:
                        hallucinations_blocked += 1
                    if candidate["id"] not in getattr(translated, "missing_ids", ()):
                        blank_ids.append(candidate["id"])
                        settled_blank_ids.add(str(candidate["id"]))
                        obj["translation_attempted"] = True
                        if role != "sfx" and duplicate_reason is None and not hall_reason:
                            story_blank_ids.append(candidate["id"])
                        manual = {str(box.get("id")) for box in page.get("boxes") or []
                                  if isinstance(box, dict) and box.get("manual")}
                        if ((duplicate_reason == "source" and str(role or "").strip().lower() in _SFX_LIKE_ROLES)
                                or (role == "sfx" and drawn_in_art(source)
                                    and not set(map(str, obj.get("source_boxes") or [])) & manual)
                                or (hall_reason and hall_reason != "watermark"
                                    and not set(map(str, obj.get("source_boxes") or [])) & manual
                                    and isinstance(obj.get("region"), dict))):
                            art_regions.append(dict(obj["region"]))
                    continue
                obj["translation"] = value
                clear_resolved_untranslated(obj)
                obj["translation_source"] = provider.id
                if candidate.get("source_cap_px"):
                    obj["source_cap_px"] = candidate["source_cap_px"]
                obj["translation_model"] = translated.model
                obj["translation_input_text"] = candidate["text"]
                obj.pop("source_read_conflict", None)
                source_read = getattr(translated, "sources", {}).get(candidate["id"])
                if source_read:
                    obj["source_read"] = source_read
                speaker = getattr(translated, "speakers", {}).get(candidate["id"])
                if speaker:
                    obj["speaker"] = speaker
                obj["auto_translation"] = value
                if _record_language_validation(obj, value, source, req.target_lang):
                    language_issue_ids.append(candidate["id"])
                if role:
                    obj["typography_role"] = role
                container = getattr(translated, "containers", {}).get(candidate["id"])
                rejected_container = bool(
                    container and obj.get("verified_balloon")
                    and container not in ("bubble", "spiky", "box", "screen")
                )
                if container and not rejected_container:
                    obj["container"] = container
                font_choice = getattr(translated, "font_choices", {}).get(candidate["id"])
                if rejected_container and isinstance(font_choice, dict):
                    from app.render.font_guide import font_for
                    font_choice = {
                        **font_choice,
                        "font_id": font_for(obj.get("typography_role"), obj.get("container")),
                    }
                _apply_ai_font_choice(obj, font_choice)
                if candidate["id"] in getattr(translated, "review_ids", ()):
                    obj["needs_review"] = True
                    review += 1
                color = candidate.get("source_ink") or getattr(translated, "colors", {}).get(candidate["id"])
                if color:
                    obj["lettering_color"] = color
                if candidate["id"] in getattr(translated, "enlarge_ids", ()):
                    obj["enlarge"] = True
                else:
                    obj.pop("enlarge", None)
                committed += 1
                accepted_ids.add(str(candidate["id"]))
                changed = True
            if changed:
                invalidate_page_render(latest, page_number)
                save_manifest_raw(req.chapter_id, latest)
            elif blank_ids:
                save_manifest_raw(req.chapter_id, latest)

        return changed, latest

    changed, latest = await run_in_threadpool(commit_snapshot)

    if deferred_memory is not None:
        # Rejected or fully stale answers must not colour the context of the
        # next request: only committed translations enter chapter memory.
        if committed:
            deferred_memory.commit(
                {page_number + 1: accepted_ids},
                settled_blank={page_number + 1: settled_blank_ids},
            )
        else:
            deferred_memory.rollback()

    if changed:
        from app.dependencies import pipeline
        await run_in_threadpool(pipeline._sync_output_dir, req.chapter_id, latest, [page_number])

    rendered_pages: list[int] = []
    render_skipped: list[str] = []
    render_error = None
    if committed and render_after:
        try:
            render_res = await run_in_threadpool(
                render_page, RenderRequest(
                    chapter_id=req.chapter_id, page_index=page_number, translations={},
                )
            )
            rendered_pages.append(page_number)
            if isinstance(render_res, dict) and render_res.get("skipped_objects"):
                render_skipped = [str(oid) for oid in render_res["skipped_objects"]]
        except HTTPException as exc:
            render_error = str(exc.detail)
        except Exception:
            render_error = "Automatic rendering failed; translations were saved"

    def load_current():
        with get_manifest_lock(req.chapter_id):
            return load_manifest_raw(req.chapter_id)

    current = await run_in_threadpool(load_current)
    result = urlify_manifest(current)
    result["translation_run"] = {
        "translated": committed, "unreadable": unreadable, "stale": stale, "review": review,
        "model": translated.model, "usage": translated.usage,
        "usage_by_stage": getattr(translated, "usage_by_stage", {}), "cost_by_stage": getattr(translated, "cost_by_stage", {}),
        "estimated_cost_usd": (
            round(translated.estimated_cost_usd, 6)
            if translated.estimated_cost_usd is not None else None
        ),
        "budget_exceeded": (
            translated.estimated_cost_usd is not None
            and translated.estimated_cost_usd >= req.budget_usd
        ),
        "rendered_pages": rendered_pages, "render_error": render_error,
        "skipped_objects": render_skipped,
        "hallucinations_blocked": hallucinations_blocked,
        "coverage_complete": getattr(translated, "coverage_complete", False),
        "missing_ids": sorted(getattr(translated, "missing_ids", ())),
        "blank_ids": blank_ids,
        "story_blank_ids": story_blank_ids,
        "language_issue_ids": language_issue_ids,
        "art_regions": art_regions,
        "unboxed": [list(box) for box in getattr(translated, "unboxed", ())],
        "remaining": max(0, total_candidates - len(candidates)),
    }
    return result


async def translate_pages_batch_in_context(
    reqs: list[TranslateVisionPageRequest],
    *,
    memory: ChapterMemory | None = None,
    slice_total: int | None = None,
    skip_seam_mirrors: bool = False,
    discover_empty: bool = False, render_after: bool = True,
) -> dict[int, dict]:
    """Translate 2..3 consecutive light slices in ONE multi-image Vision LLM call, then commit & render each."""
    if not reqs:
        return {}
    if len(reqs) == 1:
        r = reqs[0]
        return {
            r.page_index: await translate_page_in_context(
                r, memory=memory, slice_total=slice_total, skip_seam_mirrors=skip_seam_mirrors,
                discover_empty=discover_empty, render_after=render_after,
            )
        }

    first = reqs[0]
    if any((r.chapter_id, r.provider, r.model, r.source_lang, r.target_lang) !=
           (first.chapter_id, first.provider, first.model, first.source_lang, first.target_lang) for r in reqs):
        raise HTTPException(400, "Batch requests must use the same chapter, provider, model and languages")
    if any(r.translate_provider and r.translate_model for r in reqs):
        provider = _resolve_vision_provider(first.provider)
        remaining = min(r.budget_usd for r in reqs)
        results = {}
        for r in reqs:
            if provider.tracks_cost and remaining < 0.001:
                break
            request = r.model_copy(update={"budget_usd": max(0.001, min(r.budget_usd, remaining))})
            result = await translate_page_in_context(
                request, memory=memory, slice_total=slice_total, skip_seam_mirrors=skip_seam_mirrors,
            )
            results[r.page_index] = result
            if provider.tracks_cost:
                cost = result.get("translation_run", {}).get("estimated_cost_usd")
                remaining = max(0.0, remaining - cost) if cost is not None else 0.0
        return results
    validate_chapter_id(first.chapter_id)
    try:
        provider = _resolve_vision_provider(first.provider)
        model = validate_model_name(first.model, default=str(provider.default_qc_model or ""))
        api_key = get_provider_api_key(provider.id, provider_label=provider.label)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except SecretStoreUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    if not api_key:
        raise HTTPException(409, f"{provider.label} API key is not configured")

    for r in reqs:
        await run_in_threadpool(prepare_page_balloons, r.chapter_id, r.page_index)

    prepared: list[dict] = []
    empty_results: dict[int, dict] = {}
    setting = None
    def prepare_snapshots():
        with get_manifest_lock(first.chapter_id):
            manifest = load_manifest_raw(first.chapter_id)
            setting = manifest.get("setting")
            pages = manifest.get("pages", [])
            changed_any: list[int] = []
            for r in reqs:
                if r.page_index >= len(pages):
                    continue
                page = pages[r.page_index]
                if page.get("skipped") or page.get("process_required") or not page.get("clean") or not page.get("original"):
                    continue
                _, ensured = ensure_page_text_objects(page)
                if ensured:
                    invalidate_page_render(manifest, r.page_index)
                    changed_any.append(r.page_index)
                candidates = _vision_candidates(
                    page,
                    force=r.force,
                    reading_order=resolve_pipeline_profile(manifest).reading_order,
                )
                if r.object_ids is not None:
                    wanted = set(r.object_ids)
                    candidates = [candidate for candidate in candidates
                                  if candidate["id"] in wanted or wanted.intersection(
                                      auto_object_id(box_id) for box_id in candidate.get("balloon_sources", ()))]
                if len(candidates) > 100:
                    raise HTTPException(400, "Too many text objects on one slice (maximum 100)")
                if r.max_objects is not None:
                    candidates = candidates[:r.max_objects]
                elsewhere: list[list[int]] = []
                if skip_seam_mirrors:
                    from app.ai_mode.seams import seam_mirror_ids

                    mirrors = seam_mirror_ids(manifest, r.page_index)
                    elsewhere = [c["region"] for c in candidates if c["id"] in mirrors]
                    candidates = [c for c in candidates if c["id"] not in mirrors]
                if not candidates and not discover_empty:
                    empty_results[r.page_index] = {
                        "translation_run": {
                            "translated": 0, "unreadable": 0, "stale": 0, "model": model,
                            "rendered_pages": [], "estimated_cost_usd": 0.0 if provider.tracks_cost else None,
                        }
                    }
                    continue
                orig_path = validate_managed_path(page["original"], RAW_DIR / r.chapter_id)
                clean_path = validate_managed_path(page["clean"], PROCESSED_DIR / r.chapter_id)
                if not orig_path.is_file() or not clean_path.is_file():
                    continue
                snapshot = {
                    key: copy.deepcopy(page.get(key))
                    for key in ("original", "clean", "source_revision", "clean_revision",
                                "skipped", "process_required")
                }
                prepared.append({
                    "req": r,
                    "page_index": r.page_index,
                    "candidates": candidates,
                    "elsewhere": elsewhere,
                    "original_path": orig_path,
                    "cleaned_path": clean_path,
                    "snapshot": snapshot,
                })
            if changed_any:
                save_manifest_raw(first.chapter_id, manifest)
        return manifest, setting, changed_any

    manifest, setting, changed_any = await run_in_threadpool(prepare_snapshots)

    if changed_any:
        from app.dependencies import pipeline
        await run_in_threadpool(pipeline._sync_output_dir, first.chapter_id, manifest, changed_any)

    if len(prepared) <= 1:
        out = dict(empty_results)
        for item in prepared:
            r = item["req"]
            out[r.page_index] = await translate_page_in_context(
                r, memory=memory, slice_total=slice_total, skip_seam_mirrors=skip_seam_mirrors,
                discover_empty=discover_empty, render_after=render_after,
            )
        return out

    if provider.tracks_cost and sum(preflight_cost_usd(item["candidates"]) for item in prepared) > min(
            item["req"].budget_usd for item in prepared):
        raise HTTPException(409, "Batch lower-bound estimate exceeds remaining budget")

    for item in prepared:
        await run_in_threadpool(_add_fit_budgets, item["original_path"], item["candidates"])

    translator = VisionPageTranslator(provider, model)
    # Batch memory updates are buffered too: they only enter chapter memory
    # after at least one page of the batch survived its commit.
    deferred_memory = DeferredChapterMemory(memory, full_context=any(r.object_ids or r.max_objects or r.force for r in reqs)) if memory is not None else None
    pages_spec = [
        {
            "page_index": item["page_index"],
            "original_path": item["original_path"],
            "cleaned_path": item["cleaned_path"],
            "items": item["candidates"],
            "elsewhere": item["elsewhere"],
        }
        for item in prepared
    ]
    try:
        batch_results = await run_in_threadpool(
            translator.translate_pages_batch,
            pages_spec,
            api_key=api_key,
            source_lang=first.source_lang,
            target_lang=first.target_lang,
            memory=deferred_memory,
            slice_total=slice_total,
            setting=setting,
        )
    except (ValueError, RuntimeError) as exc:
        failure = HTTPException(502, str(exc))
        failure.cost = getattr(exc, "cost", None)
        failure.usage = getattr(exc, "usage", {})
        raise failure from exc

    out = dict(empty_results)
    accepted_by_slice: dict[int, set[str]] = {}
    settled_blank_by_slice: dict[int, set[str]] = {}
    for item in prepared:
        r = item["req"]
        pidx = item["page_index"]
        candidates = item["candidates"]
        translated = batch_results.get(pidx)
        if translated is None:
            out[pidx] = await translate_page_in_context(
                r, memory=memory, slice_total=slice_total, skip_seam_mirrors=skip_seam_mirrors,
                discover_empty=discover_empty, render_after=render_after,
            )
            continue

        committed = stale = unreadable = review = hallucinations_blocked = 0
        accepted_ids = accepted_by_slice.setdefault(pidx + 1, set())
        settled_blank_ids = settled_blank_by_slice.setdefault(pidx + 1, set())
        language_issue_ids: list[str] = []
        blank_ids: list[str] = []
        story_blank_ids: list[str] = []
        art_regions: list[dict] = []
        duplicate_ids = _duplicate_translation_ids(candidates, translated)
        raw_cache: dict[int, object] = {}
        def commit_snapshot():
            nonlocal committed, stale, unreadable, review, hallucinations_blocked
            with get_manifest_lock(r.chapter_id):
                latest = load_manifest_raw(r.chapter_id)
                pages = latest.get("pages", [])
                if pidx >= len(pages) or any(
                    pages[pidx].get(key) != value for key, value in item["snapshot"].items()
                ):
                    stale = len(candidates)
                    changed = False
                else:
                    page = pages[pidx]
                    changed = False
                    for candidate in candidates:
                        obj = _find_object(page, candidate["id"])
                        if (
                            obj is None or obj.get("source_missing")
                            or text_object_in_preserve_region(page, obj)
                            or str(obj.get("ocr_text") or "").strip() != candidate["text"]
                            or str(obj.get("translation") or "") != candidate["initial_translation"]
                            or not isinstance(obj.get("region"), dict)
                            or [obj["region"].get(k) for k in ("x1", "y1", "x2", "y2")] != candidate["region"]
                            or ("balloon_mask" in candidate and (
                                not obj.get("verified_balloon") or obj.get("bubble_mask") != candidate["balloon_mask"]
                                or obj.get("source_boxes") != candidate["balloon_sources"]))
                        ):
                            stale += 1
                            continue
                        value, role, source, duplicate_reason, hall_reason = _guard_and_evaluate_vision_candidate(
                            r.chapter_id, pidx, page, obj, candidate, translated, duplicate_ids, raw_cache
                        )
                        if not value:
                            unreadable += 1
                            if hall_reason:
                                hallucinations_blocked += 1
                            if candidate["id"] not in getattr(translated, "missing_ids", ()):
                                blank_ids.append(candidate["id"])
                                settled_blank_ids.add(str(candidate["id"]))
                                obj["translation_attempted"] = True
                                if role != "sfx" and duplicate_reason is None and not hall_reason:
                                    story_blank_ids.append(candidate["id"])
                                manual = {str(box.get("id")) for box in page.get("boxes") or []
                                          if isinstance(box, dict) and box.get("manual")}
                                if ((duplicate_reason == "source" and str(role or "").strip().lower() in _SFX_LIKE_ROLES)
                                        or (role == "sfx" and drawn_in_art(source)
                                            and not set(map(str, obj.get("source_boxes") or [])) & manual)
                                        or (hall_reason and hall_reason != "watermark"
                                            and not set(map(str, obj.get("source_boxes") or [])) & manual
                                            and isinstance(obj.get("region"), dict))):
                                    art_regions.append(dict(obj["region"]))
                            continue
                        obj["translation"] = value
                        clear_resolved_untranslated(obj)
                        obj["translation_source"] = provider.id
                        if candidate.get("source_cap_px"):
                            obj["source_cap_px"] = candidate["source_cap_px"]
                        obj["translation_model"] = translated.model
                        obj["translation_input_text"] = candidate["text"]
                        obj.pop("source_read_conflict", None)
                        source_read = getattr(translated, "sources", {}).get(candidate["id"])
                        if source_read:
                            obj["source_read"] = source_read
                        speaker = getattr(translated, "speakers", {}).get(candidate["id"])
                        if speaker:
                            obj["speaker"] = speaker
                        obj["auto_translation"] = value
                        if _record_language_validation(obj, value, source, r.target_lang):
                            language_issue_ids.append(candidate["id"])
                        if role:
                            obj["typography_role"] = role
                        container = getattr(translated, "containers", {}).get(candidate["id"])
                        if container and (not obj.get("verified_balloon") or container in ("bubble", "spiky", "box", "screen")):
                            obj["container"] = container
                        _apply_ai_font_choice(obj, getattr(translated, "font_choices", {}).get(candidate["id"]))
                        if candidate["id"] in getattr(translated, "review_ids", ()):
                            obj["needs_review"] = True
                            review += 1
                        color = candidate.get("source_ink") or getattr(translated, "colors", {}).get(candidate["id"])
                        if color:
                            obj["lettering_color"] = color
                        if candidate["id"] in getattr(translated, "enlarge_ids", ()):
                            obj["enlarge"] = True
                        else:
                            obj.pop("enlarge", None)
                        committed += 1
                        accepted_ids.add(str(candidate["id"]))
                        changed = True
                    if changed:
                        invalidate_page_render(latest, pidx)
                        save_manifest_raw(r.chapter_id, latest)
                    elif blank_ids:
                        save_manifest_raw(r.chapter_id, latest)

            return changed, latest

        changed, latest = await run_in_threadpool(commit_snapshot)

        if changed:
            from app.dependencies import pipeline
            await run_in_threadpool(pipeline._sync_output_dir, r.chapter_id, latest, [pidx])

        rendered_pages: list[int] = []
        render_error = None
        if committed and render_after:
            try:
                await run_in_threadpool(
                    render_page, RenderRequest(chapter_id=r.chapter_id, page_index=pidx, translations={})
                )
                rendered_pages.append(pidx)
            except HTTPException as exc:
                render_error = str(exc.detail)
            except Exception:
                render_error = "Automatic rendering failed; translations were saved"

        out[pidx] = {
            "translation_run": {
                "translated": committed, "unreadable": unreadable, "stale": stale, "review": review,
                "model": translated.model, "usage": translated.usage,
                "usage_by_stage": getattr(translated, "usage_by_stage", {}), "cost_by_stage": getattr(translated, "cost_by_stage", {}),
                "estimated_cost_usd": translated.estimated_cost_usd,
                "rendered_pages": rendered_pages, "render_error": render_error,
                "hallucinations_blocked": hallucinations_blocked,
                "coverage_complete": getattr(translated, "coverage_complete", False),
                "missing_ids": sorted(getattr(translated, "missing_ids", ())),
                "blank_ids": blank_ids,
                "story_blank_ids": story_blank_ids,
                "language_issue_ids": language_issue_ids,
                "art_regions": art_regions,
                "unboxed": [list(box) for box in getattr(translated, "unboxed", ())],
                "remaining": 0,
            }
        }
    if deferred_memory is not None:
        deferred_memory.commit(accepted_by_slice, settled_blank=settled_blank_by_slice)
    return out
