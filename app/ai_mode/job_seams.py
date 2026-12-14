from __future__ import annotations

import asyncio

import requests
from fastapi import HTTPException

from app.ai_mode.job_compat import _j
from app.text_objects import clear_resolved_untranslated, language_retry_required
from app.manifest_utils import (
    get_manifest_lock,
    invalidate_page_render,
    load_manifest_raw,
    save_manifest_raw,
)


class AIModeSeamsMixin:
    """Polish, seam synchronization, unboxed recovery, and retry helpers for AIModeRunner."""

    async def polish(self) -> None:
        if self.chapter_first:
            self._progress(0, 0, "Chỉ sửa lỗi xác định trong lượt phục hồi")
            return
        from app.ai_mode import polish

        stats = self.report["polish"]
        if not self.settings.polish:
            self._progress(0, 0, "Tắt")
            return
        from app.ai_mode.seams import seam_mirror_ids
        from app.pipelines import resolve_pipeline_profile

        manifest = self._manifest()
        indices = self._active_pages()
        mirrors = {(index, str(obj_id)) for index in indices for obj_id in seam_mirror_ids(manifest, index)}
        reading_order = resolve_pipeline_profile(manifest).reading_order
        lines = [
            line for line in polish.collect_lines(
                manifest.get("pages", []), indices, reading_order=reading_order
            )
            if (line.page_index, line.id) not in mirrors
        ]
        memory = self._memory.snapshot() if self._memory is not None else {}
        scene_memory = {}
        if self._memory is not None and hasattr(self._memory, "snapshot_for"):
            for page_index in {line.page_index for line in lines}:
                settled, recent = self._memory.snapshot_for(page_index + 1, [], full=True)
                scene_memory[page_index] = {**(settled or {}), **(recent or {})}

        def context_for(line):
            return scene_memory.get(line.page_index, memory)

        from app.translation.cost import language_name

        language = language_name(self.settings.target_lang)
        gate = asyncio.Semaphore(_j("POLISH_CONCURRENCY", 8))
        unavailable = False
        ai_call = _j("_ai_call")
        append_fn = _j("_append")
        detail_fn = _j("_detail")

        async def grade_batch(candidates):
            nonlocal unavailable
            async with gate:
                remaining = self._remaining_budget()
                if unavailable or self.job.cancel_requested or (remaining is not None and remaining < 0.001):
                    return [None] * len(candidates)
                try:
                    return await ai_call(
                        polish.judge_batch, self.provider, self.api_key,
                        [(polish.line_state(line, text, context_for(line), language), polish.questions(line, context_for(line), language))
                         for line, text in candidates], self.settings.model, self._add_cost,
                    )
                except (RuntimeError, ValueError, OSError, requests.RequestException) as exc:
                    if self.provider.tracks_cost and hasattr(exc, "cost"):
                        self._add_cost(exc.cost)
                    append_fn(stats["errors"], detail_fn(exc)[:200])
                    unavailable = unavailable or " 404" in detail_fn(exc)
                    return [None] * len(candidates)

        async def grades(candidates):
            from app.ai_providers import CLOUD_PROVIDER_ID

            size = 1 if self.provider.id == CLOUD_PROVIDER_ID else polish.REWRITE_BATCH
            result = []
            for i in range(0, len(candidates), size):
                result.extend(await grade_batch(candidates[i:i + size]))
            return result

        self._progress(0, len(lines))
        pending = lines
        max_kept = _j("MAX_GRADED_KEPT", 400)
        for _round in range(_j("POLISH_ROUNDS", 2)):
            if not pending or self.job.cancel_requested:
                break
            scores = await grades([(line, None) for line in pending])
            judged = [(line, found) for line, found in zip(pending, scores) if found]
            for line, found in judged:
                line.scores = found
            if _round == 0:
                stats["scores"] = [
                    {"page": line.page_index + 1, "text": line.text, "scores": found}
                    for line, found in judged[:max_kept]
                ]
                stats["judged"] = len(judged)
                stats["flagged"] = sum(bool(polish.problems(line.scores)) for line, _ in judged)
            flagged = [line for line, _ in judged if polish.problems(line.scores)]
            if not flagged or self.job.cancel_requested:
                break
            # Keep rewrite context tied to one scene rather than leaking a later address state.
            by_page = {}
            for line in flagged:
                by_page.setdefault(line.page_index, []).append(line)
            batches = [page_lines[i:i + polish.REWRITE_BATCH]
                       for page_lines in by_page.values()
                       for i in range(0, len(page_lines), polish.REWRITE_BATCH)]
            kept, approved = [], []
            for batch in batches:
                remaining = self._remaining_budget()
                if remaining is not None and remaining < 0.001:
                    break
                try:
                    texts, cost = await ai_call(
                        polish.rewrite, self.provider, self.settings.model, self.api_key,
                        batch, context_for(batch[0]), language,
                    )
                except (RuntimeError, ValueError, OSError) as exc:
                    if self.provider.tracks_cost and hasattr(exc, "cost"):
                        self._add_cost(exc.cost)
                    append_fn(stats["errors"], detail_fn(exc)[:200])
                    continue
                self._add_cost(cost if self.provider.tracks_cost else None)
                candidates = [(line, texts[line.id]) for line in batch if texts.get(line.id, line.text) != line.text]
                regraded = await grades(candidates)
                for (line, text), found in zip(candidates, regraded):
                    if found and polish.better(found, line.scores):
                        approved.append((line, text, line.text, line.scores, found))
                        line.text, line.scores = text, found
                        kept.append(line)
            saved = await asyncio.to_thread(self._save_polished, kept)
            if isinstance(saved, tuple):
                committed_ids = saved[0]
                stats["rewritten"] += len(committed_ids)
            else:
                committed_ids = {line.id for line in kept}
                stats["rewritten"] += len(kept)
            for line, text, before, scores_before, found in approved:
                if line.id in committed_ids:
                    append_fn(
                        stats["samples"],
                        {
                            "page": line.page_index + 1, "source": line.source,
                            "before": before, "after": text,
                            "scores_before": scores_before, "scores_after": found,
                        },
                    )
            pending = [line for line in flagged if polish.problems(line.scores)]
            self._progress(len(lines), len(lines))
        stats["still_flagged"] = sum(bool(polish.problems(line.scores)) for line in lines if line.scores)
        if stats["rewritten"]:
            await self._sync_seams()
        self._progress(len(lines), len(lines), f"Rà soát {stats['judged']} câu, biên tập {stats['rewritten']} câu")

    def _save_polished(self, lines) -> tuple[set[str], int]:
        from app.dependencies import pipeline
        from app.translation.vision import VisionTranslationResult, _drop_foreign_script, collapse_repeated_lines

        if not lines:
            return (set(), 0)
        stats = self.report.get("polish") or {}
        committed: set[str] = set()
        dropped = 0
        touched: set[int] = set()
        append_fn = _j("_append")
        with _j("get_manifest_lock", get_manifest_lock)(self.job.chapter_id):
            manifest = _j("load_manifest_raw", load_manifest_raw)(self.job.chapter_id)
            for line in lines:
                page = manifest["pages"][line.page_index]
                obj = next(
                    (o for o in page.get("text_objects") or []
                     if isinstance(o, dict) and str(o.get("id")) == line.id),
                    None,
                )
                if obj is None:
                    continue
                current = str(obj.get("translation") or "").strip()
                machine = obj.get("auto_translation")
                if ((line.original_text is not None and current != line.original_text)
                        or (machine is not None and current != str(machine).strip())
                        or obj.get("origin") == "manual"):
                    line.text = current
                    continue
                text = collapse_repeated_lines(line.text).strip()
                probe = VisionTranslationResult(
                    translations={line.id: text}, model="",
                    usage={}, estimated_cost_usd=None,
                )
                probe, _ = _drop_foreign_script(
                    probe, {"translations": [{"id": line.id, "source": line.source}]}
                )
                filtered = (probe.translations.get(line.id) or "").strip()
                if not filtered:
                    line.text = str(obj.get("translation") or "")
                    dropped += 1
                    stats["gate_dropped"] = stats.get("gate_dropped", 0) + 1
                    append_fn(
                        stats.setdefault("gate_dropped_samples", []),
                        {
                            "page": line.page_index + 1, "id": line.id,
                            "before": obj.get("translation"), "dropped": text,
                        },
                    )
                    continue
                line.text = filtered
                line.original_text = filtered
                obj.setdefault("polished_from", obj.get("translation"))
                obj["translation"] = obj["auto_translation"] = filtered
                clear_resolved_untranslated(obj)
                invalidate_page_render(manifest, line.page_index)
                touched.add(line.page_index)
                committed.add(line.id)
            _j("save_manifest_raw", save_manifest_raw)(self.job.chapter_id, manifest)
            if touched:
                pipeline._sync_output_dir(self.job.chapter_id, manifest, sorted(touched))
        return (committed, dropped)

    async def _add_unboxed(self, page_index: int, boxes: list, source_lang: str, *, retry: bool = True) -> None:
        from app.ai_mode.clean_review import MARGIN_PX, MAX_AREA_RATIO, MIN_SIDE_PX
        from app.dependencies import pipeline

        page = self._manifest()["pages"][page_index]
        width, height = int(page.get("width") or 0), int(page.get("height") or 0)
        # Ignore deferred/unreadable proposals when looking for already handled regions.
        existing = [(int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"]))
                    for b in page.get("boxes") or [] if not b.get("removed")
                    and not b.get("deferred_reason") and b.get("ocr_eligible") is not False]
        def covered(rect, others):
            x1,y1,x2,y2 = rect
            return any(max(0,min(x2,c)-max(x1,a))*max(0,min(y2,d)-max(y1,b))
                       >= .8*max(1,(x2-x1)*(y2-y1)) for a,b,c,d in others)
        fresh = []
        for x1, y1, x2, y2 in self._in_core(page_index, [tuple(map(int, box)) for box in boxes]):
            if (x2 - x1 < MIN_SIDE_PX or y2 - y1 < MIN_SIDE_PX
                    or (width and height and (x2 - x1) * (y2 - y1) > MAX_AREA_RATIO * width * height)):
                continue
            bx2 = min(width, x2 + MARGIN_PX) if width > 0 else x2 + MARGIN_PX
            by2 = min(height, y2 + MARGIN_PX) if height > 0 else y2 + MARGIN_PX
            box = (max(0, x1 - MARGIN_PX), max(0, y1 - MARGIN_PX), bx2, by2)
            if not covered(box, existing + fresh):
                fresh.append(box)
        if not fresh:
            return
        import inspect

        before = {str(obj.get("id")) for obj in page.get("text_objects") or [] if isinstance(obj, dict)}
        fix_kwargs: dict = {"boxes": fresh, "skip_covered": True}
        try:
            if "ai_recovery" in inspect.signature(pipeline.apply_review_fixes).parameters:
                fix_kwargs["ai_recovery"] = True
        except (TypeError, ValueError):
            pass
        try:
            await asyncio.to_thread(
                pipeline.apply_review_fixes, self.job.chapter_id, page_index,
                **fix_kwargs,
            )
        except (HTTPException, RuntimeError, ValueError, OSError) as exc:
            _j("_append")(
                self.report["translate_errors"],
                f"Lát {page_index + 1}: thêm chữ sót thất bại: {_j('_detail')(exc)[:150]}",
            )
            return
        await asyncio.to_thread(self._ensure_objects, page_index)
        now = {
            str(obj.get("id")) for obj in self._manifest()["pages"][page_index].get("text_objects") or []
            if isinstance(obj, dict)
        }
        added_ids = now - before
        if added_ids:
            self.report["missed_added"] += len(added_ids)
            _j("_append")(self.report["unboxed_pages"], page_index + 1)
        # Existing deferred IDs may have been promoted without creating a new ID.
        if now and retry:
            await self._retry_untranslated(page_index, source_lang, added_ids or None)

    async def _create_seam_mirrors(self) -> list[tuple[int, str]]:
        from app.ai_mode.seams import create_seam_mirrors

        def create() -> tuple[list[tuple[int, str]], dict[int, list[tuple[int, int, int, int]]]]:
            with _j("get_manifest_lock", get_manifest_lock)(self.job.chapter_id):
                manifest = _j("load_manifest_raw", load_manifest_raw)(self.job.chapter_id)
                created = create_seam_mirrors(manifest)
                rects: dict[int, list[tuple[int, int, int, int]]] = {}
                for page_index, obj_id in created:
                    obj = next(
                        (o for o in manifest["pages"][page_index].get("text_objects") or []
                         if isinstance(o, dict) and str(o.get("id")) == obj_id),
                        None,
                    )
                    if obj is None or not isinstance(obj.get("region"), dict):
                        continue
                    region = obj["region"]
                    rects.setdefault(page_index, []).append(
                        (int(region["x1"]), int(region["y1"]), int(region["x2"]), int(region["y2"]))
                    )
                if created:
                    _j("save_manifest_raw", save_manifest_raw)(self.job.chapter_id, manifest)
                return created, rects

        created, rects = await asyncio.to_thread(create)
        for page_index, page_rects in sorted(rects.items()):
            try:
                await asyncio.to_thread(_j("pipeline_fix"), self.job.chapter_id, page_index, page_rects)
            except (HTTPException, RuntimeError, ValueError, OSError) as exc:
                _j("_append")(
                    self.report["translate_errors"],
                    f"Lát {page_index + 1}: xóa chữ chờ ghép thất bại: {_j('_detail')(exc)[:150]}",
                )
        if created:
            self.report["seam_mirrors_created"] = self.report.get("seam_mirrors_created", 0) + len(created)
        return created

    async def _sync_seams(self) -> list[int]:
        from app.ai_mode.seams import drop_duplicated_leading_text, drop_overlapping_letters, sync_seam_mirrors

        def sync() -> list[int]:
            with _j("get_manifest_lock", get_manifest_lock)(self.job.chapter_id):
                manifest = _j("load_manifest_raw", load_manifest_raw)(self.job.chapter_id)
                dropped = drop_overlapping_letters(manifest)
                self.report["overlaps_dropped"] = self.report.get("overlaps_dropped", 0) + len(dropped)
                changed = sorted(set(sync_seam_mirrors(manifest)) | {page_index for page_index, _ in dropped})
                trimmed = drop_duplicated_leading_text(manifest)
                if trimmed:
                    self.report["duplicated_leading_trimmed"] = self.report.get(
                        "duplicated_leading_trimmed", 0
                    ) + len(trimmed)
                changed = sorted(set(changed) | set(trimmed))
                for page_index in changed:
                    invalidate_page_render(manifest, page_index)
                if changed:
                    _j("save_manifest_raw", save_manifest_raw)(self.job.chapter_id, manifest)
                    from app.dependencies import pipeline
                    pipeline._sync_output_dir(self.job.chapter_id, manifest, changed)
                return changed

        changed = await asyncio.to_thread(sync)
        self.report["seam_copies"] = self.report.get("seam_copies", 0) + len(changed)
        return changed

    async def _translate_retry(self, page_index: int, source_lang: str, object_ids: list[str] | None) -> dict:
        from app.routers.translation import TranslateVisionPageRequest, translate_page_in_context

        if self.chapter_first:
            ledger = self.job.request_ledger
            if not ledger.can_send("recovery"):
                raise HTTPException(409, "Chapter recovery limit reached")
            remaining = self.settings.budget_usd - ledger.known_cost() if self.provider.tracks_cost else self.settings.budget_usd
            data = await translate_page_in_context(
                TranslateVisionPageRequest(
                    chapter_id=self.job.chapter_id, page_index=page_index,
                    source_lang=source_lang, target_lang=self.settings.target_lang,
                    budget_usd=max(.001, min(.25, remaining)),
                    provider=self.provider.id, model=self.settings.model,
                    max_objects=_j("RETRY_BATCH", 4), object_ids=object_ids,
                ),
                memory=self._memory, slice_total=self._slice_total,
                skip_seam_mirrors=True, render_after=False,
            )
            run = data.get("translation_run") or {}
            self._record_translation_stages(run)
            self.report["translated"] += int(run.get("translated") or 0)
            await self._keep_art(page_index, run)
            return run
        reservation = await self._wait_for_budget(0.25)
        if reservation is None:
            raise HTTPException(409, "Translation budget exhausted")
        run = None
        failed_cost = None
        try:
            data = await translate_page_in_context(
                TranslateVisionPageRequest(
                chapter_id=self.job.chapter_id, page_index=page_index,
                source_lang=source_lang, target_lang=self.settings.target_lang,
                budget_usd=max(0.001, reservation),
                provider=self.provider.id, model=self.settings.model,
                translate_provider=self.settings.translate_provider,
                translate_model=self.settings.translate_model,
                max_objects=_j("RETRY_BATCH", 4), object_ids=object_ids,
            ),
            memory=self._memory, slice_total=self._slice_total, skip_seam_mirrors=True,
        )
            run = data.get("translation_run") or {}
        except HTTPException as exc:
            failed_cost = getattr(exc, "cost", None)
            raise
        finally:
            self._settle_paid_request(reservation, [run.get("estimated_cost_usd")] if run is not None else [failed_cost])
        self._record_translation_stages(run)
        self.report["translated"] += int(run.get("translated") or 0)
        await self._keep_art(page_index, run)
        return run

    async def _keep_art(self, page_index: int, run: dict) -> None:
        from app.dependencies import pipeline
        from app.region_policy import text_object_in_preserve_region
        from app.translation.vision import drawn_in_art

        def corroborated(obj: dict) -> bool:
            source = str(obj.get("source_read") or obj.get("ocr_text") or "")
            return bool(drawn_in_art(source))

        art_regions = list(run.get("art_regions") or [])
        regions = list(art_regions)
        story_blanks = set(run.get("story_blank_ids") or [])
        blank_ids = run.get("blank_ids") or []
        restored: list[dict] = []
        reclassified: list[str] = []

        def region_key(region):
            return tuple(sorted((str(k), v) for k, v in region.items())) if isinstance(region, dict) else None

        manifest = None
        if art_regions or blank_ids:
            manifest = self._manifest()
            page = manifest["pages"][page_index]
            by_region = {
                region_key(obj["region"]): obj
                for obj in page.get("text_objects") or []
                if isinstance(obj, dict) and isinstance(obj.get("region"), dict)
            }
            for region in art_regions:
                obj = by_region.get(region_key(region))
                if obj is not None:
                    restored.append(obj)
        if blank_ids:
            for obj in page.get("text_objects") or []:
                if (isinstance(obj, dict) and str(obj.get("id")) in blank_ids
                        and str(obj.get("id")) not in story_blanks
                        and isinstance(obj.get("region"), dict)
                        and not text_object_in_preserve_region(page, obj)):
                    if corroborated(obj):
                        regions.append(dict(obj["region"]))
                        restored.append(obj)
                    else:
                        reclassified.append(str(obj["id"]))
        if reclassified:
            story = run.get("story_blank_ids")
            if not isinstance(story, list):
                story = list(story or [])
                run["story_blank_ids"] = story
            for obj_id in reclassified:
                if obj_id not in story:
                    story.append(obj_id)
        if not regions:
            return
        seen: set[tuple] = set()
        unique = []
        for region in regions:
            key = region_key(region)
            if key not in seen:
                seen.add(key)
                unique.append(region)
        regions = unique
        art_unique = len({region_key(region) for region in art_regions})
        try:
            await asyncio.to_thread(pipeline.preserve_and_reinpaint, self.job.chapter_id, page_index, regions, review_reason="kept_art")
            self.report["sfx_kept"] += len(art_regions)
            self.report["restored_regions"] += len(regions) - art_unique
            for obj in restored:
                key = (page_index, str(obj.get("id")))
                if key not in self._art_restore_reviewed:
                    self._art_restore_reviewed.add(key)
                    self._append_page_capped(self.report["review_list"], {
                        "page": page_index + 1, "id": obj.get("id"),
                        "reason": "Mô hình bỏ trống (SFX/chữ nghệ thuật); đã khôi phục ảnh gốc",
                    })
        except (ValueError, RuntimeError, OSError) as exc:
            _j("_append")(self.report["translate_errors"], f"Lát {page_index + 1}: giữ SFX thất bại: {_j('_detail')(exc)[:150]}")
            for obj in restored:
                self._append_page_capped(self.report["review_list"], {
                    "page": page_index + 1, "id": obj.get("id"),
                    "reason": "Mô hình bỏ trống (SFX/chữ nghệ thuật); khôi phục ảnh gốc thất bại — vùng này vẫn trống",
                })

    def _join_stacked_lines(self, indices: list[int]) -> None:
        from app.ai_mode.seams import join_stacked_lines, set_letter_bounds
        from app.routers.translation import prepare_page_balloons
        from app.text_objects import ensure_page_text_objects

        manifest = self._manifest()
        legacy = [index for index in indices if "balloons" not in manifest["pages"][index]]
        joined = sum(prepare_page_balloons(self.job.chapter_id, index) for index in legacy)
        with _j("get_manifest_lock", get_manifest_lock)(self.job.chapter_id):
            manifest = _j("load_manifest_raw", load_manifest_raw)(self.job.chapter_id)
            for page_index in indices:
                ensure_page_text_objects(manifest["pages"][page_index])
                set_letter_bounds(manifest["pages"][page_index])
            self.report["lines_joined"] = joined + join_stacked_lines(manifest, indices)
            _j("save_manifest_raw", save_manifest_raw)(self.job.chapter_id, manifest)

    def _ensure_objects(self, page_index: int) -> None:
        from app.text_objects import ensure_page_text_objects

        with _j("get_manifest_lock", get_manifest_lock)(self.job.chapter_id):
            manifest = _j("load_manifest_raw", load_manifest_raw)(self.job.chapter_id)
            _, changed = ensure_page_text_objects(manifest["pages"][page_index])
            if changed:
                _j("save_manifest_raw", save_manifest_raw)(self.job.chapter_id, manifest)

    def _untranslated(self, page_index: int, only: set[str] | None, blank: set[str]) -> list[dict]:
        from app.region_policy import text_object_in_preserve_region
        from app.ai_mode.seams import seam_mirror_ids

        manifest = self._manifest()
        page = manifest["pages"][page_index]
        blank = blank | seam_mirror_ids(manifest, page_index)
        return [
            obj for obj in page.get("text_objects") or []
            if isinstance(obj, dict) and obj.get("id") and not obj.get("source_missing")
            and not obj.get("overlap_dropped") and not obj.get("joined_into")
            and (not str(obj.get("translation") or "").strip() or language_retry_required(obj))
            and (only is None or str(obj["id"]) in only) and str(obj["id"]) not in blank
            and isinstance(obj.get("region"), dict) and not text_object_in_preserve_region(page, obj)
        ]

    async def _retry_untranslated(self, page_index: int, source_lang: str, only: set[str] | None, *, allow_requests: bool = True) -> None:
        from app.dependencies import pipeline

        await asyncio.to_thread(self._ensure_objects, page_index)
        blank: set[str] = set()
        _j("_append")(self.report["retried_pages"], page_index + 1)
        fruitless = 0
        retry_rounds = _j("RETRY_ROUNDS", 3)
        retry_batch = _j("RETRY_BATCH", 4)
        while allow_requests and fruitless < retry_rounds and not self.job.cancel_requested:
            if self.chapter_first and not self.job.request_ledger.can_send("recovery"):
                break
            targets = self._untranslated(page_index, only, blank)
            if not targets:
                break
            batch = [str(obj["id"]) for obj in targets[:retry_batch]]
            try:
                run = await self._translate_retry(page_index, source_lang, batch)
            except HTTPException as exc:
                _j("_append")(self.report["translate_errors"], f"Lát {page_index + 1} (thử lại): {_j('_detail')(exc)[:200]}")
                fruitless += 1
                continue
            blank.update(set(run.get("blank_ids") or []) - set(run.get("story_blank_ids") or []))
            if set(batch) <= {str(obj["id"]) for obj in self._untranslated(page_index, only, blank)}:
                fruitless += 1
        unresolved = self._untranslated(page_index, only, blank)
        if not unresolved:
            return
        # Keep a flagged non-empty candidate for editing; only restore truly blank regions.
        regions = [dict(obj["region"]) for obj in unresolved if not str(obj.get("translation") or "").strip()]
        restored = True
        try:
            if regions:
                await asyncio.to_thread(pipeline.preserve_and_reinpaint, self.job.chapter_id, page_index, regions,
                                        review_reason="translation_failure")
                self.report["restored_regions"] += len(regions)
        except (ValueError, RuntimeError, OSError) as exc:
            restored = False
            _j("_append")(self.report["translate_errors"], f"Lát {page_index + 1}: khôi phục thất bại: {_j('_detail')(exc)[:150]}")
        for obj in unresolved:
            self._append_page_capped(self.report["review_list"], {
                "page": page_index + 1, "id": obj["id"],
                "reason": ("Bản dịch chưa đạt kiểm tra ngôn ngữ; cần chỉnh sửa" if str(obj.get("translation") or "").strip()
                           else "AI không dịch được sau khi thử lại; đã giữ ảnh gốc" if restored
                           else "AI không dịch được sau khi thử lại; giữ ảnh gốc thất bại — vùng này vẫn trống"),
            })

    def _settle_blanks(self) -> int:
        from app.editorial_gate import UNTRANSLATED_DISPOSITION
        from app.region_policy import text_object_in_preserve_region

        chapter_id = self.job.chapter_id
        settled = 0
        with _j("get_manifest_lock", get_manifest_lock)(chapter_id):
            manifest = _j("load_manifest_raw", load_manifest_raw)(chapter_id)
            for page in manifest.get("pages") or []:
                if not isinstance(page, dict) or page.get("skipped"):
                    continue
                for obj in page.get("text_objects") or []:
                    if (not isinstance(obj, dict) or obj.get("source_missing") or obj.get("joined_into")
                            or obj.get("overlap_dropped") or obj.get("editorial_reviewed")
                            or obj.get("seam_owner")
                            or str(obj.get("translation") or "").strip() or text_object_in_preserve_region(page, obj)):
                        continue
                    obj["editorial_disposition"] = UNTRANSLATED_DISPOSITION
                    obj["needs_review"] = True
                    settled += 1
            if settled:
                _j("save_manifest_raw", save_manifest_raw)(chapter_id, manifest)
        return settled
