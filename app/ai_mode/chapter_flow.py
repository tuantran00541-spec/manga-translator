"""Waterfall V2.5 chapter orchestration: local cleanup QC + hybrid agent L0->L5 translation."""
from __future__ import annotations

import asyncio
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
from app.bubble_evidence import has_bubble_evidence, has_source_ink
from app.translation.prompt_cache import merge_prompt_cache_with_ledger
from app.translation.request_ledger import CHAPTER_REQUEST_LIMIT, request_lane

MAX_CHAPTER_REQUEST_LIMIT = 240


from app.ai_mode.pass1_policy import (
    _collect_pass1_skip_and_preserve,
    _fast_paste_preserve_page,
    _hallucination_or_watermark_reason,
    _inpaint_proposal_regions,
    _is_scanlator_watermark,
    _looks_like_art_text,
    _promote_skipped_bubble_ocr,
    _region_overlaps_any,
    _review_page_digest,
    chapter_request_limit,
    glossary_names_from_cast,
)


class ChapterFlowMixin:
    async def chapter_local_review(self):
        # Seam-mirror ink erase was queued during translate (clean did
        # not exist yet); apply it now.
        await self._apply_pending_seam_repaints()
        indices = self._active_pages()
        self.report["review_sheets"] = 0
        self.report["chapter_local_qc_pending"] = []
        # The heavy 114-slice CPU CTD re-scan burned ~7-8 min/chapter while
        # clean + pre-render rescue already handle dirty regions. Keep it
        # opt-in via MANGA_LOCAL_REVIEW_CTD=1.
        if os.getenv("MANGA_LOCAL_REVIEW_CTD", "0").strip().lower() not in {"1", "true", "yes", "on"}:
            self.report["review_strategy"] = "seam_only_fast"
            self._progress(len(indices), len(indices), "Bỏ qua QC CTD chậm (chỉ xử lý seam)")
            return
        self.report["review_strategy"] = "local_mask_and_ctd"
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
        settled_mem = series_memory.settled_glossary(series, {})
        self._memory = ChapterMemory(
            self.settings.story_notes or series["notes"],
            settled_mem,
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
                    page_objs = latest["pages"][pi].get("text_objects") or []
                    surviving_box_ids = {
                        str(ref)
                        for o in page_objs
                        if isinstance(o, dict) and str(o.get("id")) not in oid_set
                        and not o.get("source_missing") and not o.get("joined_into") and not o.get("overlap_dropped")
                        for ref in (o.get("source_boxes") or [])
                    }
                    orphan_skip_boxes: set[str] = set()
                    for obj in page_objs:
                        if isinstance(obj, dict) and str(obj.get("id")) in oid_set:
                            is_bubble_obj = has_bubble_evidence(obj)
                            obj["translation"] = ""
                            obj["translation_attempted"] = True
                            for ref in (obj.get("source_boxes") or []):
                                if str(ref) not in surviving_box_ids:
                                    orphan_skip_boxes.add(str(ref))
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
                    if orphan_skip_boxes:
                        for b in latest["pages"][pi].get("boxes") or []:
                            if isinstance(b, dict) and str(b.get("id")) in orphan_skip_boxes:
                                b["pass1_skip_clean"] = True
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
            except Exception as exc:
                logger.warning("Translate checkpoint job-ledger persist failed: {}", exc)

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
            if parse_genre(latest.get("genre")) is None:
                latest["genre"] = resolved_wf_genre or select_genre(
                    parse_setting(latest.get("setting")) or existing_setting,
                    manifest_genre,
                    comic_format,
                )
            # Items 33 & 54: persist low-risk series genre/setting immediately so later
            # chapters never re-classify or flip genre even if finish blockers defer glossary.
            if key and (latest.get("genre") or latest.get("setting")):
                _g_persist = str(latest.get("genre") or "").strip()
                _s_persist = str(latest.get("setting") or "").strip()
                try:
                    def _learn_genre_setting(current: dict) -> dict:
                        updated = dict(current)
                        if _g_persist and not updated.get("genre"):
                            updated["genre"] = _g_persist
                        if _s_persist and not updated.get("setting"):
                            updated["setting"] = _s_persist
                        return updated
                    series_memory.update(key, _learn_genre_setting)
                except Exception:
                    pass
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
                hall_reason = _hallucination_or_watermark_reason(it.raw_text, it.vi_text)
                _bubble_evidence = has_bubble_evidence(obj)
                # Policy: standalone art SFX outside bubbles stays untouched
                # (preserved raw, not translated/cleaned). Bubble-enclosed SFX
                # and title that Pass 2 translated, or readable skip sentences,
                # are lettered normally.
                _translated_bubble_item = bool(it.vi_text) and (
                    it.kind == "skip"
                    or (it.kind in ("sfx", "title") and _bubble_evidence)
                )
                if it.kind in ("sfx", "title") and not hall_reason and not _translated_bubble_item:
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
                    # Never leave a blank cleaned bubble when Pass 2 failed to
                    # translate an item: restore its raw pixels from original.
                    if isinstance(obj.get("region"), dict):
                        art_preserve_by_page.setdefault(pi, []).append(dict(obj["region"]))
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
            # Always record pages already clean before this Pass-2 commit so
            # partial resumes (where some pages are already clean and others
            # launched parallel clean) still run post-Pass-2 proposal/preserve patching.
            pages_already_clean: set[int] = set()
            for pi_k in set(art_preserve_by_page) | set(uncleaned_proposals_by_page):
                if 0 <= pi_k < len(latest["pages"]):
                    pg_k = latest["pages"][pi_k]
                    if pg_k.get("clean") and not pg_k.get("process_required"):
                        pages_already_clean.add(pi_k)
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
