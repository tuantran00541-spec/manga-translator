"""Reader-First 2-pass chapter translation coordinator.

Composes ``LLMTransport`` (session_cache.py), ``Pass1Mixin`` (pass1_read.py),
and ``Pass2Mixin`` (pass2_translate.py) behind a single clean client interface.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
import copy
import hashlib
import json
import os
import re
import threading
import time
from typing import Any, Callable

import numpy as np

from app.ai_mode.checkpoint import is_state_fresh, state_fingerprint
from app.logging_config import logger
from app.translation.genre_menus import parse_genre
from app.translation.lane_routing import TEXT, VISION
from app.translation.pass1_read import (
    NO_CACHE_KEEP_TURNS,
    PAGES_PER_SHEET,
    PASS1_COMPACT_CHARS,
    PASS1_MAX_PIXELS_PER_TURN,
    RESCUE_STRIP_MAX_H,
    SESSION_EPOCH_SEED_TURNS,
    SESSION_EPOCH_TURNS,
    SESSION_MAX_ARCHIVED_TURNS,
    SESSION_PAGES_PER_TURN,
    Pass1Mixin,
    _build_pass1_transcript_packet,
    _cast_registry_line,
    _compose_sheet,
    _draw_annotated_tile,
    _encode_png_b64,
    _format_pass1_turn_block,
    _normalize_kind,
    _pack_pass1_turn_groups,
    _pass1_history_window,
)
from app.translation.pass2_translate import (
    NO_CACHE_KEEP_CHUNKS,
    PASS2_CHUNK_SIZE,
    PASS2_COMPACT_CHARS,
    PASS2_EPOCH_CHUNKS,
    PASS2_EPOCH_SEED_CHUNKS,
    Pass2Mixin,
    _build_pass2_history_packet,
    _format_pass2_chunk_block,
    _parse_translations,
    _script_line_hash,
    _strip_diacritics,
    _translation_needs_repair,
    enforce_glossary_diacritics,
)
from app.translation.prompt_cache import (
    extract_cache_counts,
    prompt_cache_report_from_stage_usages,
)
from app.translation.prompts import shared_rulebook
from app.translation.session_cache import (
    NO_CACHE_MISS_STREAK,
    LLMTransport,
    _StageCacheMonitor,
    checkpoint_discard_reason,
    compute_base_content_fingerprint,
    compute_waterfall_fingerprint,
    genre_drift_acceptable,
    route_content_fingerprint,
    setting_drift_acceptable,
)
from app.translation.token_budget import ContextOverflow, OutputTruncated
from app.translation.translation_cache import (
    chunk_context_key,
    context_digest as _semantic_context_digest,
    get_translation_cache,
)
from app.translation.types import (
    VALID_L1_KINDS,
    WATERFALL_CHECKPOINT_VERSION,
    WaterfallItem,
    WaterfallResult,
    effective_char_budget,
    is_placeholder_translation,
    is_verbatim_non_translatable,
    normalize_speaker_pair,
    page_image_digest,
)

NO_CACHE_MIN_PREFIX_CHARS = 2_000
SESSION_MODE_ENV = "MANGA_READER_FIRST_SESSION"


class ReaderFirstClient(Pass1Mixin, Pass2Mixin, LLMTransport):
    """Unified 2-pass Reader-First translation engine (Pass 1 vision -> Pass 2 text)."""

    def __init__(
        self,
        *args,
        reading_order: str = "rtl_ttb",
        sheet_layout: str = "rtl",
        session_mode: bool | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.reading_order = str(reading_order or "rtl_ttb").strip().lower()
        # Manga sheet layout: "rtl" = mirrored-Z grid (page 0 top-right);
        # "z" = LTR Z grid (page 0 top-left). Webtoon strips ignore this.
        self.sheet_layout = "z" if str(sheet_layout or "rtl").strip().lower() == "z" else "rtl"
        if session_mode is None:
            env_flag = os.getenv(SESSION_MODE_ENV, "").strip().lower()
            self.session_mode = env_flag not in {"0", "false", "no", "off"}
        else:
            self.session_mode = bool(session_mode)
        self._session_image_cap: int | None = None


    @staticmethod
    def _extract_cache_counts(usage: dict[str, Any]) -> tuple[int, int]:
        return extract_cache_counts(usage)


    def _save_state(self, state: dict[str, Any]) -> None:
        # Keep the checkpoint's route record current so a crash after a
        # mid-job swap resumes with truthful provenance.
        try:
            state["routes"] = self.lane_router.snapshot()
        except Exception:
            pass
        super()._save_state(state)


    @staticmethod
    def _reasoning_effort_for_stage(stage: str) -> str:
        """Resolve Reader-First reasoning effort without hardcoding unbounded 'high'.

        Pass 1 (`l1_read`, reading 3 annotated pages per turn) defaults to
        ``medium`` because transcription/speaker/kind errors propagate across
        the entire chapter; ``scan`` and ``l4_translate`` stay at ``low``.
        """
        valid = {"none", "minimal", "low", "medium", "high"}
        if stage == "l1_read":
            env_l1 = os.getenv("MANGA_READER_FIRST_L1_REASONING_EFFORT", "").strip().lower()
            if env_l1 in valid:
                return env_l1
        env_rf = os.getenv("MANGA_READER_FIRST_REASONING_EFFORT", "").strip().lower()
        if env_rf in valid:
            return env_rf
        env_global = os.getenv("MANGA_TRANSLATION_REASONING_EFFORT", "").strip().lower()
        if env_global in valid:
            return env_global
        return "medium" if stage == "l1_read" else "low"


    @staticmethod
    def _merge_usages(usages: list[dict[str, Any]]) -> dict[str, Any]:
        merged: dict[str, Any] = {}

        def _add(target: dict[str, Any], src: dict[str, Any]) -> None:
            for key, value in src.items():
                if isinstance(value, bool):
                    target[key] = value
                elif isinstance(value, (int, float)):
                    target[key] = target.get(key, 0) + value
                elif isinstance(value, dict):
                    sub = target.get(key)
                    if not isinstance(sub, dict):
                        sub = {}
                        target[key] = sub
                    _add(sub, value)
                elif key not in target:
                    target[key] = value

        for usage in usages:
            if isinstance(usage, dict):
                _add(merged, usage)
        return merged


    def run_chapter(
        self,
        items: list[WaterfallItem],
        *,
        image_loader: Callable[[int], np.ndarray | None],
        dropped_by_page: dict[int, list[str]] | None = None,
        story_notes: str = "",
        series_title: str = "",
        existing_setting: str | None = None,
        series_characters: dict[str, str] | None = None,
        series_glossary: list[dict[str, str]] | None = None,
        series_address: list[dict[str, str]] | None = None,
        checkpoint_state: dict[str, Any] | None = None,
        genre: str | None = None,
        comic_format: str | None = None,
        on_pass1_complete: Callable[[list[WaterfallItem]], None] | None = None,
        ocr_fn: Callable[[WaterfallItem], str] | None = None,
    ) -> WaterfallResult:
        t_start = time.time()
        dropped_map = dict(dropped_by_page or {})
        errors: list[str] = []
        if not items:
            return WaterfallResult(
                setting=existing_setting or "",
                director={"setting": existing_setting or "", "characters": {}, "address_matrix": {}, "glossary": {}, "speaker_map": {}},
                peek_pages=[],
                items=[],
                applied_fixes={},
                dropped_by_page=dropped_map,
                stage_stats={"reader_first": {"calls": 0, "wall_s": 0.0}},
            )

        vision_route = self.lane_router.route_for(VISION)
        text_route = self.lane_router.route_for(TEXT)
        # Bind fingerprints to page pixels like the waterfall path: item
        # signatures are coordinates only, so replaced raw pages with
        # unchanged detections must not replay stale Pass 1 reads.
        image_digests: dict[str, str] = {}
        for page_index in sorted({it.page_index for it in items}):
            try:
                image_digests[str(page_index)] = page_image_digest(image_loader(page_index))
            except Exception:
                image_digests[str(page_index)] = "load-error"
        rf_pass1_prompts = [
            self._reading_guidance(session=False),
            self._reading_guidance(session=True),
            self._build_pass1_system_prompt(session=False),
            self._build_pass1_system_prompt(session=True),
        ]
        rf_pass2_prompts = [
            self._pass2_static_prompt(),
            self._pass2_prompt_version(genre, comic_format),
            self._build_pass2_system_prompt(),
        ]
        fp_common = {
            "genre": genre,
            "comic_format": comic_format,
            "session_mode": self.session_mode,
            "rulebook_include_ingest_rules": False,
        }
        fp_common_p1 = {
            "comic_format": comic_format,
            "session_mode": self.session_mode,
            "rulebook_include_ingest_rules": False,
        }
        fp = compute_waterfall_fingerprint(
            items=items,
            provider_id=vision_route.provider_id,
            model=vision_route.model,
            target_lang=self.target_lang,
            story_notes=story_notes,
            existing_setting=existing_setting,
            series_characters=series_characters,
            series_glossary=series_glossary,
            provider_base=vision_route.provider_base,
            image_digests=image_digests,
            extra_prompts=rf_pass1_prompts + rf_pass2_prompts,
            **fp_common,
        )
        # Per-pass fingerprints: Pass 1 cache validity follows the vision
        # lane (independent of genre, which Pass 1 never sees and Pass 2
        # writes into manifest["genre"]), Pass 2 follows the text lane,
        # and the route-less base fingerprint proves the checkpoint belongs
        # to this chapter content regardless of self-inferred genre/setting.
        pass1_fp = route_content_fingerprint(
            items=items, route=vision_route, target_lang=self.target_lang,
            story_notes=story_notes, image_digests=image_digests,
            extra_prompts=rf_pass1_prompts, **fp_common_p1,
        )
        pass2_fp = route_content_fingerprint(
            items=items, route=text_route, target_lang=self.target_lang,
            story_notes=story_notes, image_digests=image_digests,
            extra_prompts=rf_pass2_prompts, **fp_common,
        )
        content_fp = pass1_fp
        base_fp = compute_base_content_fingerprint(
            items=items, target_lang=self.target_lang, story_notes=story_notes,
            image_digests=image_digests,
            extra_prompts=rf_pass1_prompts, **fp_common_p1,
        )
        legacy_content_fp = (
            str(checkpoint_state.get("content_fingerprint") or "")
            if isinstance(checkpoint_state, dict) else ""
        )
        full_fp_match = is_state_fresh(checkpoint_state, fp)
        pass1_ok = full_fp_match or (
            isinstance(checkpoint_state, dict)
            and (
                str(checkpoint_state.get("pass1_fingerprint") or "") == pass1_fp
                or legacy_content_fp == pass1_fp
            )
        )
        pass2_route_ok = full_fp_match or (
            isinstance(checkpoint_state, dict)
            and (
                str(checkpoint_state.get("pass2_fingerprint") or "") == pass2_fp
                or legacy_content_fp == pass2_fp
            )
        )
        base_ok = full_fp_match or (
            isinstance(checkpoint_state, dict)
            and (
                str(checkpoint_state.get("base_content_fingerprint") or "") == base_fp
                or legacy_content_fp in (pass1_fp, pass2_fp)
            )
        )
        # Accept the checkpoint when the full fingerprint matches, or when
        # only setting/genre/series drifted (this chapter's own translate
        # phase writes inferred setting and genre to the manifest and finish
        # learns series memory; neither may invalidate Pass 1 reads or
        # finished Pass 2 translations after a clean/review/render crash).
        # Also allow reusing a completed translate checkpoint when the job
        # itself resumed mid-pipeline (clean/render crash).
        setting_ok = setting_drift_acceptable(checkpoint_state, existing_setting)
        genre_ok = genre_drift_acceptable(checkpoint_state, genre)
        state_fresh = full_fp_match or (
            isinstance(checkpoint_state, dict)
            and checkpoint_state.get("version") == WATERFALL_CHECKPOINT_VERSION
            and base_ok
            and setting_ok
            and genre_ok
        )
        discard = checkpoint_discard_reason(
            checkpoint_state,
            state_fresh=state_fresh,
            pass1_ok=pass1_ok,
            full_fp_match=full_fp_match,
            pass2_route_ok=pass2_route_ok,
            base_ok=base_ok,
            setting_ok=setting_ok,
            genre_ok=genre_ok,
        )
        if discard is not None:
            logger.warning(
                "Reader-First checkpoint Pass 1 discarded (re-read required): {}",
                discard,
            )
        state = copy.deepcopy(checkpoint_state) if state_fresh else {
            "version": WATERFALL_CHECKPOINT_VERSION,
            "fingerprint": fp,
            "mode": "reader_first",
        }
        if state_fresh and not pass1_ok:
            # Vision lane changed but content is identical (base
            # fingerprint matched): keep Pass 1 rows/turns and read only
            # what is missing.  Mid-job fallback already mixes models
            # per row (route_by_seq keeps provenance); wiping here forced
            # a full chapter re-read on a provider-store change
            # (Grand Duke ch1: 39 turns replayed).
            logger.info(
                "Reader-First vision lane changed on resume; keeping {} "
                "Pass 1 rows (same content), reading only missing turns",
                len(state.get("pass1_by_seq") or {}),
            )
        state["fingerprint"] = fp
        state["content_fingerprint"] = content_fp
        state["base_content_fingerprint"] = base_fp
        state["pass1_fingerprint"] = pass1_fp
        state["pass2_fingerprint"] = pass2_fp
        state.setdefault("input_setting", existing_setting)
        state.setdefault("input_genre", str(genre or "").strip())

        pass1_by_seq: dict[int, dict[str, Any]] = {}
        # Pass 1 / Pass 2 cache is measured separately: Pass 1 sheets have
        # little shared prefix, Pass 2 is the append-only history session.
        pass1_usage_records: list[dict[str, Any]] = []
        pass2_usage_records: list[dict[str, Any]] = []
        saved_p1 = state.get("pass1_by_seq")
        if isinstance(saved_p1, dict):
            for k, v in saved_p1.items():
                try:
                    pass1_by_seq[int(k)] = dict(v)
                except (TypeError, ValueError):
                    pass
        pass1_route_by_seq: dict[int, dict[str, Any]] = {}
        saved_p1_routes = state.get("pass1_route_by_seq")
        if isinstance(saved_p1_routes, dict):
            for k, v in saved_p1_routes.items():
                try:
                    if isinstance(v, dict):
                        pass1_route_by_seq[int(k)] = dict(v)
                except (TypeError, ValueError):
                    pass

        # Pass 1: archived-image session (3 pages/turn, sequential) OR default
        # parallel 4-page sheets (skipping batches already in checkpoint).
        pages_map: dict[int, list[WaterfallItem]] = {}
        for it in items:
            pages_map.setdefault(it.page_index, []).append(it)
        ordered_pages = sorted(pages_map.keys())
        sheet_batches: list[tuple[str, list[WaterfallItem]]] = []
        session_turn_count = 0
        archived_session_turns: list[dict[str, Any]] = []
        if self.session_mode and isinstance(state.get("pass1_session_turns"), list):
            for t in state["pass1_session_turns"]:
                if not isinstance(t, dict) or not t.get("user") or not t.get("assistant"):
                    continue
                rec: dict[str, Any] = {
                    "user": str(t["user"]),
                    "assistant": str(t["assistant"]),
                }
                if isinstance(t.get("turn"), int):
                    rec["turn"] = int(t["turn"])
                archived_session_turns.append(rec)
            archived_session_turns = archived_session_turns[-SESSION_MAX_ARCHIVED_TURNS:]

        ocr_results: dict[int, str] = {}
        ocr_stop = threading.Event()
        ocr_pool: ThreadPoolExecutor | None = None
        ocr_future = None
        if ocr_fn is not None:
            ocr_targets = sorted(
                [
                    it for it in items
                    if not (it.ocr_text or "").strip()
                    and (it.region.get("x2", 0) - it.region.get("x1", 0)) >= 14
                    and (it.region.get("y2", 0) - it.region.get("y1", 0)) >= 14
                ],
                key=lambda x: (
                    0 if (getattr(x, "verified_balloon", False)
                          or getattr(x, "container_hint", "") in ("bubble", "spiky")) else 1,
                    x.seq,
                ),
            )
            if ocr_targets:
                def _run_bg_ocr() -> None:
                    for it_o in ocr_targets:
                        if ocr_stop.is_set() or (self.cancel_check and self.cancel_check()):
                            break
                        try:
                            txt = str(ocr_fn(it_o) or "").strip()
                            if txt:
                                ocr_results[it_o.seq] = txt
                        except Exception:
                            continue

                ocr_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rf_ocr")
                ocr_future = ocr_pool.submit(_run_bg_ocr)

        pass1_cache_monitor = _StageCacheMonitor("pass1")
        pass1_compactions = 0
        if not state.get("pass1_done"):
            if self.session_mode:
                packed_turns = _pack_pass1_turn_groups(
                    ordered_pages,
                    pages_map,
                    pass1_by_seq,
                    image_loader,
                    max_pages=SESSION_PAGES_PER_TURN,
                    max_pixels=PASS1_MAX_PIXELS_PER_TURN,
                )
                total_turns = len(packed_turns)
                session_turn_count = total_turns
                self._emit_progress(0, max(1, total_turns + 1), "Reader-First Session Pass 1: đang đọc trang truyện...")
                sys_session = self._build_pass1_system_prompt(session=True)
                epoch_start_turn = 1
                epoch_cast_registry = ""
                for t_idx, (page_group, loaded_imgs) in enumerate(packed_turns, start=1):
                    group_items = [it for pi in page_group for it in pages_map[pi]]
                    if group_items and all(it.seq in pass1_by_seq for it in group_items):
                        continue
                    page_units: list[tuple[str, list[WaterfallItem]]] = []
                    for pi in page_group:
                        im = loaded_imgs.get(pi)
                        if im is None:
                            im = image_loader(pi)
                        if im is None:
                            continue
                        p_items = pages_map[pi]
                        tile = _draw_annotated_tile(im, p_items, pi + 1)
                        page_units.append((_encode_png_b64(tile), p_items))
                    # Release raw images for this group as soon as PNG tiles are built.
                    loaded_imgs.clear()
                    if not page_units:
                        continue
                    # Partial-turn resume: drop any stale transcript for a turn about to be re-read.
                    archived_session_turns = [
                        rec for rec in archived_session_turns
                        if rec.get("turn") != t_idx
                        and not str(rec.get("user") or "").startswith(f"Reading turn {t_idx}/")
                    ]

                    transcript_packet = ""
                    cast_registry_for_tail = ""
                    if archived_session_turns:
                        if pass1_cache_monitor.is_no_cache:
                            # No-cache provider (e.g. Luna): tiny rolling window + cast registry.
                            window = archived_session_turns[-NO_CACHE_KEEP_TURNS:]
                            cast_line = _cast_registry_line(pass1_by_seq)
                            transcript_packet = _build_pass1_transcript_packet(
                                window, cast_registry=cast_line,
                            )
                        else:
                            # Cache-active/probing (e.g. River): Chaos append-only epoch packet.
                            if t_idx - epoch_start_turn >= SESSION_EPOCH_TURNS:
                                epoch_start_turn = t_idx
                                epoch_cast_registry = _cast_registry_line(pass1_by_seq)
                                pass1_compactions += 1
                            window = _pass1_history_window(
                                archived_session_turns, t_idx, epoch_start=epoch_start_turn,
                            )
                            candidate_packet = _build_pass1_transcript_packet(
                                window, cast_registry=epoch_cast_registry,
                            )
                            if len(candidate_packet) > PASS1_COMPACT_CHARS and len(window) > SESSION_EPOCH_SEED_TURNS:
                                epoch_start_turn = t_idx
                                epoch_cast_registry = _cast_registry_line(pass1_by_seq)
                                pass1_compactions += 1
                                window = archived_session_turns[-SESSION_EPOCH_SEED_TURNS:]
                                transcript_packet = _build_pass1_transcript_packet(
                                    window, cast_registry=epoch_cast_registry,
                                )
                            else:
                                transcript_packet = candidate_packet

                    session_history: list[dict[str, Any]] = [{"role": "system", "content": sys_session}]
                    prefix_chars = len(sys_session) + len(transcript_packet)
                    try:
                        rows, u_txt, a_txt, usage, route_info = self._read_session_turn(
                            page_units,
                            turn_idx=t_idx,
                            total_turns=total_turns,
                            session_history=session_history,
                            cast_registry=cast_registry_for_tail,
                            transcript_packet=transcript_packet,
                        )
                        if usage:
                            pass1_usage_records.append(usage)
                            pass1_cache_monitor.record(usage, prefix_chars=prefix_chars)
                        turn_allowed_ids = {it.seq for it in group_items}
                        for row in rows:
                            if isinstance(row, dict) and "id" in row:
                                try:
                                    seq = int(row["id"])
                                    if seq not in turn_allowed_ids:
                                        logger.warning(
                                            "Reader-First Pass 1 session turn {} ignored out-of-turn id={}",
                                            t_idx, seq,
                                        )
                                        continue
                                    pass1_by_seq[seq] = row
                                    if route_info:
                                        pass1_route_by_seq[seq] = route_info
                                except (TypeError, ValueError):
                                    pass
                        archived_session_turns.append({
                            "user": f"{u_txt} [{len(page_units)} pages read and archived]",
                            "assistant": a_txt,
                            "turn": t_idx,
                        })
                    except Exception as exc:
                        errors.append(f"Reader-First Session Pass 1 turn {t_idx}: {str(exc)[:180]}")
                    state["pass1_done"] = False
                    state["pass1_by_seq"] = {str(k): v for k, v in pass1_by_seq.items()}
                    state["pass1_route_by_seq"] = {str(k): v for k, v in pass1_route_by_seq.items()}
                    state["pass1_session_turns"] = archived_session_turns[-SESSION_MAX_ARCHIVED_TURNS:]
                    self._save_state(state)
                    self._emit_progress(
                        t_idx,
                        total_turns + 1,
                        f"Reader-First Session · {t_idx}/{total_turns} lượt",
                    )
            else:
                self._emit_progress(0, max(1, len(ordered_pages)), "Reader-First Pass 1: đang đọc trang truyện...")
                rtl = self.reading_order == "rtl_ttb"
                for start in range(0, len(ordered_pages), PAGES_PER_SHEET):
                    page_group = ordered_pages[start : start + PAGES_PER_SHEET]
                    group_items = [it for pi in page_group for it in pages_map[pi]]
                    if group_items and all(it.seq in pass1_by_seq for it in group_items):
                        continue
                    tiles: list[np.ndarray] = []
                    batch_items: list[WaterfallItem] = []
                    for pi in page_group:
                        im = image_loader(pi)
                        if im is None:
                            continue
                        p_items = pages_map[pi]
                        tiles.append(_draw_annotated_tile(im, p_items, pi + 1))
                        batch_items.extend(p_items)
                    if tiles and batch_items:
                        sheet_img = _compose_sheet(tiles, rtl=rtl, z_layout=(self.sheet_layout == "z"))
                        sheet_batches.append((_encode_png_b64(sheet_img), batch_items))

                if sheet_batches:
                    max_w = min(3, self.workers, len(sheet_batches))
                    with ThreadPoolExecutor(max_workers=max(1, max_w)) as pool:
                        futs = {
                            pool.submit(copy_context().run, self._read_sheet_batch, b64, b_items): idx
                            for idx, (b64, b_items) in enumerate(sheet_batches)
                        }
                        done_sheets = 0
                        for fut in as_completed(futs):
                            idx = futs[fut]
                            done_sheets += 1
                            try:
                                rows, usage, route_info = fut.result()
                                if usage:
                                    pass1_usage_records.append(usage)
                                batch_allowed_ids = {it.seq for it in sheet_batches[idx][1]}
                                for row in rows:
                                    if isinstance(row, dict) and "id" in row:
                                        try:
                                            seq = int(row["id"])
                                            if seq not in batch_allowed_ids:
                                                logger.warning(
                                                    "Reader-First Pass 1 sheet {} ignored out-of-batch id={}",
                                                    idx, seq,
                                                )
                                                continue
                                            pass1_by_seq[seq] = row
                                            if route_info:
                                                pass1_route_by_seq[seq] = route_info
                                        except (TypeError, ValueError):
                                            pass
                            except Exception as exc:
                                errors.append(f"Reader-First Pass 1 sheet {idx + 1}: {str(exc)[:180]}")
                            # Persist after every sheet: a server/VM death
                            # mid-Pass-1 must not lose sheets already read.
                            state["pass1_done"] = False
                            state["pass1_by_seq"] = {str(k): v for k, v in pass1_by_seq.items()}
                            state["pass1_route_by_seq"] = {
                                str(k): v for k, v in pass1_route_by_seq.items()
                            }
                            self._save_state(state)
                            self._emit_progress(
                                done_sheets,
                                len(sheet_batches) + 1,
                                f"Reader-First Pass 1 · {done_sheets}/{len(sheet_batches)} sheet",
                            )

            # Bounded rescue for any missed box IDs (only if no sheet-level transport error)
            missed = [
                it for it in items
                if it.seq not in pass1_by_seq and not is_verbatim_non_translatable(it.ocr_text)
            ]
            if missed:
                try:
                    rescued, rescue_usages, rescue_routes = self._rescue_missed_items(missed, image_loader)
                    pass1_by_seq.update(rescued)
                    pass1_route_by_seq.update(rescue_routes)
                    pass1_usage_records.extend(rescue_usages)
                except Exception as exc:
                    errors.append(f"Reader-First Pass 1 rescue: {str(exc)[:180]}")

            state["pass1_done"] = not bool(errors)
            state["pass1_by_seq"] = {str(k): v for k, v in pass1_by_seq.items()}
            state["pass1_route_by_seq"] = {str(k): v for k, v in pass1_route_by_seq.items()}
            self._save_state(state)

        # Apply Pass 1 results onto WaterfallItem
        pass1_missing_seqs: list[int] = []
        for it in items:
            row = pass1_by_seq.get(it.seq)
            if row is not None:
                it.raw_text = str(row.get("src") or "").strip()
                it.kind = _normalize_kind(row.get("kind"))
                # Punctuation-only reads are dialogue content, never
                # SFX/skip material (waterfall sanitize_l1_item parity):
                # without this, "..."/"?" bubbles never reach Pass 2.
                if it.raw_text and not any(ch.isalnum() for ch in it.raw_text):
                    it.kind = "speech"
                it.spk = str(row.get("spk") or "?").strip() or "?"
                it.to = str(row.get("to") or "?").strip() or "?"
                it.l1_done = True
                if not it.raw_text and it.kind not in ("sfx", "skip", "title"):
                    pass1_missing_seqs.append(it.seq)
            elif is_verbatim_non_translatable(it.ocr_text):
                it.raw_text = str(it.ocr_text).strip()
                it.kind = "speech"
                it.l1_done = True
            else:
                pass1_missing_seqs.append(it.seq)

        if pass1_missing_seqs:
            errors.append(
                "Reader-First Pass 1: "
                f"{len(pass1_missing_seqs)} box(es) unreadable/missing after rescue "
                f"(seq {', '.join(str(seq) for seq in pass1_missing_seqs[:12])})"
            )

        def _merge_bg_ocr() -> None:
            for it in items:
                if not (it.ocr_text or "").strip():
                    txt = ocr_results.get(it.seq)
                    if txt:
                        it.ocr_text = txt

        # Merge whatever background OCR already finished BEFORE the
        # callback: chapter_flow's OCR promotion sync-OCRs any bubble
        # whose ocr_text is still empty, so merging only after the
        # callback re-OCR'd boxes the pool had already read. This is a
        # non-blocking snapshot; the pool keeps running and the final
        # merge below picks up the rest.
        _merge_bg_ocr()

        if on_pass1_complete is not None:
            try:
                on_pass1_complete(items)
            except Exception as exc:
                logger.warning("Reader-First on_pass1_complete callback failed: {}", exc)

        if ocr_future is not None:
            try:
                ocr_future.result(timeout=8.0)
            except Exception:
                pass
            finally:
                ocr_stop.set()
        if ocr_pool is not None:
            ocr_pool.shutdown(wait=False)
        _merge_bg_ocr()

        # Pass 2: Full-chapter translation in 1+ text calls
        known_characters: dict[str, str] = dict(series_characters or {})
        known_address: dict[str, str] = {}
        for row in (series_address or []):
            if isinstance(row, dict) and row.get("from") and row.get("to"):
                pair = normalize_speaker_pair(f"{row['from']} -> {row['to']}")
                known_address[pair] = f"{row.get('self', '')}/{row.get('other', '')}".strip("/")
        known_glossary: dict[str, str] = {}
        for g in (series_glossary or []):
            if isinstance(g, dict) and g.get("source") and g.get("target"):
                known_glossary[str(g["source"]).strip()] = str(g["target"]).strip()

        _norm_ocr_re = re.compile(r"[^\w\u00c0-\u1ef9\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7a3]+")
        script_lines: list[dict[str, Any]] = []
        for it in items:
            # B2 + Group 2b: readable non-watermark text inside a bubble
            # (even if Pass 1 tagged it sfx/title/skip) joins Pass 2 so LaMa
            # never erases it into a blank bubble; standalone art sfx/title/skip
            # outside bubbles stay preserved.
            _is_bubble = (
                getattr(it, "verified_balloon", False)
                or getattr(it, "container_hint", "") in ("bubble", "spiky")
            )
            from app.region_policy import is_non_story_credit_text

            _is_wm = is_non_story_credit_text(str(it.raw_text or ""))
            # A readable sentence tagged skip is dialogue until proven
            # otherwise, bubble evidence or not: gating on _is_bubble made
            # skip terminal and the clean step erased the line into a
            # blank bubble (2026-12-28 manga audit, ch1p5). Credit /
            # watermark matter and short SFX-like reads stay skip; sfx and
            # title keep the bubble gate.
            _src_text = str(it.raw_text or "").strip()
            _word_tokens = re.findall(r"[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ']*", _src_text)
            _cjk_chars = re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", _src_text)
            _is_credit = bool(re.search(
                r"\b(?:presented|translated|typeset|proofread|redrawn|scanlated|"
                r"brought\s+to\s+you)\b[^.]{0,40}\bby\b"
                r"|\b(?:www\.|https?://|discord\.gg)|\.com\b",
                _src_text, re.I))
            _skip_sentence = (
                it.kind == "skip" and not _is_wm and not _is_credit
                and (
                    (len(_word_tokens) >= 3 and sum(len(t) for t in _word_tokens) >= 12)
                    or len(_cjk_chars) >= 6
                )
            )
            _bubble_translatable = (
                (_is_bubble and it.kind in ("sfx", "title", "skip") and not _is_wm)
                or _skip_sentence
            )
            # Policy: standalone art SFX outside bubbles stays untouched
            # (skip/preserve, handled by Pass 1.5); only bubble-enclosed SFX
            # or readable skip sentences enter Pass 2.
            if (it.kind in ("sfx", "title", "skip") and not _bubble_translatable) or not it.raw_text:
                continue
            if is_verbatim_non_translatable(it.raw_text):
                it.vi_text = it.raw_text
                it.vi_before_qa = it.raw_text
                continue
            line_entry: dict[str, Any] = {
                "id": it.seq,
                "src": it.raw_text,
                "kind": it.kind,
                "spk": it.spk,
                "to": it.to,
                "max_chars": effective_char_budget(it.char_budget, it.raw_text),
            }
            ocr_txt = str(it.ocr_text or "").strip()
            if ocr_txt and _norm_ocr_re.sub("", ocr_txt.lower()) != _norm_ocr_re.sub("", it.raw_text.lower()):
                line_entry["ocr"] = ocr_txt
            script_lines.append(line_entry)

        setting_out = str(existing_setting or "").strip()
        trans_by_id: dict[int, str] = {}
        # Restore Pass 2 progress persisted by a previous (crashed) run:
        # finished translations and the context accumulated alongside them.
        saved_p2 = state.get("pass2_by_id")
        if isinstance(saved_p2, dict):
            for k, v in saved_p2.items():
                try:
                    text = v.strip() if isinstance(v, str) else ""
                    if text:
                        trans_by_id[int(k)] = text
                except (TypeError, ValueError):
                    pass
        # A finished translation survives a lane swap only when the script
        # line it was translated from is unchanged.  New checkpoints prove
        # that per line with script hashes; legacy checkpoints (no hashes)
        # keep translations only when both pass fingerprints still match.
        script_hashes = {line["id"]: _script_line_hash(line) for line in script_lines}
        saved_hashes = state.get("pass2_script_hashes")
        if isinstance(saved_hashes, dict) and saved_hashes:
            trans_by_id = {
                seq: text for seq, text in trans_by_id.items()
                if str(saved_hashes.get(str(seq)) or "") == script_hashes.get(seq)
            }
        elif not ((pass1_ok or state_fresh) and pass2_route_ok):
            trans_by_id = {}
        pass2_route_by_id: dict[int, dict[str, Any]] = {}
        saved_p2_routes = state.get("pass2_route_by_id")
        if isinstance(saved_p2_routes, dict):
            for k, v in saved_p2_routes.items():
                try:
                    seq = int(k)
                    if seq in trans_by_id and isinstance(v, dict):
                        pass2_route_by_id[seq] = dict(v)
                except (TypeError, ValueError):
                    pass
        # Pass 2 context (setting/cast/glossary) is script-derived: keep it
        # across a text-lane swap, drop it when the vision lane re-read the
        # chapter and no translation survived the hash filter.
        keep_pass2_context = pass1_ok or state_fresh or bool(trans_by_id)
        if keep_pass2_context and str(state.get("pass2_setting") or "").strip():
            setting_out = str(state["pass2_setting"]).strip()
        if keep_pass2_context:
            for state_key, target in (
                ("pass2_characters", known_characters),
                ("pass2_address", known_address),
                ("pass2_glossary", known_glossary),
            ):
                saved_ctx = state.get(state_key)
                if isinstance(saved_ctx, dict):
                    for k, v in saved_ctx.items():
                        if str(k).strip() and str(v).strip():
                            target[str(k).strip()] = str(v).strip()

        def _persist_pass2() -> None:
            state["pass2_by_id"] = {str(k): v for k, v in trans_by_id.items()}
            state["pass2_script_hashes"] = {
                str(seq): script_hashes[seq] for seq in trans_by_id if seq in script_hashes
            }
            state["pass2_route_by_id"] = {
                str(k): v for k, v in pass2_route_by_id.items() if k in trans_by_id
            }
            state["pass2_setting"] = setting_out
            state["pass2_characters"] = dict(known_characters)
            state["pass2_address"] = dict(known_address)
            state["pass2_glossary"] = dict(known_glossary)
            self._save_state(state)

        self._p2_persist_final = _persist_pass2
        pass2_story_notes = story_notes or ""
        clean_title = str(series_title or "").strip()
        if clean_title and clean_title.lower() not in pass2_story_notes.lower():
            pass2_story_notes = f"Title: {clean_title}" + (f"\n{pass2_story_notes}" if pass2_story_notes else "")

        if script_lines:
            if (
                str(comic_format or "").strip().lower() == "manhwa"
                and str(self.target_lang or "").lower() in {"vi", "vie", "vietnamese"}
                and not parse_genre(genre)
            ):
                saved_genre = parse_genre(state.get("pass2_genre")) if keep_pass2_context else None
                if saved_genre and saved_genre != "manga":
                    genre = saved_genre
                elif not setting_out:
                    classified_genre, g_usages = self._classify_webtoon_genre(
                        script_lines, story_notes, series_title=clean_title
                    )
                    if g_usages:
                        pass2_usage_records.extend(g_usages)
                    if classified_genre:
                        genre = classified_genre
                        state["pass2_genre"] = classified_genre
                        self._save_state(state)
            saved_stable = state.get("pass2_stable_context")
            if keep_pass2_context and isinstance(saved_stable, dict) and saved_stable.get("target_lang"):
                self._stable_pass2_context = {
                    "target_lang": str(saved_stable.get("target_lang") or self.target_lang_name),
                    "story_notes": str(saved_stable.get("story_notes") or ""),
                    "setting": str(saved_stable.get("setting") or ""),
                    "characters": dict(saved_stable.get("characters") or {}),
                    "address": dict(saved_stable.get("address") or {}),
                    "glossary": dict(saved_stable.get("glossary") or {}),
                }
            else:
                self._stable_pass2_context = {
                    "target_lang": self.target_lang_name,
                    "story_notes": pass2_story_notes,
                    "setting": setting_out,
                    "characters": dict(known_characters),
                    "address": dict(known_address),
                    "glossary": dict(known_glossary),
                }
                state["pass2_stable_context"] = copy.deepcopy(self._stable_pass2_context)
                _persist_pass2()
            self._last_sent_pass2_ctx = copy.deepcopy(self._stable_pass2_context)
            # P2-10 semantic cache: lines whose translation inputs are
            # unchanged since a previous run are restored without an AI
            # call. The context digest covers the stable Pass 2 context
            # (setting/cast/address/glossary incl. series memory, story
            # notes); glossary or model changes miss by construction.
            # Chunk-context entries restore the context a cached chunk
            # established, so skipping a chunk does not lose its learning.
            _tcache = get_translation_cache()
            _p2_ctx_digest = _semantic_context_digest(self._stable_pass2_context)
            _p2_model_id = self._text_route_model_id()
            _p2_prompt_version = self._pass2_prompt_version(genre, comic_format)
            _line_by_id = {line["id"]: line for line in script_lines}
            _p2_line_keys = {
                line["id"]: self._pass2_line_key(line, _p2_ctx_digest, _p2_model_id, genre, comic_format)
                for line in script_lines
            }

            def _p2_range_context_key(range_lines: list[dict[str, Any]]) -> str:
                return chunk_context_key(
                    item_keys=[_p2_line_keys[line["id"]] for line in range_lines],
                    context_digest=_p2_ctx_digest,
                    prompt_version=_p2_prompt_version,
                    model=_p2_model_id,
                )

            def _p2_apply_chunk_context(updates: dict[str, Any]) -> None:
                nonlocal setting_out
                new_setting = str(updates.get("setting") or "").strip()
                if new_setting and not setting_out:
                    setting_out = new_setting
                for name, target in (
                    ("characters", known_characters),
                    ("address_matrix", known_address),
                    ("glossary", known_glossary),
                ):
                    added = updates.get(name)
                    if isinstance(added, dict):
                        for k, v in added.items():
                            if str(k).strip() and str(v).strip():
                                target[str(k).strip()] = str(v).strip()

            def _p2_store_translations(parsed: dict[int, str]) -> None:
                # exposed for the post-glossary-enforce re-store (bug12)
                self._p2_store_final = _p2_store_translations
                if _tcache is None or not parsed:
                    return
                try:
                    produced = self._produced_model_id()
                    route_info = self._last_route_info()
                    for seq, text in parsed.items():
                        line = _line_by_id.get(seq)
                        if line is not None:
                            _tcache.put(
                                self._pass2_line_key(line, _p2_ctx_digest, produced, genre, comic_format),
                                text, route=route_info,
                            )
                except Exception:
                    pass  # cache trouble never fails a translation

            if _tcache is not None:
                try:
                    _cache_allowed: set[str] = set()
                    for _d in (known_glossary, known_characters):
                        if isinstance(_d, dict):
                            for _k, _v in _d.items():
                                if str(_k or "").strip():
                                    _cache_allowed.add(str(_k).strip())
                                if str(_v or "").strip():
                                    _cache_allowed.add(str(_v).strip())
                    for line in script_lines:
                        seq = line["id"]
                        if seq in trans_by_id:
                            continue
                        hit = _tcache.get(_p2_line_keys[seq])
                        if hit is not None and not _translation_needs_repair(
                                hit["translation"],
                                str(line.get("src") or ""),
                                self.target_lang,
                                allowed_terms=_cache_allowed or None):
                            trans_by_id[seq] = hit["translation"]
                            route = hit.get("route")
                            if isinstance(route, dict) and route.get("model"):
                                pass2_route_by_id[seq] = route
                except Exception:
                    pass

            pass2_chunk_count = max(1, (len(script_lines) + PASS2_CHUNK_SIZE - 1) // PASS2_CHUNK_SIZE)
            if self.session_mode:
                self._emit_progress(
                    0,
                    pass2_chunk_count + 1,
                    f"Reader-First Pass 2: đang dịch {len(script_lines)} câu...",
                )
            else:
                self._emit_progress(
                    max(1, len(sheet_batches)),
                    max(2, len(sheet_batches) + 1),
                    f"Reader-First Pass 2: đang dịch {len(script_lines)} câu...",
                )
            self._pass2_cache_monitor = _StageCacheMonitor("pass2")
            self._pass2_state = {
                "frozen_system": "",
                "entries": [],
                "chunk_counter": 0,
                "epoch_locked_ctx": None,
                "overflow_reset": False,
                "compactions": 0,
            }
            for start in range(0, len(script_lines), PASS2_CHUNK_SIZE):
                range_lines = script_lines[start : start + PASS2_CHUNK_SIZE]
                chunk = [line for line in range_lines if line["id"] not in trans_by_id]
                if not chunk:
                    # Fully restored range (checkpoint and/or semantic
                    # cache): replay the context this range established in
                    # the run that produced it, when cached.
                    if _tcache is not None:
                        try:
                            cached_ctx = _tcache.get_chunk_context(
                                _p2_range_context_key(range_lines)
                            )
                            if cached_ctx:
                                _p2_apply_chunk_context(cached_ctx)
                        except Exception:
                            pass
                    continue
                _pre_setting = setting_out
                _pre_characters = dict(known_characters)
                _pre_address = dict(known_address)
                _pre_glossary = dict(known_glossary)
                try:
                    res, chunk_usages = self._translate_chunk_resilient(
                        chunk,
                        story_notes=story_notes,
                        existing_setting=setting_out or existing_setting,
                        known_characters=known_characters,
                        known_address=known_address,
                        known_glossary=known_glossary,
                        genre=genre,
                        comic_format=comic_format,
                    )
                    pass2_usage_records.extend(chunk_usages)
                    if str(res.get("setting") or "").strip() and not setting_out:
                        setting_out = str(res["setting"]).strip()
                    if isinstance(res.get("characters"), dict):
                        for k, v in res["characters"].items():
                            if str(k).strip() and str(v).strip():
                                known_characters[str(k).strip()] = str(v).strip()
                    if isinstance(res.get("address_matrix"), dict):
                        for k, v in res["address_matrix"].items():
                            if str(k).strip() and str(v).strip():
                                known_address[normalize_speaker_pair(k)] = str(v).strip()
                    if isinstance(res.get("glossary"), dict):
                        for k, v in res["glossary"].items():
                            if str(k).strip() and str(v).strip():
                                known_glossary[str(k).strip()] = str(v).strip()
                    chunk_ids = {line["id"] for line in chunk}
                    raw_parsed = _parse_translations(res)
                    parsed_trans = {k: v for k, v in raw_parsed.items() if k in chunk_ids}
                    dropped_ids = sorted(set(raw_parsed) - chunk_ids)
                    if dropped_ids:
                        logger.warning(
                            "Reader-First Pass 2 chunk ignored out-of-chunk ids={}",
                            dropped_ids[:10],
                        )
                    trans_by_id.update(parsed_trans)
                    route_info = self._last_route_info()
                    if route_info:
                        for seq in parsed_trans:
                            pass2_route_by_id[seq] = route_info
                    _p2_store_translations(parsed_trans)
                    if _tcache is not None:
                        try:
                            _tcache.put_chunk_context(
                                _p2_range_context_key(range_lines),
                                {
                                    "setting": setting_out if setting_out != _pre_setting else "",
                                    "characters": {
                                        k: v for k, v in known_characters.items()
                                        if _pre_characters.get(k) != v
                                    },
                                    "address_matrix": {
                                        k: v for k, v in known_address.items()
                                        if _pre_address.get(k) != v
                                    },
                                    "glossary": {
                                        k: v for k, v in known_glossary.items()
                                        if _pre_glossary.get(k) != v
                                    },
                                },
                            )
                        except Exception:
                            pass
                    # Persist after every chunk: a death mid-Pass-2 must
                    # not re-translate finished chunks on resume.
                    _persist_pass2()
                except Exception as exc:
                    errors.append(f"Reader-First Pass 2 chunk {start // PASS2_CHUNK_SIZE + 1}: {str(exc)[:180]}")

            # Rescue missing translations at shrinking chunk sizes down
            # to per-line calls. The old single bounded round at full
            # chunk size turned a transient provider 524 / model omission
            # into permanently untranslated dialogue (Genius ch1 18 lines,
            # ch3 5 lines); there is no round cap here, only smaller
            # chunks until every line has had a single-line attempt.
            for rescue_size in (PASS2_CHUNK_SIZE, 10, 3, 1):
                missed_lines = [line for line in script_lines if line["id"] not in trans_by_id]
                if not missed_lines:
                    break
                for rstart in range(0, len(missed_lines), rescue_size):
                    rchunk = missed_lines[rstart : rstart + rescue_size]
                    try:
                        rescue_res, rescue_usages = self._translate_chunk_resilient(
                            rchunk,
                            story_notes=story_notes,
                            existing_setting=setting_out or existing_setting,
                            known_characters=known_characters,
                            known_address=known_address,
                            known_glossary=known_glossary,
                            genre=genre,
                            comic_format=comic_format,
                        )
                        pass2_usage_records.extend(rescue_usages)
                        rchunk_ids = {line["id"] for line in rchunk}
                        raw_rescue = _parse_translations(rescue_res)
                        parsed_rescue = {k: v for k, v in raw_rescue.items() if k in rchunk_ids}
                        trans_by_id.update(parsed_rescue)
                        route_info = self._last_route_info()
                        if route_info:
                            for seq in parsed_rescue:
                                pass2_route_by_id[seq] = route_info
                        _p2_store_translations(parsed_rescue)
                        _persist_pass2()
                    except Exception as exc:
                        errors.append(f"Reader-First Pass 2 rescue size={rescue_size}: {str(exc)[:180]}")

            # Rescue exhaustion must surface: a line still untranslated
            # after per-line rescue is a named error (and therefore a
            # finish blocker), never a silently blank speech bubble.
            still_missing = [line["id"] for line in script_lines if line["id"] not in trans_by_id]
            if still_missing:
                errors.append(
                    "Reader-First Pass 2: "
                    f"{len(still_missing)} line(s) untranslated after rescue "
                    f"(seq {', '.join(str(seq) for seq in still_missing[:12])})"
                )

        speaker_map: dict[str, str] = {}
        _enforced_changed: dict[int, str] = {}
        for it in items:
            if it.seq in trans_by_id:
                # Deterministic glossary spelling (diacritics) over every
                # source: fresh, cached, restored, and glossary terms
                # learned later in the same chapter.
                _before_enforce = trans_by_id[it.seq]
                it.vi_text = enforce_glossary_diacritics(
                    _before_enforce, str(it.raw_text or ""), known_glossary)
                trans_by_id[it.seq] = it.vi_text
                if it.vi_text != _before_enforce:
                    _enforced_changed[it.seq] = it.vi_text
                it.vi_before_qa = it.vi_text
            if it.spk and it.spk != "?":
                speaker_map[str(it.seq)] = it.spk
        # Bug12: cache/checkpoint stored the PRE-enforce spelling; re-store
        # enforced text so a rerun replays the corrected glossary form
        # instead of re-serving (and re-fixing) the diacritic-dropped one.
        if _enforced_changed:
            _store_final = getattr(self, "_p2_store_final", None)
            if callable(_store_final):
                _store_final(_enforced_changed)
            _persist_final = getattr(self, "_p2_persist_final", None)
            if callable(_persist_final):
                try:
                    _persist_final()
                except Exception:
                    pass

        wall_s = round(time.time() - t_start, 2)
        prompt_cache = prompt_cache_report_from_stage_usages(
            {"pass1": pass1_usage_records, "pass2": pass2_usage_records}
        )
        pass1_batches = session_turn_count if self.session_mode else len(sheet_batches)
        logger.info(
            "Reader-First finished: items={} translated={}/{} {}={} wall={}s errors={}",
            len(items),
            len(trans_by_id),
            len(script_lines),
            "turns" if self.session_mode else "sheets",
            pass1_batches,
            wall_s,
            len(errors),
        )
        self._expire_state_after_success(errors)
        route_provenance: dict[str, dict[str, Any]] = {}
        for it in items:
            entry: dict[str, Any] = {}
            if it.seq in pass1_route_by_seq:
                entry["vision"] = pass1_route_by_seq[it.seq]
            if it.seq in pass2_route_by_id:
                entry["text"] = pass2_route_by_id[it.seq]
            if entry:
                route_provenance[str(it.seq)] = entry
        return WaterfallResult(
            setting=setting_out,
            director={
                "setting": setting_out,
                "characters": known_characters,
                "address_matrix": known_address,
                "glossary": known_glossary,
                "speaker_map": speaker_map,
            },
            peek_pages=[],
            items=items,
            applied_fixes={},
            dropped_by_page=dropped_map,
            stage_stats={
                "reader_first": {
                    "session_mode": self.session_mode,
                    "sheets": pass1_batches,
                    "script_lines": len(script_lines),
                    "translated": len(trans_by_id),
                    "wall_s": wall_s,
                    "pass1_items": len(items),
                    "pass1_read": sum(1 for it in items if it.seq in pass1_by_seq),
                    "pass1_recall": round(
                        sum(1 for it in items if it.seq in pass1_by_seq) / len(items), 4
                    ) if items else None,
                    "pass1_missing_after_rescue": sum(
                        1 for it in items
                        if it.seq not in pass1_by_seq and not is_verbatim_non_translatable(it.ocr_text)
                    ),
                    "pass2_translated": len(trans_by_id),
                    "pass2_missing_after_rescue": sum(
                        1 for line in script_lines if line["id"] not in trans_by_id
                    ),
                    "pass2_total": len(script_lines),
                    "routes": self.lane_router.snapshot(),
                    "pass1_route_lines": len(pass1_route_by_seq),
                    "pass2_route_lines": len(pass2_route_by_id),
                    "pass1_cache_mode": pass1_cache_monitor.mode,
                    "pass2_cache_mode": getattr(getattr(self, "_pass2_cache_monitor", None), "mode", "unknown"),
                    "pass1_compactions": pass1_compactions,
                    "pass2_compactions": int((getattr(self, "_pass2_state", None) or {}).get("compactions") or 0),
                    "code_1_flags": list(getattr(self, "_code_1_flags", [])),
                    "pass2_raw_chunks": list(getattr(self, "_pass2_raw_chunks", [])),
                }
            },
            prompt_cache=prompt_cache,
            errors=errors,
            route_provenance=route_provenance,
            blockers=list(errors),
            genre=str(genre or "").strip(),
        )

