from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path

from fastapi import HTTPException
from loguru import logger

from app.ai_mode.job_compat import _j
from app.ai_mode.job_utils import append_capped, detail
from app import series_memory
from app.config import OUTPUT_DIR
from app.manifest_utils import (
    get_manifest_lock,
    load_manifest_raw,
    save_manifest_raw,
)
from app.region_policy import geometry_in_preserve_regions, overlap_share


MAX_PAGE_RENDER_ATTEMPTS = 4


def _has_unrecorded_skipped(manifest: dict, page_index: int) -> bool:
    pages = manifest.get("pages") or []
    if not 0 <= page_index < len(pages) or not isinstance(pages[page_index], dict):
        return False
    page = pages[page_index]
    blocked_ids = {
        str(entry.get("object_id"))
        for entry in page.get("render_blockers") or []
        if isinstance(entry, dict) and entry.get("object_id")
    }
    return any(
        str(oid) not in blocked_ids
        for oid in page.get("render_skipped_objects") or []
    )


def _render_output_path(chapter_id: str, page_index: int) -> Path:
    try:
        from app.routers.image import _rendered_file_path
        return _rendered_file_path(chapter_id, page_index)
    except Exception:
        from app.config import OUTPUT_DIR as output_root
        return output_root / str(chapter_id) / f"page_{page_index:03d}.png"


def _render_entries_match(left: dict | None, right: dict | None) -> bool:
    if not isinstance(left, dict) or not isinstance(right, dict):
        return False
    return (
        {key: value for key, value in left.items() if key != "completed_at"}
        == {key: value for key, value in right.items() if key != "completed_at"}
    )


def _signature_context(manifest: dict):
    """Chapter-wide render-signature inputs, computed once per pass.

    Bare per-page signature probes recompute chapter size bands (O(P*Q))
    and the font-library revision for every page, making checkpoint /
    finish / export loops quadratic. Compute both once and thread them.
    Returns (size_bands, fonts_rev); either may be None on failure, in
    which case the signature code falls back to computing it per page.
    """
    bands = None
    frev = None
    try:
        from app.render.size_bands import chapter_size_bands
        bands = chapter_size_bands(manifest.get("pages") or [])
    except Exception:
        bands = None
    try:
        from app.render.font_catalog import font_library_revision
        frev = font_library_revision()
    except Exception:
        frev = None
    return bands, frev


def _page_needs_render(chapter_id: str, page_index: int, manifest: dict,
                       *, size_bands=None, precomputed_fonts_rev=None) -> bool:
    from app.routers.image import _current_rendered_path

    pages = manifest.get("pages") or []
    if not 0 <= page_index < len(pages):
        return False
    pg = pages[page_index]
    if pg.get("skipped"):
        return False
    if _current_rendered_path(chapter_id, page_index, manifest,
                              size_bands=size_bands,
                              precomputed_fonts_rev=precomputed_fonts_rev) is None:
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


class AIModeRenderingMixin:
    """Render stage, skipped-object restore loop, and finalization for AIModeRunner."""


    def _render_checkpoint_lock(self) -> threading.Lock:
        lock = getattr(self, "_render_checkpoint_lock_obj", None)
        if lock is None:
            lock = threading.Lock()
            self._render_checkpoint_lock_obj = lock
        return lock

    def _render_checkpoint_metrics_unlocked(self) -> dict:
        metrics = self.report.get("render_checkpoint")
        if not isinstance(metrics, dict):
            metrics = {}
            self.report["render_checkpoint"] = metrics
        for key in ("hits", "adopted", "misses", "saved"):
            metrics[key] = int(metrics.get(key) or 0)
        return metrics

    def _bump_render_checkpoint_metric(self, key: str, amount: int = 1) -> None:
        with self._render_checkpoint_lock():
            metrics = self._render_checkpoint_metrics_unlocked()
            metrics[key] = int(metrics.get(key) or 0) + int(amount)

    def _load_render_checkpoint_unlocked(self) -> dict:
        state = getattr(self, "_render_checkpoint_state", None)
        if isinstance(state, dict):
            return state
        chapter_id = str(self.job.chapter_id or "")
        pages: dict[str, dict] = {}
        if chapter_id:
            try:
                from app.ai_mode.checkpoint import load_render_state
                loaded = load_render_state(chapter_id)
            except Exception as exc:
                logger.warning(
                    "Render checkpoint load failed for chapter {}: {}; "
                    "resuming without checkpoint hits",
                    chapter_id, exc,
                )
                loaded = None
            if isinstance(loaded, dict):
                try:
                    version = int(loaded.get("version") or 0)
                except (TypeError, ValueError):
                    version = 0
                raw_pages = loaded.get("pages")
                if version == 1 and isinstance(raw_pages, dict):
                    pages = {str(k): dict(v) for k, v in raw_pages.items() if isinstance(v, dict)}
        state = {"version": 1, "chapter_id": chapter_id, "pages": pages}
        self._render_checkpoint_state = state
        return state

    def _load_render_checkpoint(self) -> dict:
        with self._render_checkpoint_lock():
            return self._load_render_checkpoint_unlocked()

    def _persist_render_checkpoint_unlocked(self) -> bool:
        chapter_id = str(self.job.chapter_id or "")
        state = getattr(self, "_render_checkpoint_state", None)
        if not chapter_id or not isinstance(state, dict):
            return False
        try:
            from app.ai_mode.checkpoint import save_render_state
            saved = save_render_state(chapter_id, state)
        except Exception as exc:
            logger.warning(
                "Render checkpoint persist failed for chapter {}: {}; "
                "checkpoint entry not recorded",
                chapter_id, exc,
            )
            return False
        if saved is None:
            logger.warning(
                "Render checkpoint persist for chapter {} returned no path; "
                "checkpoint entry not recorded",
                chapter_id,
            )
            return False
        return True

    # Checkpoint persistence is batched: each persist rewrites the
    # whole state file with fsyncs, so per-page persists cost O(P)
    # whole-file writes per render pass. Entries are verified hints
    # (signature + digest checked on hit), so losing the last few
    # unflushed entries to a crash only re-renders those pages.
    _RENDER_CHECKPOINT_FLUSH_EVERY = 8

    def _flush_render_checkpoint(self) -> bool:
        """Persist batched checkpoint changes.

        On failure the unflushed changes roll back to their pre-batch
        values, so a disk-full checkpoint store degrades observably
        (warning from the persist path) and never records a phantom
        hit that a restart would not see.
        """
        with self._render_checkpoint_lock():
            return self._flush_render_checkpoint_locked()

    def _note_render_checkpoint_dirty_unlocked(self, key: str, previous) -> bool:
        dirty = getattr(self, "_render_checkpoint_dirty_keys", None)
        if dirty is None:
            dirty = {}
            self._render_checkpoint_dirty_keys = dirty
        if key not in dirty:
            dirty[key] = previous
        if len(dirty) >= self._RENDER_CHECKPOINT_FLUSH_EVERY:
            return self._flush_render_checkpoint_locked()
        return True

    def _flush_render_checkpoint_locked(self) -> bool:
        dirty = getattr(self, "_render_checkpoint_dirty_keys", None)
        if not dirty:
            return True
        if self._persist_render_checkpoint_unlocked():
            dirty.clear()
            return True
        state = self._load_render_checkpoint_unlocked()
        pages = state.setdefault("pages", {})
        for key, previous in dirty.items():
            if previous is None:
                pages.pop(key, None)
            else:
                pages[key] = previous
        dirty.clear()
        return False

    def _store_render_checkpoint_entry(self, page_index: int, entry: dict | None) -> bool:
        if not isinstance(entry, dict):
            return False
        key = str(page_index)
        with self._render_checkpoint_lock():
            state = self._load_render_checkpoint_unlocked()
            pages = state.setdefault("pages", {})
            existing = pages.get(key)
            if _render_entries_match(existing, entry):
                return False
            pages[key] = entry
            if not self._note_render_checkpoint_dirty_unlocked(key, existing):
                return False
            metrics = self._render_checkpoint_metrics_unlocked()
            metrics["saved"] = int(metrics.get("saved") or 0) + 1
            return True

    def _drop_render_checkpoint_entry(self, page_index: int) -> bool:
        key = str(page_index)
        with self._render_checkpoint_lock():
            state = self._load_render_checkpoint_unlocked()
            pages = state.setdefault("pages", {})
            if key not in pages:
                return False
            existing = pages.pop(key)
            if not self._note_render_checkpoint_dirty_unlocked(key, existing):
                return False
            return True

    def _render_checkpoint_entry(self, manifest: dict, page_index: int, output_path,
                                 *, size_bands=None, precomputed_fonts_rev=None) -> dict | None:
        try:
            from app.render.identity import file_revision, render_input_signature
            from app.render.global_seam import content_digest

            pages = manifest.get("pages") or []
            if not 0 <= page_index < len(pages) or not isinstance(pages[page_index], dict):
                return None
            page = pages[page_index]
            path = Path(output_path)
            return {
                "input_signature": render_input_signature(
                    manifest, page_index,
                    size_bands=size_bands, precomputed_fonts_rev=precomputed_fonts_rev),
                "output_digest": content_digest(path),
                "output_revision": list(file_revision(path)),
                "render_revision": int(page.get("render_revision") or 0),
                "rendered_clean_revision": int(page.get("rendered_clean_revision") or 0),
                "completed_at": time.time(),
            }
        except Exception as exc:
            logger.warning(
                "Render checkpoint entry build failed for chapter {} page {}: {}",
                getattr(self.job, "chapter_id", ""), page_index, exc,
            )
            return None

    def _render_checkpoint_hit(
        self, manifest: dict, page_index: int, entry: dict | None, output_path,
        *, size_bands=None, precomputed_fonts_rev=None,
    ) -> bool:
        if not isinstance(entry, dict):
            return False
        path = Path(output_path)
        try:
            if not path.is_file():
                return False
            from app.render.identity import render_input_signature
            from app.render.global_seam import content_digest

            signature = render_input_signature(
                manifest, page_index,
                size_bands=size_bands, precomputed_fonts_rev=precomputed_fonts_rev)
            digest = content_digest(path)
        except Exception as exc:
            logger.warning(
                "Render checkpoint hit check failed for chapter {} page {}: {}; "
                "treating as a miss",
                getattr(self.job, "chapter_id", ""), page_index, exc,
            )
            return False
        if str(entry.get("input_signature") or "") != signature:
            return False
        if str(entry.get("output_digest") or "") != digest:
            return False
        pages = manifest.get("pages") or []
        if not 0 <= page_index < len(pages) or not isinstance(pages[page_index], dict):
            return False
        page = pages[page_index]
        try:
            if int(entry.get("render_revision") or 0) != int(page.get("render_revision") or 0):
                return False
        except (TypeError, ValueError):
            return False
        return not _has_unrecorded_skipped(manifest, page_index)

    def _restore_render_checkpoint_stamp(
        self, page_index: int, entry: dict, output_path
    ) -> bool:
        from app.render.identity import RENDER_IDENTITY_VERSION, file_revision

        chapter_id = str(self.job.chapter_id)
        try:
            output_revision = list(file_revision(Path(output_path)))

            def _persist() -> bool:
                with _j("get_manifest_lock", get_manifest_lock)(chapter_id):
                    manifest = _j("load_manifest_raw", load_manifest_raw)(chapter_id)
                    pages = manifest.get("pages") or []
                    if not 0 <= page_index < len(pages) or not isinstance(pages[page_index], dict):
                        return False
                    page = pages[page_index]
                    page["rendered"] = True
                    page["render_identity_version"] = RENDER_IDENTITY_VERSION
                    page["render_input_signature"] = str(entry.get("input_signature") or "")
                    page["render_output_revision"] = output_revision
                    _j("save_manifest_raw", save_manifest_raw)(chapter_id, manifest)
                    return True

            if not _persist():
                logger.warning(
                    "Render checkpoint stamp skipped for chapter {} page {}: "
                    "page missing from manifest; not counted as a hit",
                    chapter_id, page_index,
                )
                return False
            return True
        except HTTPException as exc:
            # A missing manifest means the stamp was never written; the
            # page must not count as a checkpoint hit (mirrors the
            # render-total semantics: 404 = no stamp, no hit).
            logger.warning(
                "Render checkpoint stamp failed for chapter {} page {}: "
                "manifest unavailable (HTTP {}); not counted as a hit",
                chapter_id, page_index, exc.status_code,
            )
            return False
        except Exception as exc:
            logger.warning(
                "Render checkpoint stamp failed for chapter {} page {}: {}; "
                "not counted as a hit",
                chapter_id, page_index, exc,
            )
            return False

    def _apply_render_stamp_to_snapshot(
        self, manifest: dict, page_index: int, entry: dict, output_path
    ) -> None:
        try:
            from app.render.identity import RENDER_IDENTITY_VERSION, file_revision

            pages = manifest.get("pages") or []
            if not 0 <= page_index < len(pages) or not isinstance(pages[page_index], dict):
                return
            page = pages[page_index]
            page["rendered"] = True
            page["render_identity_version"] = RENDER_IDENTITY_VERSION
            page["render_input_signature"] = str(entry.get("input_signature") or "")
            page["render_output_revision"] = list(file_revision(Path(output_path)))
        except Exception as exc:
            logger.warning(
                "Render checkpoint snapshot stamp failed for chapter {} page {}: {}",
                getattr(self.job, "chapter_id", ""), page_index, exc,
            )

    def _prepare_render_checkpoint(self, indices: list[int], manifest: dict | None = None) -> None:
        from app.routers.image import _current_rendered_path

        chapter_id = str(self.job.chapter_id or "")
        if not chapter_id:
            return
        if not isinstance(manifest, dict):
            try:
                manifest = self._manifest()
            except Exception as exc:
                logger.warning(
                    "Render checkpoint prepare skipped for chapter {}: "
                    "manifest load failed: {}",
                    chapter_id, exc,
                )
                return
        state = self._load_render_checkpoint()
        entries = {str(k): v for k, v in (state.get("pages") or {}).items()}
        _bands, _frev = _signature_context(manifest)
        for page_index in indices:
            try:
                output_path = _render_output_path(chapter_id, page_index)
            except Exception as exc:
                logger.warning(
                    "Render checkpoint prepare failed for chapter {} page {}: "
                    "output path resolution failed: {}",
                    chapter_id, page_index, exc,
                )
                output_path = None
            entry = entries.get(str(page_index))
            if output_path is not None and self._render_checkpoint_hit(
                    manifest, page_index, entry, output_path,
                    size_bands=_bands, precomputed_fonts_rev=_frev):
                if self._restore_render_checkpoint_stamp(page_index, entry, output_path):
                    self._apply_render_stamp_to_snapshot(manifest, page_index, entry, output_path)
                    self._bump_render_checkpoint_metric("hits")
                    continue
            current = None
            if output_path is not None:
                try:
                    current = _current_rendered_path(
                        chapter_id, page_index, manifest,
                        size_bands=_bands, precomputed_fonts_rev=_frev)
                except Exception as exc:
                    logger.warning(
                        "Render checkpoint prepare failed for chapter {} page {}: "
                        "current-render probe failed: {}",
                        chapter_id, page_index, exc,
                    )
                    current = None
            if current is not None and not _has_unrecorded_skipped(manifest, page_index):
                adopt_path = current if isinstance(current, Path) else output_path
                adopted_entry = (
                    self._render_checkpoint_entry(
                        manifest, page_index, adopt_path,
                        size_bands=_bands, precomputed_fonts_rev=_frev)
                    if adopt_path is not None else None
                )
                if adopted_entry is not None and self._store_render_checkpoint_entry(page_index, adopted_entry):
                    self._bump_render_checkpoint_metric("adopted")
                continue
            self._bump_render_checkpoint_metric("misses")
        self._flush_render_checkpoint()

    def _checkpoint_current_pages(self, indices: list[int]) -> None:
        from app.routers.image import _current_rendered_path

        chapter_id = str(self.job.chapter_id or "")
        if not chapter_id:
            return
        try:
            manifest = self._manifest()
        except Exception as exc:
            logger.warning(
                "Render checkpoint save skipped for chapter {}: "
                "manifest load failed: {}",
                chapter_id, exc,
            )
            return
        if not isinstance(manifest, dict):
            return
        _bands, _frev = _signature_context(manifest)
        for page_index in indices:
            try:
                if _current_rendered_path(
                        chapter_id, page_index, manifest,
                        size_bands=_bands, precomputed_fonts_rev=_frev) is None:
                    continue
            except Exception as exc:
                logger.warning(
                    "Render checkpoint save skipped for chapter {} page {}: "
                    "current-render probe failed: {}",
                    chapter_id, page_index, exc,
                )
                continue
            if _has_unrecorded_skipped(manifest, page_index):
                continue
            try:
                output_path = _render_output_path(chapter_id, page_index)
            except Exception as exc:
                logger.warning(
                    "Render checkpoint save skipped for chapter {} page {}: "
                    "output path resolution failed: {}",
                    chapter_id, page_index, exc,
                )
                continue
            entry = self._render_checkpoint_entry(
                manifest, page_index, output_path,
                size_bands=_bands, precomputed_fonts_rev=_frev)
            if entry is not None:
                self._store_render_checkpoint_entry(page_index, entry)
        self._flush_render_checkpoint()

    def _refresh_render_checkpoint(self) -> None:
        from app.routers.image import _current_rendered_path

        chapter_id = str(self.job.chapter_id or "")
        if not chapter_id:
            return
        try:
            manifest = self._manifest()
        except Exception as exc:
            logger.warning(
                "Render checkpoint refresh skipped for chapter {}: "
                "manifest load failed: {}",
                chapter_id, exc,
            )
            return
        if not isinstance(manifest, dict):
            return
        pages = manifest.get("pages") or []
        _bands, _frev = _signature_context(manifest)
        for page_index, page in enumerate(pages):
            if not isinstance(page, dict):
                continue
            if page.get("skipped"):
                # A skipped page renders nothing; a checkpoint entry stored
                # before the skip is stale state, drop it (P3-12).
                self._drop_render_checkpoint_entry(page_index)
                continue
            try:
                current = _current_rendered_path(
                    chapter_id, page_index, manifest,
                    size_bands=_bands, precomputed_fonts_rev=_frev)
            except Exception as exc:
                logger.warning(
                    "Render checkpoint refresh failed for chapter {} page {}: "
                    "current-render probe failed: {}",
                    chapter_id, page_index, exc,
                )
                current = None
            if current is not None and not _has_unrecorded_skipped(manifest, page_index):
                try:
                    output_path = _render_output_path(chapter_id, page_index)
                except Exception as exc:
                    logger.warning(
                        "Render checkpoint refresh skipped for chapter {} page {}: "
                        "output path resolution failed: {}",
                        chapter_id, page_index, exc,
                    )
                    continue
                entry = self._render_checkpoint_entry(
                    manifest, page_index, output_path,
                    size_bands=_bands, precomputed_fonts_rev=_frev)
                if entry is not None:
                    self._store_render_checkpoint_entry(page_index, entry)
            else:
                self._drop_render_checkpoint_entry(page_index)
        self._flush_render_checkpoint()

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

        async def _run_group(rep_index: int, members: list[int]) -> None:
            nonlocal done
            try:
                async with gate:
                    self._check_cancel()
                    manifest = self._manifest()
                    _b, _f = _signature_context(manifest)
                    if any(_page_needs_render(chapter_id, m, manifest,
                                               size_bands=_b, precomputed_fonts_rev=_f)
                           for m in members):
                        await self._render_one(rep_index)
                    # Catch any individual member that still needs rendering (e.g. skipped-object or overset restore)
                    if len(members) > 1:
                        manifest_after = self._manifest()
                        _b2, _f2 = _signature_context(manifest_after)
                        for m in members:
                            if m == rep_index:
                                continue
                            self._check_cancel()
                            attempts = getattr(self, "_render_attempts", {})
                            if int(attempts.get(m, 0)) >= MAX_PAGE_RENDER_ATTEMPTS:
                                continue
                            if _page_needs_render(chapter_id, m, manifest_after,
                                                   size_bands=_b2, precomputed_fonts_rev=_f2):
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
        await self._run_postprocess_repair()
        await asyncio.to_thread(self._refresh_render_checkpoint)
        refreshed_total = self._active_page_total()
        final_total = total if refreshed_total is None else refreshed_total
        self._progress(final_total, final_total)

    def _recover_uncleaned_translated_regions(self, page_index: int) -> None:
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
        rescue_mask = np.zeros((h, w), dtype=np.uint8)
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
            bm_bbox = bm.get("bbox") if isinstance(bm, dict) and bm.get("kind") == "bubble" else None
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

        if int(np.count_nonzero(rescue_mask > 0)) < 24:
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

            lock_fn = _mu.get_manifest_lock if _mu.get_manifest_lock is not get_manifest_lock else _j("get_manifest_lock", get_manifest_lock)
            load_fn = _mu.load_manifest_raw if _mu.load_manifest_raw is not load_manifest_raw else _j("load_manifest_raw", load_manifest_raw)
            save_fn = _mu.save_manifest_raw if _mu.save_manifest_raw is not save_manifest_raw else _j("save_manifest_raw", save_manifest_raw)
            with lock_fn(chapter_id):
                cur = load_fn(chapter_id)
                cur_page = (cur.get("pages") or [])[page_index]
                cur_clean = read_image(clean_path)
                if cur_clean is not None and cur_clean.shape == raw_im.shape:
                    verify_cleanup(cur_page, raw_im, cur_clean, cur_page.get("preserve_regions") or [])
                cur_page["rescue_attempted"] = True
                cur_page["rescue_clean_digest"] = after_digest
                save_fn(chapter_id, cur)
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
        # A manifest that disappears between page rendering and the
        # repair audit (or mid-audit setup) must degrade to the
        # manifest_missing skip, never crash the render stage.
        flagged_count = 0
        try:
            manifest = self._manifest()
            _translatable = 0
            _translated = 0
            for _page in manifest.get("pages") or []:
                for _o in _page.get("text_objects") or []:
                    if not isinstance(_o, dict) or _o.get("joined_into") or _o.get("overlap_dropped"):
                        continue
                    if str(_o.get("vision_kind") or "").strip().lower() in {"sfx", "uploader_ad", "title", "skip"}:
                        continue
                    if str(_o.get("editorial_disposition") or "").strip().lower() in {"duplicate", "non_story", "noise", "preserve"}:
                        continue
                    if not str(_o.get("translation_input_text") or _o.get("source_read") or _o.get("ocr_text") or "").strip():
                        continue
                    _translatable += 1
                    if str(_o.get("translation") or "").strip():
                        _translated += 1
            if _translatable and _translated < 0.95 * _translatable:
                pct = round(100.0 * _translated / _translatable, 1)
                self.report["postprocess_tools"] = _skip_report(
                    f"pass2_incomplete:{_translated}/{_translatable} ({pct}% < 95%)", 0)
                return
            if _translatable and _translated < _translatable:
                _missing_ids: list[str] = []
                for _pg in (manifest.get("pages") or []):
                    for _o in (_pg.get("text_objects") or []):
                        if not isinstance(_o, dict) or _o.get("deleted") or _o.get("preserve_original"):
                            continue
                        if str(_o.get("vision_kind") or "").strip().lower() in {"sfx", "uploader_ad", "title", "skip"}:
                            continue
                        if str(_o.get("editorial_disposition") or "").strip().lower() in {"duplicate", "non_story", "noise", "preserve"}:
                            continue
                        if not str(_o.get("translation_input_text") or _o.get("source_read") or _o.get("ocr_text") or "").strip():
                            continue
                        if not str(_o.get("translation") or "").strip():
                            _o["needs_review"] = True
                            _o.setdefault("review_reason", "missing_translation")
                            if _o.get("id"):
                                _missing_ids.append(str(_o["id"]))
                if _missing_ids:
                    self.report["pass2_missing_translations"] = _missing_ids
            flagged = _flagged_repair_pages(manifest, include_unflagged=True)
            flagged_count = len(flagged)
            if not flagged:
                self.report["postprocess_tools"] = _skip_report("no_flagged_pages", 0)
                return
            ledger = getattr(self.job, "request_ledger", None)
            enforce_budget = bool(((getattr(ledger, "_limits", None) or {})).get("enforce_budget", True))
            remaining = self._remaining_budget()
            if remaining is not None and remaining < 0.005:
                if enforce_budget:
                    self.report["postprocess_tools"] = _skip_report("budget_exhausted", len(flagged))
                    return
                self.report["chapter_budget_exceeded"] = True
            if ledger is not None and not ledger.can_send("recovery"):
                self.report["postprocess_tools"] = _skip_report("ledger_denied", len(flagged))
                return
            def _refresh_render_total() -> None:
                # Repair restore rounds can change the active page set; the
                # render stage total must track it on every exit path so
                # finish_blockers never records against a stale count.
                render_stage = (self.job.stages or {}).get("render")
                if isinstance(render_stage, dict):
                    refreshed_total = self._active_page_total()
                    if refreshed_total is not None:
                        render_stage["total"] = refreshed_total

            active_total = len(self._active_pages())
            self._progress(active_total, active_total, f"Rà soát hậu xử lý ({len(flagged)} lát)")
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
            self.report["postprocess_tools"] = _skip_report("manifest_missing", flagged_count)
            return
        # No artificial page cap: the ledger/budget gates bound spend,
        # and the repair checkpoint advances across runs. A small cap
        # here left most flagged pages unaudited (stress-4: 6 of 181).
        max_pages = max(1, len(flagged))
        try:
            stats = await asyncio.to_thread(
                run_postprocess_repair_for_pages,
                self.job.chapter_id,
                self.provider,
                self.settings.model,
                self.api_key,
                flagged,
                ledger=ledger,
                max_pages=max_pages,
                cancel_check=lambda: bool(self.job.cancel_requested),
                lane_router=getattr(self, "lane_router", None),
                progress_cb=lambda _done, _total, detail: self._progress(active_total, active_total, detail),
            )
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
            # Postprocess repair is an optional audit layered on the render
            # stage; a missing on-disk manifest must not lose the stage's
            # I-R3 blocker recording (mirrors _persist_blockers tolerance).
            self.report["postprocess_tools"] = _skip_report("manifest_missing", len(flagged))
            _refresh_render_total()
            return
        self.report["postprocess_tools"] = stats
        _refresh_render_total()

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
            await record_fit_blockers(failed_ids, (result or {}).get("layout_issue_types"))
        await asyncio.to_thread(self._checkpoint_current_pages, [page_index])

    async def finish(self) -> None:
        from app.editorial_gate import record_chapter_coverage
        from app.manifest_utils import enforce_finish_gate, finish_blockers
        from app.routers.export import _preflight_copy, _render_request_from_page
        from app.routers.image import _current_rendered_path
        from app.routers.render_commit import layout_conflict_reviews, render_page

        chapter_id = self.job.chapter_id

        # I-J1: finish is forbidden while any page is stale
        # (clean_revision > render_revision / rendered=false / stale signature)
        # or carries a fit blocker. Stale pages get one re-render round.
        def _rerender_stale(page_index: int) -> None:
            manifest = _j("load_manifest_raw", load_manifest_raw)(chapter_id)
            page = manifest["pages"][page_index]
            render_page(_render_request_from_page(chapter_id, page_index, page))

        def _rendered_current_in(cur_manifest: dict):
            _b, _f = _signature_context(cur_manifest)
            return lambda pi, _p, _m=cur_manifest, _b=_b, _f=_f: _current_rendered_path(
                chapter_id, pi, _m, size_bands=_b, precomputed_fonts_rev=_f) is not None

        def _run_finish_gate_and_save() -> tuple[dict, list[dict]]:
            manifest_cur = self._manifest()
            enforce_finish_gate(
                manifest_cur,
                rerender=_rerender_stale,
                rendered_current=_rendered_current_in(manifest_cur),
            )
            manifest_cur = self._manifest()
            render_stage = (self.job.stages or {}).get("render") or {}
            stage_total = int(render_stage.get("total") or 0) or None
            blockers = finish_blockers(
                manifest_cur,
                expected_page_count=stage_total,
                rendered_current=_rendered_current_in(manifest_cur),
            )
            self.report["finish_blockers"] = blockers
            self.report["finish_blocked"] = bool(blockers)
            fit_blockers = [b for b in blockers if b.get("kind") == "render_fit"]
            if fit_blockers and not self.report.get("render_fit_blockers"):
                self.report["render_fit_blockers"] = len(fit_blockers)
            with _j("get_manifest_lock", get_manifest_lock)(chapter_id):
                latest_manifest = _j("load_manifest_raw", load_manifest_raw)(chapter_id)
                if blockers:
                    latest_manifest["finish_blockers"] = blockers
                latest_manifest["workflow"] = {"stage": "review", "page_index": 0}
                record_chapter_coverage(latest_manifest, self.report)
                _j("save_manifest_raw", save_manifest_raw)(chapter_id, latest_manifest)
            return latest_manifest, layout_conflict_reviews(latest_manifest)

        manifest, layout_reviews = await asyncio.to_thread(_run_finish_gate_and_save)
        self.report["render_layout_blockers"] = len(layout_reviews)
        for review in layout_reviews:
            self._append_page_capped(self.report["review_list"], review)

        def _finalize_reports_and_memory() -> None:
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
            self.job.request_ledger.close_chapter()
            self.report["request_ledger"] = self.job.request_ledger.snapshot()
            # Final cache measurement: recompute from the closed ledger so
            # postprocess attempts (which ran after chapter_flow) count.
            from app.translation.prompt_cache import merge_prompt_cache_with_ledger

            self.report["prompt_cache"] = merge_prompt_cache_with_ledger(
                self.report.get("prompt_cache"), self.report["request_ledger"]
            )
            key = series_memory.series_key(self.settings.url)
            # A chapter that failed the editorial preflight must not teach the series:
            # its translations can be blank, dropped or still unresolved, and memory
            # learned from an unapproved chapter propagates to every later chapter.
            if (self.report.get("editorial_blockers") or self.report.get("finish_blockers") or layout_reviews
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
            from app.ai_mode.postprocess_tools import prune_agent_crops

            # Temp crops only: the shared content-addressed compare cache
            # and semantic translation cache live under the cache dir and
            # must survive job completion for reruns (P2-9/10).
            prune_agent_crops(chapter_id, keep_latest=0)

        await asyncio.to_thread(_finalize_reports_and_memory)
        self._progress(1, 1, "Xong")
