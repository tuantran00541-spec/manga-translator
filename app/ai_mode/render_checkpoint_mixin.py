"""Render checkpoint persistence and replay mixin for AI Mode jobs."""
from __future__ import annotations

import threading
import time
from pathlib import Path

from fastapi import HTTPException
from loguru import logger

from app.ai_mode.job_compat import _j
from app.config import OUTPUT_DIR
from app.manifest_utils import (
    get_manifest_lock,
    load_manifest_raw,
    save_manifest_raw,
)
from app.render.identity import _signature_context, _signature_context_full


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
        return OUTPUT_DIR / str(chapter_id) / f"page_{page_index:03d}.png"


def _render_entries_match(left: dict | None, right: dict | None) -> bool:
    if not isinstance(left, dict) or not isinstance(right, dict):
        return False
    return (
        {key: value for key, value in left.items() if key != "completed_at"}
        == {key: value for key, value in right.items() if key != "completed_at"}
    )


class RenderCheckpointMixin:
    """Tracks rendered page signatures and restores clean outputs on resume."""

    _RENDER_CHECKPOINT_FLUSH_EVERY = 8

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
                                 *, size_bands=None, precomputed_fonts_rev=None,
                                 precomputed_group_key: str | None = None) -> dict | None:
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
                    size_bands=size_bands, precomputed_fonts_rev=precomputed_fonts_rev,
                    precomputed_group_key=precomputed_group_key),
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
        precomputed_group_key: str | None = None,
    ) -> bool:
        if not isinstance(entry, dict):
            return False
        path = Path(output_path)
        try:
            if not path.is_file():
                return False
            from app.render.identity import render_input_signature
            from app.render.global_seam import content_digest

            digest = content_digest(path)
            if str(entry.get("output_digest") or "") != digest:
                return False
            signature = render_input_signature(
                manifest, page_index,
                size_bands=size_bands, precomputed_fonts_rev=precomputed_fonts_rev,
                precomputed_group_key=precomputed_group_key)
        except Exception as exc:
            logger.warning(
                "Render checkpoint hit check failed for chapter {} page {}: {}; "
                "treating as a miss",
                getattr(self.job, "chapter_id", ""), page_index, exc,
            )
            return False
        if str(entry.get("input_signature") or "") != signature:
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
                    _j("save_manifest_raw", save_manifest_raw)(chapter_id, manifest, dirty_page_indices=())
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
        # Fast-exit on fresh chapters (Item 2): if no checkpoint entries and no rendered
        # PNG exists on disk yet, record misses without computing group_keys/signatures.
        out_dir = _j("OUTPUT_DIR", OUTPUT_DIR) / chapter_id
        if not entries and (not out_dir.is_dir() or not any(out_dir.glob("page_*.png"))):
            for _ in indices:
                self._bump_render_checkpoint_metric("misses")
            return
        _bands, _frev, _gkeys = _signature_context_full(manifest)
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
            if output_path is None or not Path(output_path).is_file():
                self._bump_render_checkpoint_metric("misses")
                continue
            entry = entries.get(str(page_index))
            gkey = _gkeys.get(page_index)
            if self._render_checkpoint_hit(
                    manifest, page_index, entry, output_path,
                    size_bands=_bands, precomputed_fonts_rev=_frev,
                    precomputed_group_key=gkey):
                if self._restore_render_checkpoint_stamp(page_index, entry, output_path):
                    self._apply_render_stamp_to_snapshot(manifest, page_index, entry, output_path)
                    self._bump_render_checkpoint_metric("hits")
                    continue
            current = None
            try:
                current = _current_rendered_path(
                    chapter_id, page_index, manifest,
                    size_bands=_bands, precomputed_fonts_rev=_frev,
                    precomputed_group_key=gkey)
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
                        size_bands=_bands, precomputed_fonts_rev=_frev,
                        precomputed_group_key=gkey)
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
        _bands, _frev, _gkeys = _signature_context_full(manifest)
        for page_index in indices:
            gkey = _gkeys.get(page_index)
            try:
                if _current_rendered_path(
                        chapter_id, page_index, manifest,
                        size_bands=_bands, precomputed_fonts_rev=_frev,
                        precomputed_group_key=gkey) is None:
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
                size_bands=_bands, precomputed_fonts_rev=_frev,
                precomputed_group_key=gkey)
            if entry is not None:
                self._store_render_checkpoint_entry(page_index, entry)
        self._flush_render_checkpoint()


    def _refresh_render_checkpoint(self, changed_indices: set[int] | list[int] | None = None) -> None:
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
        changed_set = set(changed_indices) if changed_indices is not None else None
        # Drop skipped pages unconditionally, but only re-probe signatures for
        # changed indices (or all pages when changed_indices is None).
        to_probe: list[int] = []
        for page_index, page in enumerate(pages):
            if not isinstance(page, dict):
                continue
            if page.get("skipped"):
                self._drop_render_checkpoint_entry(page_index)
                continue
            if changed_set is None or page_index in changed_set:
                to_probe.append(page_index)
        if not to_probe:
            self._flush_render_checkpoint()
            return
        _bands, _frev, _gkeys = _signature_context_full(manifest)
        for page_index in to_probe:
            gkey = _gkeys.get(page_index)
            try:
                current = _current_rendered_path(
                    chapter_id, page_index, manifest,
                    size_bands=_bands, precomputed_fonts_rev=_frev,
                    precomputed_group_key=gkey)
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
                    size_bands=_bands, precomputed_fonts_rev=_frev,
                    precomputed_group_key=gkey)
                if entry is not None:
                    self._store_render_checkpoint_entry(page_index, entry)
            else:
                self._drop_render_checkpoint_entry(page_index)
        self._flush_render_checkpoint()

