"""Manifest I/O, locking, revisioning, and compatibility facade."""
from __future__ import annotations

import json
import marshal
import os
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from fastapi import HTTPException
from filelock import FileLock, Timeout

from app.config import OUTPUT_DIR, PROCESSED_DIR
from app.logging_config import logger
from app.mask_store import externalize_page_masks, prune_page_masks
from app.manifest_blockers import (  # noqa: F401
    RENDER_FIT_FAILURE_GUARDS,
    capture_processing_state,
    clear_render_fit_blockers,
    collect_render_fit_blockers,
    enforce_finish_gate,
    finish_blockers,
    is_processing_state_current,
    page_finish_blockers,
    record_render_fit_blockers,
    stale_clean_by_fingerprint,
)
from app.manifest_schema import (  # noqa: F401
    assign_stable_detector_box_ids,
    bump_page_revision,
    new_box_id,
    normalize_manifest_schema,
)
from app.manifest_transactions import (  # noqa: F401
    _STALE_TEMP_PATTERNS,
    PageArtifactTransaction,
    atomic_replace,
    cleanup_stale_temp_artifacts,
    publish_group_then_commit,
    publish_then_commit,
    recover_page_artifact_transactions,
)
from app.parameters import MANIFEST_LOCK_TIMEOUT_SECONDS, PAGE_LOCK_TIMEOUT_SECONDS
from app.security import validate_chapter_id, validate_managed_path



@contextmanager
def get_manifest_lock(chapter_id: str):
    lock_path = PROCESSED_DIR / chapter_id / "manifest.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(lock_path)
    try:
        with lock.acquire(timeout=MANIFEST_LOCK_TIMEOUT_SECONDS):
            yield
    except Timeout:
        raise RuntimeError(f"Manifest lock timeout for chapter {chapter_id}")


@contextmanager
def get_page_lock(chapter_id: str, page_index: int):
    lock_path = PROCESSED_DIR / chapter_id / f"page_{page_index:03d}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(lock_path)
    try:
        with lock.acquire(timeout=PAGE_LOCK_TIMEOUT_SECONDS):
            yield
    except Timeout:
        raise RuntimeError(f"Page lock timeout for chapter {chapter_id} page {page_index}")


def _load_valid_manifest_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if isinstance(data, dict) and isinstance(data.get("pages"), list):
        return data
    return None


def _checkpoint_is_newer_than_manifest(chapter_dir: Path, manifest_path: Path) -> bool:
    checkpoint_path = chapter_dir / "translations_checkpoint.json"
    if not checkpoint_path.is_file():
        return False
    try:
        manifest_mtime_ns = manifest_path.stat().st_mtime_ns
    except OSError:
        return True
    try:
        payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        saved_at_ns = int(payload.get("saved_at_ns") or 0)
    except (OSError, ValueError, TypeError, UnicodeDecodeError):
        saved_at_ns = 0
    if saved_at_ns <= 0:
        try:
            saved_at_ns = checkpoint_path.stat().st_mtime_ns
        except OSError:
            return False
    return saved_at_ns >= manifest_mtime_ns


def _apply_translations_checkpoint(manifest: dict, chapter_dir: Path) -> bool:
    """Merge a translations checkpoint (I-J1 write-failure fallback) into a
    recovered manifest so translations saved after the backup survive."""
    checkpoint_path = chapter_dir / "translations_checkpoint.json"
    if not checkpoint_path.is_file():
        return False
    try:
        payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return False
    if not isinstance(payload, dict) or payload.get("checkpoint_kind") != "translations":
        return False
    pages = manifest.get("pages") or []
    changed = False
    for entry in payload.get("pages") or []:
        if not isinstance(entry, dict):
            continue
        try:
            page_index = int(entry.get("page_index"))
        except (TypeError, ValueError):
            continue
        if not 0 <= page_index < len(pages) or not isinstance(pages[page_index], dict):
            continue
        objects = {
            str(obj.get("id")): obj
            for obj in pages[page_index].get("text_objects") or []
            if isinstance(obj, dict) and obj.get("id")
        }
        for saved in entry.get("text_objects") or []:
            if not isinstance(saved, dict) or not saved.get("id"):
                continue
            obj = objects.get(str(saved["id"]))
            if obj is None:
                continue
            for key in ("translation", "auto_translation"):
                if saved.get(key) is not None and obj.get(key) != saved.get(key):
                    obj[key] = saved[key]
                    changed = True
    return changed


_READONLY_MANIFEST_LOCK = threading.Lock()
_READONLY_MANIFEST_CACHE: dict[str, tuple[tuple[int, int], dict]] = {}
_READONLY_MANIFEST_CACHE_MAX = 8


def invalidate_manifest_cache(chapter_id: str | None = None) -> None:
    with _READONLY_MANIFEST_LOCK:
        if chapter_id is None:
            _READONLY_MANIFEST_CACHE.clear()
        else:
            _READONLY_MANIFEST_CACHE.pop(str(chapter_id), None)


def load_manifest_readonly(chapter_id: str) -> dict:
    """Return a stat-cached manifest dict for strictly read-only callers (image serving, probes).

    Callers MUST NOT mutate the returned dict or its nested lists/dicts.
    """
    validate_chapter_id(chapter_id)
    chapter_dir = PROCESSED_DIR / chapter_id
    manifest_path = chapter_dir / "manifest.json"
    try:
        st = manifest_path.stat()
        key = (st.st_mtime_ns, st.st_size)
    except OSError:
        return load_manifest_raw(chapter_id)
    if _checkpoint_is_newer_than_manifest(chapter_dir, manifest_path):
        return load_manifest_raw(chapter_id)
    with _READONLY_MANIFEST_LOCK:
        cached = _READONLY_MANIFEST_CACHE.get(chapter_id)
        if cached is not None and cached[0] == key:
            return cached[1]
    manifest = load_manifest_raw(chapter_id)
    try:
        st2 = manifest_path.stat()
        key2 = (st2.st_mtime_ns, st2.st_size)
    except OSError:
        return manifest
    with _READONLY_MANIFEST_LOCK:
        if len(_READONLY_MANIFEST_CACHE) >= _READONLY_MANIFEST_CACHE_MAX:
            _READONLY_MANIFEST_CACHE.pop(next(iter(_READONLY_MANIFEST_CACHE)), None)
        _READONLY_MANIFEST_CACHE[chapter_id] = (key2, manifest)
    return manifest


def load_manifest_raw(chapter_id: str) -> dict:
    validate_chapter_id(chapter_id)
    chapter_dir = PROCESSED_DIR / chapter_id
    manifest_path = chapter_dir / "manifest.json"
    backup_path = chapter_dir / "manifest.json.bak"
    if not manifest_path.exists():
        if backup_path.is_file():
            manifest = _load_valid_manifest_json(backup_path)
            if manifest is not None:
                logger.warning("Chapter {} manifest.json missing; recovered from manifest.json.bak", chapter_id)
                _apply_translations_checkpoint(manifest, chapter_dir)
                normalize_manifest_schema(manifest)
                return manifest
        raise HTTPException(404, f"Chapter {chapter_id} not found")
    manifest = _load_valid_manifest_json(manifest_path)
    already_normalized = False
    if manifest is None:
        manifest = _load_valid_manifest_json(backup_path) if backup_path.is_file() else None
        if manifest is None:
            raise HTTPException(500, f"Chapter {chapter_id} manifest is corrupted and has no valid backup")
        logger.warning("Chapter {} manifest.json corrupted; falling back to manifest.json.bak", chapter_id)
        _apply_translations_checkpoint(manifest, chapter_dir)
    elif _checkpoint_is_newer_than_manifest(chapter_dir, manifest_path):
        logger.warning("Chapter {} applying newer translations_checkpoint.json over manifest.json", chapter_id)
        _apply_translations_checkpoint(manifest, chapter_dir)
    else:
        try:
            st = manifest_path.stat()
            already_normalized = _LAST_WRITTEN_MANIFEST.get(str(manifest_path)) == (st.st_mtime_ns, st.st_size)
        except OSError:
            already_normalized = False
    if not already_normalized:
        normalize_manifest_schema(manifest)
    if not manifest.get("chapter_coverage_recorded"):
        try:
            report_dir = (OUTPUT_DIR / chapter_id).resolve()
            report_path = validate_managed_path(report_dir / "ai_mode_report.json", report_dir)
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report = None
        if isinstance(report, dict) and report.get("execution_mode") in ("waterfall", "chapter", "contact_sheet", "reader_first"):
            from app.editorial_gate import record_chapter_coverage
            record_chapter_coverage(manifest, report)
    return manifest


_MANIFEST_WRITE_RETRIES = 3

# (mtime_ns, size) of the manifest file this process last wrote, per path.
# Lets _write_manifest_file skip re-parsing a known-valid existing file.
_LAST_WRITTEN_MANIFEST: dict[str, tuple[int, int]] = {}
_MANIFEST_SPACE_ERRNOS = {28, 122}  # ENOSPC, EDQUOT

# Per-page serialized-fragment cache, keyed by manifest path, then by the
# page's marshal fingerprint. A fragment is reused only when the page's
# marshal bytes are identical to the bytes captured when the fragment was
# produced. Marshal encoding is type- and order-sensitive (1, 1.0 and True
# encode distinctly; key order is preserved), so identical fingerprints
# imply identical json.dumps output, while any content change — in-place
# edits, normalize rewrites, mask externalization, page insert/delete/
# reorder — changes the fingerprint and forces re-serialization. Stale
# fragments are therefore impossible by construction: the fingerprint is
# computed from the exact object being serialized, at serialization time,
# after normalize_manifest_schema and externalize_page_masks have run.
# Revision fields cannot serve as fingerprints: audited mutation paths
# (normalize, residue persists, coverage records, typography priors)
# mutate pages without bumping any revision.
_FRAGMENT_CACHE_MAX_CHAPTERS = 4
_FRAGMENT_CACHE: dict[str, dict[bytes, bytes]] = {}


def _page_json_fragment(
    page: dict,
    old_cache: dict[bytes, bytes],
    new_cache: dict[bytes, bytes],
) -> bytes:
    try:
        fingerprint = marshal.dumps(page)
    except (TypeError, ValueError):
        fingerprint = None
    if fingerprint is not None:
        fragment = old_cache.get(fingerprint)
        if fragment is not None:
            new_cache[fingerprint] = fragment
            return fragment
    fragment = json.dumps(
        page, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    if fingerprint is not None:
        new_cache[fingerprint] = fragment
    return fragment


def _manifest_json_bytes(
    manifest: dict, cache_key: str
) -> tuple[bytes, dict[bytes, bytes]]:
    """Serialize ``manifest`` byte-identically to compact ``json.dumps``,
    reusing cached per-page fragments whose fingerprints still match.

    Falls back to a plain full dump for shapes the fragment assembly
    does not model (non-string top-level keys, non-list ``pages``).
    """
    pages = manifest.get("pages")
    if not isinstance(pages, list) or not all(
        isinstance(key, str) for key in manifest
    ):
        return (
            json.dumps(
                manifest, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8"),
            {},
        )
    old_cache = _FRAGMENT_CACHE.get(cache_key, {})
    new_cache: dict[bytes, bytes] = {}
    fragments = [
        _page_json_fragment(page, old_cache, new_cache)
        if isinstance(page, dict)
        else json.dumps(
            page, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        for page in pages
    ]
    pages_json = b"[" + b",".join(fragments) + b"]"
    parts = []
    for key, value in manifest.items():
        key_json = json.dumps(key, ensure_ascii=False).encode("utf-8")
        if key == "pages":
            parts.append(key_json + b":" + pages_json)
        else:
            parts.append(
                key_json
                + b":"
                + json.dumps(
                    value, ensure_ascii=False, separators=(",", ":")
                ).encode("utf-8")
            )
    return b"{" + b",".join(parts) + b"}", new_cache


def _store_fragment_cache(cache_key: str, new_cache: dict[bytes, bytes]) -> None:
    _FRAGMENT_CACHE.pop(cache_key, None)
    _FRAGMENT_CACHE[cache_key] = new_cache
    while len(_FRAGMENT_CACHE) > _FRAGMENT_CACHE_MAX_CHAPTERS:
        _FRAGMENT_CACHE.pop(next(iter(_FRAGMENT_CACHE)))


def _translations_checkpoint_payload(manifest: dict) -> dict:
    """Compact translation-only checkpoint: the work that must survive a
    manifest write failure even when the full manifest cannot be written."""
    pages = []
    for page_index, page in enumerate(manifest.get("pages") or []):
        if not isinstance(page, dict):
            continue
        objects = []
        for obj in page.get("text_objects") or []:
            if not isinstance(obj, dict):
                continue
            objects.append({
                "id": obj.get("id"),
                "translation": obj.get("translation"),
                "auto_translation": obj.get("auto_translation"),
                "region": obj.get("region"),
                "source_boxes": obj.get("source_boxes"),
            })
        pages.append({
            "page_index": page_index,
            "clean_revision": page.get("clean_revision"),
            "render_revision": page.get("render_revision"),
            "text_objects": objects,
        })
    return {
        "chapter_id": manifest.get("chapter_id"),
        "checkpoint_kind": "translations",
        "saved_at_ns": time.time_ns(),
        "pages": pages,
    }


def _write_translations_checkpoint(processed_dir: Path, manifest: dict) -> Path | None:
    checkpoint_path = processed_dir / "translations_checkpoint.json"
    tmp_path = processed_dir / f"translations_checkpoint.json.{uuid.uuid4().hex[:10]}.tmp"
    try:
        with tmp_path.open("w", encoding="utf-8") as output:
            json.dump(
                _translations_checkpoint_payload(manifest),
                output,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            output.flush()
            os.fsync(output.fileno())
        atomic_replace(tmp_path, checkpoint_path)
        return checkpoint_path
    except OSError:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return None


def _write_manifest_file(
    processed_dir: Path,
    manifest: dict,
    *,
    tmp_path: Path,
    final_path: Path,
    backup_path: Path,
    backup_tmp: Path,
) -> None:
    """I-J1: bounded-retry manifest write with a space-failure fallback.

    The payload is serialized compact once (see below) and retried a
    bounded number of times on transient OSErrors; if every attempt
    fails (Errno 122 killed jobs mid-render with no retry) it preserves
    a separate translations checkpoint before re-raising so translated
    work is never lost with the manifest.
    """
    # Serialize once, before the retry loop: the manifest object does not
    # change between attempts, and per-page fragments whose marshal
    # fingerprints still match are reused instead of re-dumped. Always
    # compact: indent=2 inflates a chapter manifest ~7x (21.6MB vs 3.2MB
    # measured) and every reader parses JSON, so whitespace only costs
    # write/fsync/backup time and disk quota.
    payload, new_fragment_cache = _manifest_json_bytes(manifest, str(final_path))
    last_error: OSError | None = None
    for attempt in range(_MANIFEST_WRITE_RETRIES + 1):
        try:
            with tmp_path.open("wb") as output:
                output.write(payload)
                output.flush()
                os.fsync(output.fileno())
            if final_path.is_file():
                # Skip re-parsing the existing manifest when it is byte-for-
                # byte the file this process wrote last (mtime+size match):
                # it is valid by construction. Any external change falls
                # back to the full validation parse.
                stat = final_path.stat()
                known_valid = _LAST_WRITTEN_MANIFEST.get(str(final_path)) == (
                    stat.st_mtime_ns, stat.st_size)
                if known_valid or _load_valid_manifest_json(final_path) is not None:
                    # Rotate instead of copying: rename is O(1) and a crash
                    # between the two renames leaves manifest.json missing
                    # with a valid .bak, which load_manifest_raw recovers.
                    atomic_replace(final_path, backup_path)
            atomic_replace(tmp_path, final_path)
            _store_fragment_cache(str(final_path), new_fragment_cache)
            try:
                stat = final_path.stat()
                _LAST_WRITTEN_MANIFEST[str(final_path)] = (stat.st_mtime_ns, stat.st_size)
            except OSError:
                _LAST_WRITTEN_MANIFEST.pop(str(final_path), None)
            return
        except OSError as exc:
            last_error = exc
            if attempt >= _MANIFEST_WRITE_RETRIES:
                break
            time.sleep(0.05 * (attempt + 1))
    checkpoint = _write_translations_checkpoint(processed_dir, manifest)
    if checkpoint is not None:
        logger.warning(
            "Manifest write failed ({}); translations preserved in {}",
            last_error,
            checkpoint.name,
        )
    if last_error is not None:
        raise last_error
    raise OSError("Manifest write failed")


def save_manifest_raw(
    chapter_id: str,
    manifest: dict,
    *,
    dirty_page_indices: set[int] | list[int] | tuple[int, ...] | None = None,
) -> None:
    if not isinstance(manifest, dict) or not isinstance(manifest.get("pages"), list):
        raise ValueError("Manifest must be a dict containing a 'pages' list")
    normalize_manifest_schema(manifest)
    processed_dir = PROCESSED_DIR / chapter_id
    processed_dir.mkdir(parents=True, exist_ok=True)

    tmp_path = processed_dir / f"manifest.json.{uuid.uuid4().hex}.tmp"
    final_path = processed_dir / "manifest.json"
    backup_path = processed_dir / "manifest.json.bak"
    backup_tmp = processed_dir / f"manifest.json.bak.{uuid.uuid4().hex[:10]}.tmp"
    created_sidecars: set[Path] = set()
    pages = manifest.get("pages", [])
    dirty_set = set(dirty_page_indices) if dirty_page_indices is not None else None
    try:
        for page_index, page in enumerate(pages):
            if not isinstance(page, dict):
                continue
            if dirty_set is not None and page_index not in dirty_set:
                continue
            externalize_page_masks(
                processed_dir,
                page_index,
                page.get("boxes") or [],
                created_paths=created_sidecars,
            )

        _write_manifest_file(
            processed_dir,
            manifest,
            tmp_path=tmp_path,
            final_path=final_path,
            backup_path=backup_path,
            backup_tmp=backup_tmp,
        )
        invalidate_manifest_cache(chapter_id)
        try:
            (processed_dir / "translations_checkpoint.json").unlink(missing_ok=True)
        except OSError:
            pass
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            backup_tmp.unlink(missing_ok=True)
        except OSError:
            pass
        for sidecar in created_sidecars:
            try:
                if sidecar.is_file() and not sidecar.is_symlink():
                    sidecar.unlink()
            except OSError:
                pass
        raise

    for page_index, page in enumerate(pages):
        if dirty_set is not None and page_index not in dirty_set:
            continue
        if isinstance(page, dict):
            prune_page_masks(processed_dir, page_index, page.get("boxes") or [])


def urlify_manifest(manifest: dict) -> dict:
    # Copy only the levels mutated below (top dict, page dicts, box dicts).
    # A full deepcopy walks every bubble-mask row list (the bulk of a
    # chapter manifest) on every API poll; nested structures are shared
    # because callers only JSON-serialize the result.
    chapter_id = manifest["chapter_id"]
    pages = []
    for i, page in enumerate(manifest["pages"]):
        p = dict(page)
        p["original"] = f"/api/image/{chapter_id}/{i}/original"
        if p.get("clean"):
            p["clean"] = f"/api/image/{chapter_id}/{i}/clean"
        boxes = page.get("boxes")
        if boxes is not None:
            new_boxes = []
            for box in boxes:
                b = dict(box)
                b.pop("mask", None)
                b.pop("letters_mask", None)
                new_boxes.append(b)
            p["boxes"] = new_boxes
        pages.append(p)
    result = dict(manifest)
    result["pages"] = pages
    return result


def invalidate_page_render(manifest: dict, page_index: int) -> None:
    pages = manifest.get("pages", [])
    if 0 <= page_index < len(pages):
        pages[page_index]["rendered"] = False


def stamp_render_revision(page: dict) -> int:
    """I-J1: stamp a committed render against the clean it rendered.

    ``render_revision`` advances to at least the page's ``clean_revision``
    and ``rendered_clean_revision`` records exactly which clean generation
    the render consumed, so ``clean_revision > render_revision`` is a true
    staleness signal instead of a comparison of unrelated counters.
    """
    clean_revision = int(page.get("clean_revision") or 0)
    render_revision = max(int(page.get("render_revision") or 0) + 1, clean_revision)
    page["render_revision"] = render_revision
    page["rendered_clean_revision"] = clean_revision
    return render_revision



