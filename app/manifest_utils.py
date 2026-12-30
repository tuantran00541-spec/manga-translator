import copy
import hashlib
import json
import marshal
import os
import shutil
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from fastapi import HTTPException
from PIL import Image
from filelock import FileLock, Timeout

from app.config import OUTPUT_DIR, PROCESSED_DIR
from app.inpaint.mask_geometry import reconcile_detector_geometry_override
from app.logging_config import logger
from app.mask_store import externalize_page_masks, prune_page_masks
from app.ocr.identity import (
    OCR_CACHE_FIELDS,
    clear_ocr_cache,
    geometry_signature,
    ocr_crop_signature,
)
from app.parameters import (
    DETECTOR_STABLE_ID_IOU_MIN,
    MANIFEST_LOCK_TIMEOUT_SECONDS,
    PAGE_LOCK_TIMEOUT_SECONDS,
    STALE_TEMP_MAX_AGE_SECONDS,
)
from app.security import validate_chapter_id, validate_managed_path

MANIFEST_SCHEMA_VERSION = 4

_STALE_TEMP_PATTERNS = (
    "manifest.json.*.tmp",
    "clean_*.tmp.png",
    "auto_clean_*.tmp.png",
    "manual_mask_*.tmp.png",
    "manual_lama_mask_*.tmp.png",
    "page_*.rendering.*.tmp",
    "masks/**/*.tmp.png",
    "masks/*.tmp.masks",
    ".page-*.artifact-txn.json.*.tmp",
    ".*.rollback",
    ".*.publish-rollback",  # actual publish_then_commit backup suffix (bug11)
)

_ARTIFACT_TRANSACTION_PATTERN = ".page-*.artifact-txn.json"


def atomic_replace(src: Path | str, dst: Path | str, max_retries: int = 8, delay: float = 0.05) -> None:
    if max_retries < 1:
        raise ValueError("max_retries must be >= 1")
    if delay < 0:
        raise ValueError("delay must be >= 0")
    src_path, dst_path = Path(src), Path(dst)
    last_error = None
    for attempt in range(max_retries):
        try:
            os.replace(src_path, dst_path)
            return
        except PermissionError as exc:
            last_error = exc
            if attempt + 1 < max_retries and delay:
                time.sleep(delay)
    raise last_error


def _copy_rollback_snapshot(src: Path, dst: Path) -> None:
    try:
        with src.open("rb") as source, dst.open("xb") as backup:
            shutil.copyfileobj(source, backup, length=1024 * 1024)
            backup.flush()
            os.fsync(backup.fileno())
        try:
            shutil.copystat(src, dst, follow_symlinks=False)
        except OSError:
            pass
    except Exception:
        dst.unlink(missing_ok=True)
        raise


def publish_then_commit(src: Path | str, dst: Path | str, commit_callback) -> None:
    src_path, dst_path = Path(src), Path(dst)
    rollback = None
    if dst_path.is_symlink():
        raise ValueError(f"Refusing symlink publication target: {dst_path}")
    if dst_path.is_file():
        rollback = dst_path.with_name(f".{dst_path.name}.{uuid.uuid4().hex}.publish-rollback")
        _copy_rollback_snapshot(dst_path, rollback)
    published = committed = restored = False
    try:
        atomic_replace(src_path, dst_path)
        published = True
        commit_callback()
        committed = True
    except Exception:
        if published:
            if rollback is not None and rollback.is_file():
                atomic_replace(rollback, dst_path)
                restored = True
            else:
                dst_path.unlink(missing_ok=True)
                restored = True
        raise
    finally:
        # Always reclaim the backup except when a restore failed and the
        # backup is the only copy of the original (stale-temp cleanup can
        # reclaim it later via the .publish-rollback pattern). Previously
        # a failure before publication leaked the backup forever.
        if rollback is not None and (committed or restored or not published):
            rollback.unlink(missing_ok=True)


def publish_group_then_commit(pairs: list[tuple[Path, Path]], commit_callback) -> None:
    """Publish a source-page generation; rollback every replaced file on failure.

    The caller holds the manifest lock, stages all PNGs before entering, and
    commits all artifact identities in one atomic manifest save. A hard crash
    before the manifest save cannot make a partial generation current because
    output revisions are checked against the old manifest.
    """
    backups: dict[Path, Path | None] = {}
    published: list[Path] = []
    committed = False
    try:
        for src, dst in pairs:
            if dst in backups or dst.is_symlink():
                raise ValueError(f"Invalid group publication target: {dst}")
            backup = None
            if dst.is_file():
                backup = dst.with_name(f".{dst.name}.{uuid.uuid4().hex}.publish-rollback")
                _copy_rollback_snapshot(dst, backup)
            backups[dst] = backup
            atomic_replace(src, dst)
            published.append(dst)
        commit_callback()
        committed = True
    except Exception:
        # Restore every published file even if one restore fails; a failed
        # restore keeps its backup (only copy of the original).
        for dst in reversed(published):
            backup = backups[dst]
            try:
                if backup is not None and backup.is_file():
                    atomic_replace(backup, dst)
                else:
                    dst.unlink(missing_ok=True)
                backups[dst] = None
            except Exception:
                pass
        raise
    finally:
        # Reclaim backups for committed and never-published targets too;
        # previously a mid-group failure leaked backups of unpublished
        # files (bug11).
        for dst, backup in backups.items():
            if backup is not None and (committed or dst not in published):
                backup.unlink(missing_ok=True)


def _artifact_path_under(root: Path, value: str | Path) -> Path:
    root = root.resolve()
    raw_path = Path(value)
    path = (raw_path if raw_path.is_absolute() else root / raw_path).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Artifact path escapes chapter directory: {value}") from exc
    return path


def _manifest_page_artifact_state(
    chapter_dir: Path,
    page_index: int,
) -> tuple[bool, int, str | None]:
    try:
        raw = json.loads((chapter_dir / "manifest.json").read_text(encoding="utf-8"))
        pages = raw.get("pages") if isinstance(raw, dict) else None
        if isinstance(pages, list) and 0 <= page_index < len(pages):
            page = pages[page_index]
            if isinstance(page, dict):
                generation = int(page.get("artifact_generation") or 0)
                transaction_id = page.get("artifact_transaction_id")
                return True, generation, str(transaction_id) if transaction_id else None
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        pass
    return False, 0, None


class PageArtifactTransaction:
    def __init__(
        self,
        chapter_dir: Path,
        page_index: int,
        paths: list[Path],
        target_clean_revision: int,
    ) -> None:
        self.chapter_dir = Path(chapter_dir).resolve()
        self.page_index = int(page_index)
        self.target_clean_revision = int(target_clean_revision)
        if self.page_index < 0 or self.target_clean_revision < 1:
            raise ValueError("Invalid page artifact transaction revision")
        unique: dict[str, Path] = {}
        for value in paths:
            path = _artifact_path_under(self.chapter_dir, value)
            unique[str(path)] = path
        self.paths = list(unique.values())
        self.transaction_id = uuid.uuid4().hex
        self.journal_path = self.chapter_dir / (
            f".page-{self.page_index:04d}.{self.transaction_id}.artifact-txn.json"
        )
        self.records: list[dict[str, object]] = []
        self.target_artifact_generation: int | None = None
        self._closed = False

    def _cleanup_backups(self) -> None:
        for record in self.records:
            backup_value = record.get("backup")
            if not backup_value:
                continue
            try:
                _artifact_path_under(self.chapter_dir, str(backup_value)).unlink(
                    missing_ok=True
                )
            except OSError:
                pass

    def _write_journal(self) -> None:
        tmp_path = self.journal_path.with_name(
            f"{self.journal_path.name}.{uuid.uuid4().hex}.tmp"
        )
        if self.target_artifact_generation is None:
            raise RuntimeError("Artifact transaction generation was not initialized")
        payload = {
            "version": 2,
            "page_index": self.page_index,
            "target_clean_revision": self.target_clean_revision,
            "transaction_id": self.transaction_id,
            "target_artifact_generation": self.target_artifact_generation,
            "artifacts": self.records,
        }
        try:
            with tmp_path.open("w", encoding="utf-8") as output:
                json.dump(payload, output, ensure_ascii=False, separators=(",", ":"))
                output.flush()
                os.fsync(output.fileno())
            atomic_replace(tmp_path, self.journal_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def __enter__(self) -> "PageArtifactTransaction":
        self.chapter_dir.mkdir(parents=True, exist_ok=True)
        readable, current_generation, _current_transaction_id = (
            _manifest_page_artifact_state(self.chapter_dir, self.page_index)
        )
        if not readable:
            raise RuntimeError(
                f"Cannot establish artifact generation for page {self.page_index}"
            )
        self.target_artifact_generation = current_generation + 1
        try:
            for path in self.paths:
                if path.is_symlink():
                    raise ValueError(f"Refusing symlink page artifact: {path}")
                existed = path.is_file()
                backup: Path | None = None
                if existed:
                    backup = self.chapter_dir / (
                        f".{path.name}.{self.transaction_id}.rollback"
                    )
                    _copy_rollback_snapshot(path, backup)
                self.records.append(
                    {
                        "path": path.relative_to(self.chapter_dir).as_posix(),
                        "existed": existed,
                        "backup": (
                            backup.relative_to(self.chapter_dir).as_posix()
                            if backup is not None
                            else None
                        ),
                    }
                )
            self._write_journal()
        except Exception:
            self._cleanup_backups()
            self.journal_path.unlink(missing_ok=True)
            raise
        return self

    def mark_manifest_commit(self, page: dict) -> None:
        if self.target_artifact_generation is None:
            raise RuntimeError("Artifact transaction generation was not initialized")
        try:
            current_generation = int(page.get("artifact_generation") or 0)
            current_clean_revision = int(page.get("clean_revision") or 0)
        except (TypeError, ValueError) as exc:
            raise RuntimeError("Invalid page artifact generation state") from exc
        expected_previous_generation = self.target_artifact_generation - 1
        if current_generation != expected_previous_generation:
            raise RuntimeError("Page artifact generation changed during transaction")
        if current_clean_revision != self.target_clean_revision:
            raise RuntimeError(
                "Page clean revision changed before artifact transaction commit"
            )
        page["artifact_generation"] = self.target_artifact_generation
        page["artifact_transaction_id"] = self.transaction_id

    def commit(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._cleanup_backups()
        try:
            self.journal_path.unlink(missing_ok=True)
        except OSError:
            pass

    def rollback(self) -> bool:
        if self._closed:
            return True
        restored = True
        for record in self.records:
            try:
                path = _artifact_path_under(self.chapter_dir, str(record["path"]))
                backup_value = record.get("backup")
                if backup_value:
                    backup = _artifact_path_under(
                        self.chapter_dir, str(backup_value)
                    )
                    if backup.is_file():
                        path.unlink(missing_ok=True)
                        os.replace(backup, path)
                elif not bool(record.get("existed")):
                    path.unlink(missing_ok=True)
            except (KeyError, TypeError, ValueError, OSError):
                restored = False
        if not restored:
            return False
        try:
            self.journal_path.unlink(missing_ok=True)
        except OSError:
            return False
        self._closed = True
        self._cleanup_backups()
        return True

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._closed:
            return
        readable, current_generation, current_transaction_id = (
            _manifest_page_artifact_state(self.chapter_dir, self.page_index)
        )
        if not readable or self.target_artifact_generation is None:
            return
        if current_generation > self.target_artifact_generation:
            self.commit()
            return
        if (
            current_generation == self.target_artifact_generation
            and current_transaction_id == self.transaction_id
        ):
            self.commit()
            return
        if (
            current_generation == self.target_artifact_generation
            and current_transaction_id not in {None, self.transaction_id}
        ):
            return
        self.rollback()


def recover_page_artifact_transactions(chapter_dir: Path) -> int:
    chapter_dir = Path(chapter_dir).resolve()
    if not chapter_dir.is_dir():
        return 0
    recovered = 0
    for journal_path in chapter_dir.glob(_ARTIFACT_TRANSACTION_PATTERN):
        try:
            payload = json.loads(journal_path.read_text(encoding="utf-8"))
            page_index = int(payload["page_index"])
            target_revision = int(payload["target_clean_revision"])
            transaction_id = str(payload.get("transaction_id") or "")
            target_generation = int(payload.get("target_artifact_generation") or 0)
            records = payload["artifacts"]
            if (
                page_index < 0
                or target_revision < 1
                or not transaction_id
                or target_generation < 1
                or not isinstance(records, list)
            ):
                logger.warning("Skipping artifact journal {}: invalid payload", journal_path.name)
                continue
            readable, current_generation, current_transaction_id = (
                _manifest_page_artifact_state(chapter_dir, page_index)
            )
            if not readable:
                logger.warning("Skipping artifact journal {}: page {} state is unreadable",
                               journal_path.name, page_index)
                continue
            if current_generation > target_generation:
                committed = True
            elif current_generation < target_generation:
                committed = False
            elif current_transaction_id == transaction_id:
                committed = True
            else:
                continue
            for record in records:
                if not isinstance(record, dict) or "path" not in record:
                    raise ValueError("Invalid artifact transaction record")
                path = _artifact_path_under(chapter_dir, str(record["path"]))
                backup_value = record.get("backup")
                backup = (
                    _artifact_path_under(chapter_dir, str(backup_value))
                    if backup_value
                    else None
                )
                if committed:
                    if backup is not None:
                        backup.unlink(missing_ok=True)
                elif backup is not None and backup.is_file():
                    path.unlink(missing_ok=True)
                    os.replace(backup, path)
                elif not bool(record.get("existed")):
                    path.unlink(missing_ok=True)
            journal_path.unlink(missing_ok=True)
            recovered += 1
        except (KeyError, TypeError, ValueError, OSError) as exc:
            logger.warning("Skipping corrupt artifact journal {}: {}", journal_path.name, str(exc)[:150])
            continue
    return recovered


def cleanup_stale_temp_artifacts(
    directory: Path,
    *,
    max_age_seconds: float = STALE_TEMP_MAX_AGE_SECONDS,
    now: float | None = None,
) -> int:
    if max_age_seconds < 0:
        raise ValueError("max_age_seconds must be >= 0")
    if not directory.exists() or not directory.is_dir():
        return 0

    cutoff = (time.time() if now is None else float(now)) - float(max_age_seconds)
    removed = 0
    seen: set[Path] = set()
    active_transaction_ids = {
        parts[2]
        for journal_path in directory.glob(_ARTIFACT_TRANSACTION_PATTERN)
        if len(parts := journal_path.name.split(".")) == 5
        and parts[2]
        and parts[3] == "artifact-txn"
        and parts[4] == "json"
    }
    for pattern in _STALE_TEMP_PATTERNS:
        for path in directory.glob(pattern):
            if path in seen:
                continue
            seen.add(path)
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                if path.name.endswith(".rollback") and any(
                    path.name.endswith(f".{transaction_id}.rollback")
                    for transaction_id in active_transaction_ids
                ):
                    continue
                if path.stat().st_mtime > cutoff:
                    continue
                path.unlink()
                removed += 1
            except OSError:
                continue
    return removed


def new_box_id() -> str:
    return f"box_{uuid.uuid4().hex[:16]}"


def _legacy_box_id(chapter_id: str, page_index: int, box_index: int, box: dict) -> str:
    fingerprint = {
        "chapter_id": chapter_id,
        "page_index": page_index,
        "box_index": box_index,
        "x1": box.get("x1"), "y1": box.get("y1"),
        "x2": box.get("x2"), "y2": box.get("y2"),
        "manual": bool(box.get("manual", False)),
    }
    raw = json.dumps(fingerprint, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"box_{hashlib.sha256(raw).hexdigest()[:16]}"


def _try_image_dimensions(path_value: str | None) -> tuple[int, int] | None:
    if not path_value:
        return None
    try:
        with Image.open(Path(path_value)) as image:
            w, h = image.size
        if w > 0 and h > 0:
            return int(w), int(h)
    except (OSError, ValueError):
        return None
    return None


def _try_file_revision(path_value: str | None) -> tuple[int, int, int] | None:
    if not path_value:
        return None
    try:
        st = Path(path_value).stat()
        return (int(st.st_size), int(st.st_mtime_ns), int(st.st_ctime_ns))
    except OSError:
        return None


def _normalize_box_ocr_cache(
    box: dict,
    *,
    source_revision: int,
    original_revision: tuple[int, int, int] | None,
) -> bool:
    if not any(key in box for key in OCR_CACHE_FIELDS):
        return False
    if box.get("ocr_source") == "manual":
        return False
    valid = box.get("ocr_source") == "machine" and original_revision is not None
    if valid:
        try:
            cached_source = int(box.get("ocr_source_revision"))
            cached_file = tuple(int(value) for value in box.get("ocr_file_revision", ()))
            cached_geometry = tuple(int(value) for value in box.get("ocr_geometry", ()))
        except (TypeError, ValueError):
            valid = False
        else:
            valid = (
                bool(box.get("ocr_engine"))
                and cached_source == int(source_revision)
                and cached_file == original_revision
                and cached_geometry == geometry_signature(box)
                and box.get("ocr_crop_signature") == ocr_crop_signature(box)
            )
    if valid:
        return False
    clear_ocr_cache(box)
    return True


def normalize_manifest_schema(manifest: dict) -> bool:
    changed = False
    if int(manifest.get("schema_version") or 0) < MANIFEST_SCHEMA_VERSION:
        manifest["schema_version"] = MANIFEST_SCHEMA_VERSION
        changed = True

    chapter_id = str(manifest.get("chapter_id") or "")
    for page_index, page in enumerate(manifest.get("pages", [])):
        if not isinstance(page, dict):
            continue

        legacy_regions = page.pop("excluded_regions", None)
        preserve_regions = page.get("preserve_regions")
        if not isinstance(preserve_regions, list):
            page["preserve_regions"] = (
                copy.deepcopy(legacy_regions) if isinstance(legacy_regions, list) else []
            )
            changed = True
        elif isinstance(legacy_regions, list) and legacy_regions and not preserve_regions:
            page["preserve_regions"] = copy.deepcopy(legacy_regions)
            changed = True
        elif legacy_regions is not None:
            changed = True
        if page.get("process_required") is None:
            page["process_required"] = bool(not page.get("skipped") and not page.get("clean"))
            changed = True

        if page.get("width") is None or page.get("height") is None:
            dims = _try_image_dimensions(page.get("original"))
            if dims is not None:
                page["width"], page["height"] = dims
                changed = True

        if page.get("skipped") and page.get("clean") == page.get("original"):
            page["clean"] = None
            changed = True

        revision_defaults = {
            "source_revision": 1,
            "process_revision": 1 if (page.get("clean") or page.get("boxes")) else 0,
            "clean_revision": 1 if page.get("clean") else 0,
            "render_revision": 1 if page.get("rendered") else 0,
        }
        for key, default in revision_defaults.items():
            if page.get(key) is None:
                page[key] = default
                changed = True
        if page.get("artifact_generation") is None:
            page["artifact_generation"] = 0
            changed = True

        source_revision = int(page.get("source_revision") or 0)
        boxes = page.get("boxes") or []
        has_ocr_cache = any(
            isinstance(box, dict) and any(key in box for key in OCR_CACHE_FIELDS)
            for box in boxes
        )
        original_revision = (
            _try_file_revision(page.get("original")) if has_ocr_cache else None
        )
        for box_index, box in enumerate(boxes):
            if not isinstance(box, dict):
                continue
            if not box.get("id"):
                box["id"] = _legacy_box_id(chapter_id, page_index, box_index, box)
                changed = True
            expected_origin = "manual" if box.get("manual") else "detector"
            if box.get("origin") not in ("manual", "detector"):
                box["origin"] = expected_origin
                changed = True
            if _normalize_box_ocr_cache(
                box,
                source_revision=source_revision,
                original_revision=original_revision,
            ):
                changed = True

        box_ids = [b.get("id") if isinstance(b, dict) else None for b in boxes]
        for obj in page.get("text_objects") or []:
            if not isinstance(obj, dict):
                continue
            refs = obj.get("source_boxes")
            if not isinstance(refs, list):
                continue
            migrated: list[str] = []
            for ref in refs:
                if isinstance(ref, int):
                    if 0 <= ref < len(box_ids) and box_ids[ref]:
                        migrated.append(str(box_ids[ref]))
                elif isinstance(ref, str) and ref:
                    migrated.append(ref)
            if refs != migrated:
                obj["source_boxes"] = migrated
                changed = True
    return changed


def bump_page_revision(page: dict, field: str) -> int:
    if field not in {"source_revision", "process_revision", "clean_revision", "render_revision"}:
        raise ValueError(f"Unsupported page revision field: {field}")
    try:
        current = int(page.get(field) or 0)
    except (TypeError, ValueError):
        current = 0
    page[field] = current + 1
    return page[field]


def _box_iou(a: dict, b: dict) -> float:
    ax1, ay1, ax2, ay2 = (float(a.get(k, 0)) for k in ("x1", "y1", "x2", "y2"))
    bx1, by1, bx2, by2 = (float(b.get(k, 0)) for k in ("x1", "y1", "x2", "y2"))
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def assign_stable_detector_box_ids(
    new_boxes: list[dict],
    existing_boxes: list[dict],
    min_iou: float = DETECTOR_STABLE_ID_IOU_MIN,
) -> list[dict]:
    candidates = [
        b for b in existing_boxes
        if isinstance(b, dict) and b.get("origin", "manual" if b.get("manual") else "detector") == "detector" and b.get("id")
    ]
    used: set[str] = set()
    for box in new_boxes:
        box["origin"] = "detector"
        if box.get("id"):
            used.add(str(box["id"]))
            continue
        # A split display cluster's enclosed dialogue piece inherits the
        # merged parent's identity (its own rect barely overlaps the parent).
        split_parent = box.get("_split_parent") if box.get("_split_primary") else None
        match_box = box
        if isinstance(split_parent, (list, tuple)) and len(split_parent) == 4:
            match_box = dict(zip(("x1", "y1", "x2", "y2"), split_parent))
        best = None
        best_iou = min_iou
        for old in candidates:
            old_id = str(old.get("id"))
            if old_id in used:
                continue
            match_geometry = old.get("detector_anchor") if isinstance(old.get("detector_anchor"), dict) else old
            score = _box_iou(match_box, match_geometry)
            if old.get("removed") and (old.get("screened_art") or score < 0.90):
                continue
            if score >= best_iou:
                best_iou = score
                best = old
        if best is not None:
            box["id"] = str(best["id"])
            reconcile_detector_geometry_override(box, best)
            used.add(str(best["id"]))
        else:
            box["id"] = new_box_id()
            used.add(str(box["id"]))
    return new_boxes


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
    if manifest is None:
        manifest = _load_valid_manifest_json(backup_path) if backup_path.is_file() else None
        if manifest is None:
            raise HTTPException(500, f"Chapter {chapter_id} manifest is corrupted and has no valid backup")
        logger.warning("Chapter {} manifest.json corrupted; falling back to manifest.json.bak", chapter_id)
        _apply_translations_checkpoint(manifest, chapter_dir)
    elif _checkpoint_is_newer_than_manifest(chapter_dir, manifest_path):
        logger.warning("Chapter {} applying newer translations_checkpoint.json over manifest.json", chapter_id)
        _apply_translations_checkpoint(manifest, chapter_dir)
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


RENDER_FIT_FAILURE_GUARDS = frozenset({
    "balloon_overset",
    "placement_overset",
    "below_readable_floor",
    "below_source_floor",
    "skipped_collision",
    "placement_outside_bounds",
    "no_visible_ink",
    "low_render_contrast",
    "placement_unverified",
    "invalid_geometry",
    "uncleaned_source_box",
})


def collect_render_fit_blockers(
    skipped_objects,
    layout_issue_types,
) -> list[dict]:
    """Single-source I-R3 blocker collector across render_commit, AI mode, and export."""
    issues = layout_issue_types or {}
    seen: set[str] = set()
    blockers: list[dict] = []
    for oid in skipped_objects or []:
        oid_s = str(oid)
        if not oid_s or oid_s in seen:
            continue
        seen.add(oid_s)
        blockers.append({
            "object_id": oid_s,
            "reason": str(issues.get(oid_s) or "render_fit_failed"),
        })
    for oid, issue in issues.items():
        oid_s = str(oid)
        if not oid_s or oid_s in seen:
            continue
        if str(issue) in RENDER_FIT_FAILURE_GUARDS:
            seen.add(oid_s)
            blockers.append({"object_id": oid_s, "reason": str(issue)})
    return blockers


def record_render_fit_blockers(
    page: dict,
    blockers: list[dict],
    *,
    page_index: int | None = None,
) -> list[dict]:
    """I-R3: record placement-fit failures as blockers on the page.

    Each blocker is ``{object_id, reason, region?}``. The page keeps a
    ``render_blockers`` list (one entry per object, latest reason wins),
    each object carries ``render_blocker`` + ``needs_review``, and the
    page is flagged for review. Source pixels are never restored here.
    """
    by_id: dict[str, dict] = {}
    for entry in page.get("render_blockers") or []:
        if isinstance(entry, dict) and entry.get("object_id"):
            by_id[str(entry["object_id"])] = entry
    objects = {
        str(obj.get("id")): obj
        for obj in page.get("text_objects") or []
        if isinstance(obj, dict) and obj.get("id")
    }
    recorded: list[dict] = []
    for blocker in blockers or []:
        if not isinstance(blocker, dict):
            continue
        object_id = str(blocker.get("object_id") or blocker.get("id") or "")
        if not object_id:
            continue
        reason = str(blocker.get("reason") or "render_fit_failed")
        entry = {
            "object_id": object_id,
            "reason": reason,
            "kind": "render_fit",
        }
        if page_index is not None:
            entry["page_index"] = int(page_index)
        region = blocker.get("region")
        obj = objects.get(object_id)
        if not isinstance(region, dict) and obj is not None:
            region = obj.get("region")
        if isinstance(region, dict):
            entry["region"] = {
                k: int(region[k]) for k in ("x1", "y1", "x2", "y2") if k in region
            }
        by_id[object_id] = entry
        recorded.append(entry)
        if obj is not None:
            obj["render_blocker"] = reason
            obj["needs_review"] = True
    if by_id:
        page["render_blockers"] = [by_id[key] for key in sorted(by_id)]
        page["needs_review"] = True
    return recorded


def clear_render_fit_blockers(page: dict, object_ids=None) -> None:
    """Clear I-R3 blockers (all, or only ``object_ids``) after a clean fit."""
    if object_ids is None:
        page.pop("render_blockers", None)
        for obj in page.get("text_objects") or []:
            if isinstance(obj, dict):
                obj.pop("render_blocker", None)
        return
    clear = {str(oid) for oid in object_ids}
    kept = [
        entry for entry in page.get("render_blockers") or []
        if isinstance(entry, dict) and str(entry.get("object_id")) not in clear
    ]
    if kept:
        page["render_blockers"] = kept
    else:
        page.pop("render_blockers", None)
    for obj in page.get("text_objects") or []:
        if isinstance(obj, dict) and str(obj.get("id")) in clear:
            obj.pop("render_blocker", None)


def _is_inactive_object(obj: dict) -> bool:
    """Objects that render nothing themselves; every completeness loop
    must skip the same set or a joined/dropped object's stale fields
    block a page its owner already covers."""
    return bool(
        obj.get("source_missing")
        or obj.get("joined_into")
        or obj.get("overlap_dropped")
        or obj.get("seam_owner")
        or obj.get("removed")
    )


def page_finish_blockers(
    page: dict,
    page_index: int,
    *,
    rendered_current=None,
    target_lang: str | None = None,
) -> list[dict]:
    """I-J1 blockers for one page: stale/unrendered render or fit blockers."""
    blockers: list[dict] = []
    if not isinstance(page, dict) or page.get("skipped"):
        return blockers
    clean_revision = int(page.get("clean_revision") or 0)
    render_revision = int(page.get("render_revision") or 0)
    rendered_clean = page.get("rendered_clean_revision")
    if not page.get("rendered"):
        blockers.append({
            "kind": "render_stale",
            "page_index": int(page_index),
            "reason": "rendered_false",
            "clean_revision": clean_revision,
            "render_revision": render_revision,
        })
    elif rendered_clean is not None and clean_revision > int(rendered_clean or 0):
        blockers.append({
            "kind": "render_stale",
            "page_index": int(page_index),
            "reason": "clean_newer_than_render",
            "clean_revision": clean_revision,
            "render_revision": render_revision,
            "rendered_clean_revision": int(rendered_clean or 0),
        })
    elif clean_revision > render_revision and (
        rendered_current is None or not rendered_current(page_index, page)
    ):
        blockers.append({
            "kind": "render_stale",
            "page_index": int(page_index),
            "reason": "clean_newer_than_render",
            "clean_revision": clean_revision,
            "render_revision": render_revision,
        })
    elif rendered_current is not None and not rendered_current(page_index, page):
        blockers.append({
            "kind": "render_stale",
            "page_index": int(page_index),
            "reason": "render_signature_stale",
            "clean_revision": clean_revision,
            "render_revision": render_revision,
        })
    if page.get("process_required"):
        blockers.append({
            "kind": "process_required",
            "page_index": int(page_index),
            "reason": "page_not_processed",
        })
    for entry in page.get("render_blockers") or []:
        if isinstance(entry, dict):
            blockers.append({
                "kind": "render_fit",
                "page_index": int(page_index),
                "object_id": entry.get("object_id"),
                "reason": entry.get("reason") or "render_fit_failed",
            })
    if not page.get("render_blockers"):
        for oid in page.get("render_skipped_objects") or []:
            blockers.append({
                "kind": "render_fit",
                "page_index": int(page_index),
                "object_id": str(oid),
                "reason": "render_skipped",
            })
    # Preserve conflict: an active speech object inside a preserve
    # region renders nothing (raw pixels restored) and is invisible to
    # every completeness guard. Surface it as a blocker instead of a
    # silent blank (night dig 2A P8; BB1 p146 witness).
    from app.region_policy import geometry_in_preserve_regions, is_active_speech_object

    from app.bubble_evidence import has_bubble_evidence as _has_bubble

    for obj in page.get("text_objects") or []:
        if not isinstance(obj, dict) or not obj.get("id"):
            continue
        # Preserved credit fragments are the intended preserve outcome,
        # not swallowed speech (Academy ch1 p96 staff credits).
        if (str(obj.get("vision_kind") or "").strip().lower() == "fragment"
                and not _has_bubble(obj)
                and not obj.get("i_t3_skipped_bubble")
                and not str(obj.get("translation") or "").strip()):
            continue
        if is_active_speech_object(obj) and geometry_in_preserve_regions(page, obj.get("region")):
            blockers.append({
                "kind": "preserve_conflict",
                "page_index": int(page_index),
                "object_id": str(obj["id"]),
                "reason": "speech_object_inside_preserve_region",
            })

    # I-T3: dialogue bubble objects with source ink/text must never finish silently untranslated.
    # Worst-12 trace (2026-12-29): stored auto-stamps (hallucination_blocked /
    # non_story disposition) exempted verified-bubble dialogue whose source
    # clean had already erased, shipping blank bubbles with zero blockers.
    # Re-derive from bubble evidence instead of trusting the stamp: only a
    # human-reviewed disposition exempts a bubble-evidence object.
    from app.bubble_evidence import has_bubble_evidence, has_source_ink

    from app.region_policy import object_non_story_credit_text

    for obj in page.get("text_objects") or []:
        if not isinstance(obj, dict) or _is_inactive_object(obj):
            continue
        # Strict watermark/credit read (ASURASCANS.COM, TL | NAME): never
        # dialogue, even inside bubble geometry (Academy ch1: 17 fake
        # untranslated). A bubble with no such read still blocks below.
        if object_non_story_credit_text(obj):
            continue
        bubble_evidence = has_bubble_evidence(obj)
        disposition = str(obj.get("editorial_disposition") or "").strip().lower()
        # Blank SFX is missing reader content, not artwork (Academy ch5:
        # 21/30 SFX auto-preserved blank, zero blockers). Only a human-
        # reviewed preserve exempts; the old policy's self-signed
        # editorial_reviewed stamp does not. Strict credit reads were
        # already exempted above.
        if (
            str(obj.get("vision_kind") or "").strip().lower() == "sfx"
            and not obj.get("human_reviewed")
            and not str(obj.get("translation") or "").strip()
            and (
                str(obj.get("source_read") or obj.get("ocr_text") or "").strip()
                or has_source_ink(obj, str(obj.get("ocr_text") or ""))
                or bubble_evidence
            )
        ):
            blockers.append({
                "kind": "dialogue_missing_translation",
                "page_index": int(page_index),
                "object_id": str(obj.get("id") or ""),
                "reason": "SFX has source text/ink but empty translation",
            })
            continue
        auto_exempt = bool(obj.get("hallucination_blocked")) or disposition in {
            "duplicate", "non_story", "noise", "preserve",
        }
        if auto_exempt and (not bubble_evidence or obj.get("human_reviewed")):
            continue
        is_bubble = bubble_evidence
        cur_vk = str(obj.get("vision_kind") or "").strip().lower()
        # Fragment stays dialogue-visible: a misclassified fragment with
        # source ink must block (I-T3+). Only preserved fragment lettering
        # (staff credits inside a preserve region, pixels visible) and
        # strict credit reads (above) are exempt.
        is_dialogue = cur_vk in {"speech", "dialogue", "thought", "shout", "narration", "system", "ui", "fragment"}
        if (cur_vk == "fragment" and not is_bubble
                and not obj.get("i_t3_skipped_bubble")
                and str(obj.get("review_reason") or "") != "missing_translation"
                and geometry_in_preserve_regions(page, obj.get("region"))):
            continue
        # B3a: a readable chapter title flagged title_untranslated stays
        # visible until a human dispositions it, but it is a lettering
        # POLICY decision, not missing dialogue (Academy ch1 title logos
        # counted as dialogue loss). Ledger severity: policy_pending.
        is_title_untranslated = bool(obj.get("title_untranslated"))
        if not is_bubble and not is_dialogue and not is_title_untranslated:
            continue
        has_source = bool(
            obj.get("verified_balloon")
            or has_source_ink(obj, str(obj.get("ocr_text") or ""))
            or obj.get("i_t3_skipped_bubble")
            or obj.get("i_t3_skipped_ink")
            or is_title_untranslated
        )
        if has_source and not str(obj.get("translation") or "").strip():
            blockers.append({
                "kind": ("title_policy_pending" if is_title_untranslated
                         else "dialogue_missing_translation"),
                "page_index": int(page_index),
                "object_id": str(obj.get("id") or ""),
                "reason": (
                    "readable chapter title kept as source art pending a "
                    "lettering policy decision (B3a)"
                    if is_title_untranslated
                    else "bubble dialogue has source text/ink but empty translation (I-T3)"
                ),
            })

    # Worst-12 trace: a non-empty translation is not proof of the target
    # language. Old data carried a Chinese translation for a vi chapter
    # with no translation_language_issue flag, and every gate trusted the
    # flag. Re-derive with the same leak check used at write time -- but
    # only when the target language is actually known (per-object or
    # chapter field / explicit caller). Defaulting unknown to "vi"
    # false-blocked old English chapters created before the chapter
    # field existed; a stored language-issue flag (written against the
    # real settings at translation time) still blocks either way.
    from app.translation.vision import is_untranslated_leak

    for obj in page.get("text_objects") or []:
        if not isinstance(obj, dict) or _is_inactive_object(obj):
            continue
        if obj.get("human_reviewed"):
            continue
        translation = str(obj.get("translation") or "").strip()
        if not translation:
            continue
        effective_lang = str(
            obj.get("translation_target_lang") or target_lang or ""
        ).strip().lower() or None
        stored_issue = bool(obj.get("translation_language_issue")) and (
            effective_lang is None or effective_lang in {"vi", "vie", "vietnamese"}
        )
        if stored_issue or (
            effective_lang is not None
            and is_untranslated_leak(
                translation,
                str(obj.get("source_read") or obj.get("ocr_text") or ""),
                target_lang=effective_lang,
            )
        ):
            blockers.append({
                "kind": "translation_language",
                "page_index": int(page_index),
                "object_id": str(obj.get("id") or ""),
                "reason": "translation failed target-language validation (re-derived)",
            })

    # Worst-12 trace: retained source ink under an object that HAS a
    # translation renders as garble (new glyphs painted over leftover
    # source glyphs). Blank SFX residue also blocks (SFX is reader
    # content since the Academy ch5 flip) unless a human reviewed the
    # preserve; other blank objects' residue stays artwork.
    from app.text_objects import source_box_ids

    objects_by_suffix = {}
    for obj in page.get("text_objects") or []:
        if isinstance(obj, dict) and obj.get("id"):
            oid = str(obj["id"])
            objects_by_suffix[oid] = obj
            objects_by_suffix[oid.removeprefix("text_")] = obj
            for sbid in source_box_ids(obj):
                objects_by_suffix[sbid] = obj
                objects_by_suffix[sbid.removeprefix("box_")] = obj
    # One blocker per object: the in-box entry and the annulus
    # (outside-box) entry of the same box are one retained-ink problem,
    # not two (Academy ch1: 82 entries for 65 objects, 17 exact dupes).
    retained_by_object: dict[str, dict] = {}
    for entry in page.get("residue_regions") or []:
        if not isinstance(entry, dict):
            continue
        if not str(entry.get("reason") or "").startswith("retained_source_ink"):
            continue
        box_id = str(entry.get("box_id") or "")
        obj = objects_by_suffix.get(box_id) or objects_by_suffix.get(
            box_id.removeprefix("box_")
        )
        if obj is None:
            continue
        if not str(obj.get("translation") or "").strip():
            if not (
                str(obj.get("vision_kind") or "").strip().lower() == "sfx"
                and not obj.get("human_reviewed")
            ):
                continue
        if obj.get("human_reviewed"):
            continue
        oid = str(obj.get("id") or "")
        blocker = retained_by_object.get(oid)
        if blocker is None:
            blocker = {
                "kind": "retained_source_ink",
                "page_index": int(page_index),
                "object_id": oid,
                "reason": "retained source ink under rendered translation",
                "residue_entries": 0,
                "residue_reasons": [],
            }
            retained_by_object[oid] = blocker
            blockers.append(blocker)
        blocker["residue_entries"] += 1
        reason = str(entry.get("reason") or "")
        if reason not in blocker["residue_reasons"]:
            blocker["residue_reasons"].append(reason)
    return blockers


def finish_blockers(
    manifest: dict,
    *,
    expected_page_count: int | None = None,
    rendered_current=None,
) -> list[dict]:
    """I-J1: every reason this chapter must not finish clean."""
    pages = manifest.get("pages") or []
    active_count = sum(1 for p in pages if isinstance(p, dict) and not p.get("skipped"))
    blockers: list[dict] = []
    if expected_page_count is not None and int(expected_page_count) not in (len(pages), active_count):
        blockers.append({
            "kind": "stage_count_mismatch",
            "page_index": -1,
            "reason": f"stage_count={int(expected_page_count)} manifest_count={len(pages)} active_count={active_count}",
        })
    # Unknown (pre-field chapter) stays unknown: page_finish_blockers
    # skips the re-derived language check instead of assuming "vi".
    target_lang = str(manifest.get("translation_target_lang") or "").strip() or None
    for page_index, page in enumerate(pages):
        blockers.extend(
            page_finish_blockers(
                page, page_index,
                rendered_current=rendered_current, target_lang=target_lang,
            )
        )
    return blockers


def enforce_finish_gate(
    manifest: dict,
    *,
    rerender=None,
    expected_page_count: int | None = None,
    rendered_current=None,
) -> list[dict]:
    """I-J1 gate: re-render stale pages once, then report what still blocks.

    ``rerender(page_index)`` re-renders one page against the live manifest
    (it must reload/mutate the on-disk manifest itself); after the single
    retry round the caller reloads the manifest and re-checks. Returns the
    blockers computed before any retry when no rerender is supplied, and
    the stale page indices are exposed via the returned blockers.
    """
    blockers = finish_blockers(
        manifest,
        expected_page_count=expected_page_count,
        rendered_current=rendered_current,
    )
    if rerender is None:
        return blockers
    stale_pages = sorted({
        int(b["page_index"]) for b in blockers
        if b.get("kind") == "render_stale" and int(b.get("page_index", -1)) >= 0
    })
    for page_index in stale_pages:
        try:
            rerender(page_index)
        except Exception as exc:
            logger.warning(
                "I-J1 finish-gate re-render failed for page {}: {}", page_index, exc
            )
    return blockers


def _get_manual_mask_state(
    processed_dir: Path, img_path: Path, *, force_lama: bool = False
) -> tuple[bool, int, int]:
    if not img_path.name:
        return (False, 0, 0)
    prefix = "manual_lama_mask" if force_lama else "manual_mask"
    mask_path = processed_dir / f"{prefix}_{img_path.name}"
    try:
        st = mask_path.stat()
        return (True, st.st_mtime_ns, st.st_size)
    except OSError:
        return (False, 0, 0)


def capture_processing_state(manifest: dict, page_index: int, processed_dir: Path) -> dict | None:
    pages = manifest.get("pages", [])
    if page_index < 0 or page_index >= len(pages):
        return None
    page = pages[page_index]
    img_path = Path(page.get("original", ""))
    return {
        "original": page.get("original"),
        "clean_revision": page.get("clean_revision", 0),
        "skipped": page.get("skipped", False),
        "process_required": bool(page.get("process_required", False)),
        "preserve_regions": copy.deepcopy(page.get("preserve_regions", [])),
        "boxes": copy.deepcopy(page.get("boxes", [])),
        "manual_mask": page.get("manual_mask"),
        "manual_lama_mask": page.get("manual_lama_mask"),
        "disk_mask_state": _get_manual_mask_state(processed_dir, img_path),
        "disk_lama_mask_state": _get_manual_mask_state(
            processed_dir, img_path, force_lama=True
        ),
    }


def is_processing_state_current(
    manifest: dict, page_index: int, snapshot: dict | None, processed_dir: Path
) -> bool:
    if snapshot is None:
        return False
    current = capture_processing_state(manifest, page_index, processed_dir)
    return current == snapshot


def stale_clean_by_fingerprint(manifest: dict, current_fingerprint: str) -> list[int]:
    """Return page indices whose recorded clean_pipeline_fingerprint differs from current."""
    stale: list[int] = []
    for idx, page in enumerate(manifest.get("pages") or []):
        if not isinstance(page, dict) or page.get("skipped") or not page.get("clean"):
            continue
        recorded = str(page.get("clean_pipeline_fingerprint") or "").strip()
        if recorded and recorded != current_fingerprint:
            stale.append(idx)
    return stale
