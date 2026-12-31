"""Atomic file publish, page artifact transactions, and stale temp cleanup."""
from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from pathlib import Path

from app.config import OUTPUT_DIR, PROCESSED_DIR
from app.logging_config import logger
from app.parameters import STALE_TEMP_MAX_AGE_SECONDS
from app.security import validate_chapter_id, validate_managed_path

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

