"""Content-addressed persistent disk cache (cache review 2026-12-21 P2-9/10).

One small store shared by the compare-image cache and the semantic
translation cache. Entries live under ``<root>/<key[:2]>/<key>.bin`` with a
``<key>.json`` metadata sidecar (payload sha256, size, timestamps, caller
metadata). Writes are atomic (tmp file + ``os.replace`` in the same
directory); reads verify the payload hash so a torn or tampered entry is a
miss, never bad data. Eviction is LRU by last-access with a byte cap, and
entries expire by TTL from creation. The store is deliberately separate
from per-job temp dirs and checkpoints: nothing here is deleted when a job
completes, which is the whole point of a persistent cache.

Cache failures must never break the caller: every public method swallows
OSError and degrades to a miss / no-op.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from app import config
from app.logging_config import logger

_SUFFIX = ".bin"
_META_SUFFIX = ".json"
# Single-file entry format (night dig 3A): magic + uint32 meta length
# + meta JSON + payload, one inode per entry instead of two. Legacy
# two-file entries (payload .bin + meta .json sidecar) remain readable
# and migrate on rewrite.
_ENTRY_MAGIC = b"MGCA1"
# Access journal: last_access touches append one "key timestamp" line
# here instead of rewriting the whole single-file entry (header +
# payload) on flush -- a 500KB compare entry cost a 512KB rewrite per
# touch, ~2561x the old ~200-byte sidecar. Index load replays the
# journal over the entries' stored last_access; a torn tail line from
# a crash mid-append is ignored. The journal compacts (atomic rewrite
# from the in-memory index) once it outgrows the live entry count.
_JOURNAL_NAME = "access.journal"
_JOURNAL_COMPACT_MIN_LINES = 1024


def canonical_json(obj: Any) -> str:
    """Deterministic JSON for key material (sorted keys, compact)."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def content_key(parts: dict[str, Any]) -> str:
    """Content address for a dict of key parts."""
    return sha256_hex(canonical_json(parts))


def file_sha256(path: Path) -> str | None:
    """Streaming sha256 of a file's bytes, or None when unreadable."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


class ContentAddressedStore:
    """Atomic, hash-verified, LRU/TTL-capped blob store keyed by hex digest."""

    def __init__(self, root: Path, *, max_bytes: int, ttl_s: float, max_entries: int = 20000) -> None:
        self.root = Path(root)
        self.max_bytes = int(max_bytes)
        self.ttl_s = float(ttl_s)
        # Inode bound: each entry is two files, and byte caps alone let
        # hundreds of thousands of tiny entries exhaust a file-count
        # quota long before the byte cap bites.
        self.max_entries = int(max_entries)
        self._lock = threading.Lock()
        # In-memory index (key -> [size, last_access, created_at]),
        # loaded lazily once from disk. Eviction and cap accounting run
        # from the index; the directory is scanned only at load, never
        # per put. last_access updates on get() touch the index only;
        # dirty touches flush in batches on put/evict by appending to
        # the access journal, never by rewriting entry payloads.
        self._index: dict[str, list] | None = None
        self._dirty_meta: set[str] = set()

    # -- paths ---------------------------------------------------------

    def _paths(self, key: str) -> tuple[Path, Path]:
        shard = self.root / key[:2]
        return shard / f"{key}{_SUFFIX}", shard / f"{key}{_META_SUFFIX}"

    # -- io helpers ----------------------------------------------------

    @staticmethod
    def _atomic_write(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_bytes(data)
            os.replace(tmp, path)
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    def _read_meta(self, meta_path: Path) -> dict[str, Any] | None:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            return meta if isinstance(meta, dict) else None
        except (OSError, ValueError):
            return None

    @staticmethod
    def _encode_entry(meta: dict[str, Any], payload: bytes) -> bytes:
        meta_bytes = canonical_json(meta).encode("utf-8")
        return _ENTRY_MAGIC + len(meta_bytes).to_bytes(4, "big") + meta_bytes + payload

    def _read_entry(self, key: str) -> tuple[dict[str, Any], bytes] | None:
        """(meta, payload) for an entry in either on-disk format."""
        payload_path, meta_path = self._paths(key)
        try:
            raw = payload_path.read_bytes()
        except OSError:
            return None
        if raw.startswith(_ENTRY_MAGIC):
            if len(raw) < len(_ENTRY_MAGIC) + 4:
                return None
            meta_len = int.from_bytes(
                raw[len(_ENTRY_MAGIC):len(_ENTRY_MAGIC) + 4], "big")
            meta_end = len(_ENTRY_MAGIC) + 4 + meta_len
            if meta_end > len(raw):
                return None
            try:
                meta = json.loads(raw[len(_ENTRY_MAGIC) + 4:meta_end].decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return None
            if not isinstance(meta, dict):
                return None
            return meta, raw[meta_end:]
        meta = self._read_meta(meta_path)
        if meta is None:
            return None
        return meta, raw

    def _expired(self, meta: dict[str, Any], now: float) -> bool:
        if self.ttl_s <= 0:
            return False
        created = float(meta.get("created_at") or 0)
        return created > 0 and (now - created) > self.ttl_s

    def _drop(self, key: str) -> None:
        payload_path, meta_path = self._paths(key)
        for p in (payload_path, meta_path):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        if self._index is not None:
            self._index.pop(key, None)
        self._dirty_meta.discard(key)

    def _ensure_index_locked(self) -> dict[str, list]:
        if self._index is not None:
            return self._index
        index: dict[str, list] = {}
        if self.root.is_dir():
            now = time.time()
            for payload_path in self.root.glob(f"*/*{_SUFFIX}"):
                key = payload_path.name[: -len(_SUFFIX)]
                entry = self._read_entry(key)
                if entry is None:
                    # Orphan/corrupt payload (crash mid-write in the
                    # legacy two-file format, or a torn entry): drop
                    # it rather than leaking the inode forever.
                    self._drop(key)
                    continue
                meta, _payload = entry
                if self._expired(meta, now):
                    self._drop(key)
                    continue
                index[key] = [
                    int(meta.get("size") or 0),
                    float(meta.get("last_access") or 0),
                    float(meta.get("created_at") or 0),
                ]
        self._index = index
        lines = self._replay_journal_locked(index)
        if lines > max(_JOURNAL_COMPACT_MIN_LINES, 2 * len(index)):
            self._compact_journal_locked()
        return index

    def _journal_path(self) -> Path:
        return self.root / _JOURNAL_NAME

    def _replay_journal_locked(self, index: dict[str, list]) -> int:
        """Apply journaled last_access touches over stored metas.

        Returns the journal line count (for compaction). Malformed or
        torn lines are skipped; keys no longer in the index (evicted,
        expired, dropped) are ignored.
        """
        try:
            raw = self._journal_path().read_bytes()
        except OSError:
            return 0
        lines = 0
        for line in raw.splitlines():
            lines += 1
            parts = line.split()
            if len(parts) != 2:
                continue
            try:
                key = parts[0].decode("ascii")
                touched = float(parts[1])
            except (UnicodeDecodeError, ValueError):
                continue
            entry = index.get(key)
            if entry is not None and touched > entry[1]:
                entry[1] = touched
        return lines

    def _compact_journal_locked(self) -> None:
        """Atomically rewrite the journal from the in-memory index."""
        if self._index is None:
            return
        body = "".join(
            f"{key} {entry[1]:.6f}\n"
            for key, entry in sorted(self._index.items())
        ).encode("ascii")
        try:
            self._atomic_write(self._journal_path(), body)
        except OSError:
            pass

    def _flush_dirty_meta_locked(self) -> None:
        """Persist dirty last_access touches as journal appends.

        One append write for the whole batch (never a per-entry
        payload rewrite); a crash can tear at most the tail line,
        which replay ignores. Oversized journals compact in place.
        """
        if not self._dirty_meta or self._index is None:
            return
        lines = []
        for key in list(self._dirty_meta):
            entry = self._index.get(key)
            if entry is not None:
                lines.append(f"{key} {entry[1]:.6f}\n")
        self._dirty_meta.clear()
        if not lines:
            return
        journal = self._journal_path()
        try:
            journal.parent.mkdir(parents=True, exist_ok=True)
            with open(journal, "a", encoding="ascii") as fh:
                fh.write("".join(lines))
                fh.flush()
                os.fsync(fh.fileno())
            if journal.stat().st_size > max(
                    256 * 1024, 160 * max(1, len(self._index))):
                self._compact_journal_locked()
        except OSError:
            pass

    # -- public API ----------------------------------------------------

    def get(self, key: str) -> bytes | None:
        """Payload for ``key`` or None (miss / expired / corrupt)."""
        if not key:
            return None
        with self._lock:
            try:
                return self._get_locked(key)
            except OSError:
                return None

    def _get_locked(self, key: str) -> bytes | None:
        index = self._ensure_index_locked()
        entry = self._read_entry(key)
        if entry is None:
            index.pop(key, None)
            return None
        meta, data = entry
        now = time.time()
        if self._expired(meta, now):
            self._drop(key)
            return None
        if len(data) != int(meta.get("size") or -1) or sha256_hex(data) != meta.get("sha256"):
            logger.warning("persistent cache: corrupt entry {} dropped", key[:12])
            self._drop(key)
            return None
        # LRU touch is in-memory only; touches journal in batches.
        entry = index.get(key)
        if entry is not None:
            entry[1] = now
            self._dirty_meta.add(key)
            if len(self._dirty_meta) >= 64:
                self._flush_dirty_meta_locked()
        return data


    def put(self, key: str, payload: bytes, metadata: dict[str, Any] | None = None) -> bool:
        """Store ``payload`` under ``key`` atomically, then enforce caps."""
        if not key:
            return False
        with self._lock:
            try:
                index = self._ensure_index_locked()
                payload_path, meta_path = self._paths(key)
                now = time.time()
                existing_entry = self._read_entry(key)
                existing = existing_entry[0] if existing_entry else None
                created = float(existing.get("created_at") or now) if existing else now
                meta: dict[str, Any] = {
                    **(metadata or {}),
                    "key": key,
                    "sha256": sha256_hex(payload),
                    "size": len(payload),
                    "created_at": created,
                    "last_access": now,
                }
                self._atomic_write(payload_path, self._encode_entry(meta, payload))
                meta_path.unlink(missing_ok=True)
                index[key] = [len(payload), now, created]
                self._dirty_meta.discard(key)
                self._evict_locked(protect=key)
                self._flush_dirty_meta_locked()
                return True
            except OSError:
                return False

    def _evict_locked(self, *, protect: str) -> None:
        """LRU-evict from the in-memory index until under both caps."""
        index = self._ensure_index_locked()
        now = time.time()
        total = 0
        entries: list[tuple[float, int, str]] = []
        for key, (size, last_access, created) in list(index.items()):
            if self.ttl_s > 0 and created > 0 and (now - created) > self.ttl_s:
                self._drop(key)
                continue
            entries.append((last_access, size, key))
            total += size
        over_bytes = self.max_bytes > 0 and total > self.max_bytes
        over_entries = self.max_entries > 0 and len(entries) > self.max_entries
        if not over_bytes and not over_entries:
            return
        entries.sort()  # oldest last_access first
        remaining = len(entries)
        for _access, size, key in entries:
            if (self.max_bytes <= 0 or total <= self.max_bytes) and remaining <= self.max_entries:
                break
            if key == protect and remaining > 1:
                continue
            if key == protect:
                break  # single oversized entry: keep it, cap is soft
            self._drop(key)
            total -= size
            remaining -= 1



# ---------------------------------------------------------------- registry

_STORES: dict[tuple[str, int, float], ContentAddressedStore] = {}
_STORES_LOCK = threading.Lock()


def get_store(
    subdir: str,
    *,
    max_bytes_env: str,
    default_max_bytes: int,
    ttl_env: str,
    default_ttl_s: float,
) -> ContentAddressedStore | None:
    """Shared store for ``cache_dir()/<subdir>`` (None when cache disabled).

    Keyed by resolved root + caps so an env change (tests) yields a fresh
    store instead of a stale singleton.
    """
    if not config.persistent_cache_enabled():
        return None
    root = config.cache_dir() / subdir
    max_bytes = config.cache_env_int(max_bytes_env, default_max_bytes)
    ttl_s = config.cache_env_float(ttl_env, default_ttl_s)
    cache_key = (str(root), max_bytes, ttl_s)
    with _STORES_LOCK:
        store = _STORES.get(cache_key)
        if store is None:
            store = ContentAddressedStore(root, max_bytes=max_bytes, ttl_s=ttl_s)
            _STORES[cache_key] = store
        return store
