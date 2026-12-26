from __future__ import annotations

import base64
import binascii
import hashlib
import os
import re
import threading
import uuid
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from app.config import PROCESSED_DIR
from app.logging_config import logger

MASK_REF_PREFIX = "@mask:"
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")

# Packed per-page mask containers (night dig 3A): one immutable file
# per page instead of ~2 sidecar PNGs per box plus a directory per
# page. Format: magic + uint32 index length + compact JSON index
# {entry_key: [offset, length]} + concatenated raw PNG payloads.
# Refs keep the @mask: prefix: "@mask:<cid>/masks/page_003.<digest>.masks#<entry>".
_PACK_MAGIC = b"MGMPK1"
_PACK_SUFFIX = ".masks"
_MASK_KEYS = ("mask", "letters_mask")

# Packed-container byte cache: decoding every mask on a page used to
# read_bytes() the whole container per mask (12 reads for a 6-box
# page). Containers are immutable digest-named files; the cache key
# still carries (mtime_ns, size) so a rewritten path never serves
# stale bytes. Small on purpose: a page working set, not an archive.
_CONTAINER_CACHE_MAX_ENTRIES = 4
_CONTAINER_CACHE_MAX_BYTES = 64 * 1024 * 1024
_container_cache: OrderedDict[tuple[str, int, int], bytes] = OrderedDict()
_container_cache_bytes = 0
_container_cache_lock = threading.Lock()


def _read_container_bytes(path: Path) -> bytes | None:
    global _container_cache_bytes
    try:
        st = path.stat()
    except OSError:
        return None
    key = (str(path), st.st_mtime_ns, st.st_size)
    with _container_cache_lock:
        cached = _container_cache.get(key)
        if cached is not None:
            _container_cache.move_to_end(key)
            return cached
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if len(raw) <= _CONTAINER_CACHE_MAX_BYTES:
        with _container_cache_lock:
            old = _container_cache.pop(key, None)
            if old is not None:
                _container_cache_bytes -= len(old)
            _container_cache[key] = raw
            _container_cache_bytes += len(raw)
            while (len(_container_cache) > _CONTAINER_CACHE_MAX_ENTRIES
                   or _container_cache_bytes > _CONTAINER_CACHE_MAX_BYTES):
                _evicted_key, evicted = _container_cache.popitem(last=False)
                _container_cache_bytes -= len(evicted)
    return raw


def _pack_masks(entries: dict[str, bytes]) -> bytes:
    index: dict[str, list[int]] = {}
    payload = bytearray()
    for key in sorted(entries):
        raw = entries[key]
        index[key] = [len(payload), len(raw)]
        payload.extend(raw)
    index_bytes = __import__("json").dumps(
        {"v": 1, "entries": index}, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return _PACK_MAGIC + len(index_bytes).to_bytes(4, "big") + index_bytes + bytes(payload)


def _read_packed_mask(container: bytes, entry_key: str) -> bytes | None:
    if len(container) < len(_PACK_MAGIC) + 4 or not container.startswith(_PACK_MAGIC):
        return None
    index_len = int.from_bytes(container[len(_PACK_MAGIC):len(_PACK_MAGIC) + 4], "big")
    index_end = len(_PACK_MAGIC) + 4 + index_len
    if index_end > len(container):
        return None
    try:
        index = __import__("json").loads(container[len(_PACK_MAGIC) + 4:index_end].decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    entries = index.get("entries") if isinstance(index, dict) else None
    if not isinstance(entries, dict):
        return None
    span = entries.get(entry_key)
    if not isinstance(span, (list, tuple)) or len(span) != 2:
        return None
    try:
        offset, length = int(span[0]), int(span[1])
    except (TypeError, ValueError):
        return None
    start = index_end + offset
    if offset < 0 or length <= 0 or start + length > len(container):
        return None
    return container[start:start + length]


def _split_packed_ref(value: str) -> tuple[str, str] | None:
    """(path_ref, entry_key) for packed refs, else None."""
    if not is_mask_ref(value):
        return None
    path_part, sep, entry = value.rpartition("#")
    if not sep or not entry or not path_part.endswith(_PACK_SUFFIX):
        return None
    return path_part, entry


def _processed_root() -> Path:
    return PROCESSED_DIR.resolve()


def _validated_mask_path(value: str) -> Path | None:
    if not isinstance(value, str) or not value.startswith(MASK_REF_PREFIX):
        return None
    rel = value[len(MASK_REF_PREFIX):].strip()
    if not rel:
        return None
    try:
        candidate = (_processed_root() / Path(rel)).resolve()
        if not candidate.is_relative_to(_processed_root()):
            return None
    except (OSError, RuntimeError, ValueError):
        return None
    return candidate


def is_mask_ref(value) -> bool:
    return isinstance(value, str) and value.startswith(MASK_REF_PREFIX)


def decode_mask_value(value) -> np.ndarray | None:
    if not value:
        return None

    raw: bytes
    if is_mask_ref(value):
        packed = _split_packed_ref(value)
        path = _validated_mask_path(packed[0] if packed else value)
        if path is None or not path.is_file() or path.is_symlink():
            return None
        if packed is not None:
            container = _read_container_bytes(path)
            raw = _read_packed_mask(container, packed[1]) if container else None
            if raw is None:
                return None
        else:
            try:
                raw = path.read_bytes()
            except OSError:
                return None
    elif isinstance(value, str):
        try:
            raw = base64.b64decode("".join(value.split()), validate=True)
        except (ValueError, TypeError, binascii.Error):
            return None
    else:
        return None

    if not raw:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    mask = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.ndim != 2:
        return None
    return mask


def _mask_raw_bytes(value) -> bytes | None:
    """Raw PNG bytes for a mask value in any stored form."""
    if is_mask_ref(value):
        packed = _split_packed_ref(value)
        path = _validated_mask_path(packed[0] if packed else value)
        if path is None or not path.is_file() or path.is_symlink():
            return None
        if packed is not None:
            container = _read_container_bytes(path)
            raw = _read_packed_mask(container, packed[1]) if container else None
        else:
            try:
                raw = path.read_bytes()
            except OSError:
                return None
        if not raw:
            return None
        arr = np.frombuffer(raw, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        return raw if decoded is not None and decoded.ndim == 2 else None
    return _legacy_png_bytes(value)


def _legacy_png_bytes(value) -> bytes | None:
    if not isinstance(value, str) or not value or is_mask_ref(value):
        return None
    try:
        raw = base64.b64decode("".join(value.split()), validate=True)
    except (ValueError, TypeError, binascii.Error):
        return None
    if not raw:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if decoded is None or decoded.ndim != 2:
        return None
    return raw


def _ref_for_path(path: Path) -> str:
    relative = path.resolve().relative_to(_processed_root())
    return MASK_REF_PREFIX + relative.as_posix()


def _safe_box_id(box: dict, fallback_index: int) -> str:
    raw = str(box.get("id") or f"box_{fallback_index:04d}")
    safe = _SAFE_ID_RE.sub("_", raw).strip("._")
    return (safe or f"box_{fallback_index:04d}")[:128]


def externalize_page_masks(
    processed_dir: Path,
    page_index: int,
    boxes: list[dict],
    *,
    created_paths: set[Path] | None = None,
) -> int:
    """Pack every box mask on the page into one container file.

    Reads raw PNG bytes from any stored form (base64, legacy sidecar
    ref, packed ref), builds a deterministic container, writes it
    atomically, and rewrites refs. Returns the number of refs packed.
    """
    try:
        chapter_dir = processed_dir.resolve()
        if not chapter_dir.is_relative_to(_processed_root()):
            return 0
    except (OSError, RuntimeError, ValueError):
        return 0

    entries: dict[str, bytes] = {}
    assignments: list[tuple[dict, str, str]] = []  # (box, key, entry_key)
    for fallback_index, box in enumerate(boxes):
        if not isinstance(box, dict):
            continue
        for key in _MASK_KEYS:
            value = box.get(key)
            if not value:
                continue
            raw = _mask_raw_bytes(value)
            if raw is None:
                # Preserve existing value on transient/unreadable mask rather than wiping it.
                continue
            entry_key = (
                f"{_safe_box_id(box, fallback_index)}.{key}."
                f"{hashlib.sha256(raw).hexdigest()[:16]}"
            )
            entries[entry_key] = raw
            assignments.append((box, key, entry_key))
    if not entries:
        return 0

    masks_root = processed_dir / "masks"
    tmp_path = None
    try:
        if masks_root.is_symlink():
            raise OSError("Refusing to write masks through a symlink")
        masks_root.mkdir(parents=True, exist_ok=True)
        if not masks_root.resolve().is_relative_to(chapter_dir):
            raise OSError("Mask directory escapes the chapter directory")
        container = _pack_masks(entries)
        digest = hashlib.sha256(container).hexdigest()[:32]
        final_path = masks_root / f"page_{int(page_index):03d}.{digest}{_PACK_SUFFIX}"
        if final_path.exists():
            reusable = (
                not final_path.is_symlink()
                and final_path.is_file()
                and final_path.read_bytes() == container
            )
            if not reusable:
                final_path = masks_root / (
                    f"page_{int(page_index):03d}.{digest}.{uuid.uuid4().hex[:8]}{_PACK_SUFFIX}"
                )
        if not final_path.exists():
            tmp_path = masks_root / f".page_{int(page_index):03d}.{uuid.uuid4().hex[:10]}.tmp{_PACK_SUFFIX}"
            with open(tmp_path, "wb") as fh:
                fh.write(container)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, final_path)
            tmp_path = None
            if created_paths is not None:
                created_paths.add(final_path.resolve())
        base_ref = _ref_for_path(final_path)
        for box, key, entry_key in assignments:
            box[key] = f"{base_ref}#{entry_key}"
        return len(assignments)
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning(
            "Could not pack masks for page {}: {}", page_index, exc)
        try:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        return 0


def prune_page_masks(
    processed_dir: Path,
    page_index: int,
    boxes: list[dict],
) -> int:
    """Remove mask files no live ref points at (packed + legacy)."""
    try:
        chapter_dir = processed_dir.resolve()
        if not chapter_dir.is_relative_to(_processed_root()):
            return 0
    except (OSError, RuntimeError, ValueError):
        return 0

    masks_root = processed_dir / "masks"
    if masks_root.is_symlink() or not masks_root.is_dir():
        return 0

    live_paths: set[Path] = set()
    for box in boxes:
        if not isinstance(box, dict):
            continue
        for key in _MASK_KEYS:
            value = box.get(key)
            packed = _split_packed_ref(value) if isinstance(value, str) else None
            existing = _validated_mask_path(packed[0] if packed else value)
            if existing is not None and existing.is_file() and not existing.is_symlink():
                live_paths.add(existing)

    removed = 0
    page_prefix = f"page_{int(page_index):03d}"
    candidates: list[Path] = list(masks_root.glob(f"{page_prefix}.*{_PACK_SUFFIX}"))
    legacy_dir = masks_root / page_prefix
    if legacy_dir.is_dir() and not legacy_dir.is_symlink():
        candidates.extend(legacy_dir.glob("*.png"))
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
            if resolved not in live_paths and not candidate.is_symlink():
                candidate.unlink()
                removed += 1
        except OSError:
            continue
    try:
        if legacy_dir.is_dir() and not any(legacy_dir.iterdir()):
            legacy_dir.rmdir()
    except OSError:
        pass
    try:
        if masks_root.is_dir() and not any(masks_root.iterdir()):
            masks_root.rmdir()
    except OSError:
        pass
    return removed
