from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.config import DEFAULT_FONT

__all__ = [
    "FontCatalog",
    "FontNotFoundError",
    "FontRecord",
    "ZERO_FONT_SCHEME",
    "ZERO_FONT_SPEC",
    "is_zero_font_spec",
    "list_font_records",
    "load_font_catalog",
    "resolve_font_id",
]

ZERO_FONT_SCHEME = "zero-font://"
ZERO_FONT_SPEC = "zero-font://auto"
_ZERO_FONT_SFX_SPEC = "zero-font://sfx"


def is_zero_font_spec(spec: str | Path | None) -> bool:
    return str(spec or "").startswith(ZERO_FONT_SCHEME)


class FontNotFoundError(ValueError):
    pass


@dataclass(frozen=True)
class FontRecord:
    id: str
    name: str
    path: Path
    category: str
    tags: tuple[str, ...]
    vietnamese: bool
    license: str
    license_file: str
    source_url: str
    default_rank: int

    def as_dict(self, root: Path | None = None) -> dict[str, Any]:
        display_path = self.path
        if root is not None:
            try:
                display_path = self.path.relative_to(root)
            except ValueError:
                display_path = self.path
        return {
            "id": self.id,
            "name": self.name,
            "path": display_path.as_posix(),
            "category": self.category,
            "tags": list(self.tags),
            "vietnamese": self.vietnamese,
            "license": self.license,
            "license_file": self.license_file,
            "source_url": self.source_url,
            "default_rank": self.default_rank,
        }


@dataclass(frozen=True)
class FontCatalog:
    root: Path
    records: tuple[FontRecord, ...]
    aliases: dict[str, Path]

    def resolve(self, font_id: str | None) -> Path | str:
        requested = str(font_id or "default").strip()
        req_lower = requested.lower()
        if is_zero_font_spec(requested):
            return req_lower
        if not requested or req_lower in {"default", "zero-font.auto", "zero-font", "zero_font"}:
            return ZERO_FONT_SPEC
        if req_lower == "zero-font.sfx":
            return _ZERO_FONT_SFX_SPEC

        record = next((item for item in self.records if item.id == requested), None)
        if record is not None:
            return record.path

        alias_key = requested.lower()
        if alias_key in self.aliases:
            return self.aliases[alias_key]
        raise FontNotFoundError(f"Unknown font id: {requested}")

    def records_as_dicts(self) -> list[dict[str, Any]]:
        return [record.as_dict(self.root) for record in self.records]


def _catalog_path() -> Path:
    return DEFAULT_FONT.parent / "font_catalog.json"


def _safe_font_path(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    root_resolved = root.resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError(f"Font catalog path escapes font root: {relative}")
    return candidate


def font_file_revision(path: Path | str) -> tuple:
    path = Path(path)
    try:
        st = path.stat()
        return (str(path.resolve()), st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    except OSError:
        return (str(path), None)


def load_font_catalog() -> FontCatalog:
    root = DEFAULT_FONT.parent
    return _load_font_catalog(root, font_file_revision(_catalog_path()), font_file_revision(root))


@lru_cache(maxsize=4)
def _load_font_catalog(root: Path, catalog_revision: tuple, directory_revision: tuple) -> FontCatalog:
    # Revision arguments deliberately participate in the cache key.
    catalog_path = root / "font_catalog.json"
    records: list[FontRecord] = []
    if catalog_path.is_file():
        payload = json.loads(catalog_path.read_text(encoding="utf-8"))
        for item in payload.get("records", []):
            path = _safe_font_path(root, str(item["path"]))
            records.append(
                FontRecord(
                    id=str(item["id"]),
                    name=str(item.get("name") or item["id"]),
                    path=path,
                    category=str(item.get("category") or "other"),
                    tags=tuple(str(tag) for tag in item.get("tags", [])),
                    vietnamese=bool(item.get("vietnamese", False)),
                    license=str(item.get("license") or "unknown"),
                    license_file=str(item.get("license_file") or ""),
                    source_url=str(item.get("source_url") or ""),
                    default_rank=int(item.get("default_rank", len(records))),
                )
            )

    aliases: dict[str, Path] = {}
    for path in root.glob("*.[tT][tT][fF]"):
        aliases.setdefault(path.stem.lower(), path.resolve())
        aliases.setdefault(path.name.lower(), path.resolve())
    aliases["default"] = DEFAULT_FONT.resolve()

    return FontCatalog(
        root=root.resolve(),
        records=tuple(sorted(records, key=lambda record: record.default_rank)),
        aliases=aliases,
    )


load_font_catalog.cache_clear = _load_font_catalog.cache_clear


_font_library_revision_cache: dict[tuple, tuple] = {}


def font_library_revision() -> tuple:
    # Memoized on the catalog + font-directory revisions (the same key
    # load_font_catalog uses): per-page render-signature probes must not
    # re-stat every font file. An in-place font content edit that keeps
    # name/size/mtime identical is not a supported mutation path.
    key = (font_file_revision(_catalog_path()), font_file_revision(DEFAULT_FONT.parent),
           font_file_revision(DEFAULT_FONT))
    cached = _font_library_revision_cache.get(key)
    if cached is not None:
        return cached
    catalog = load_font_catalog()
    paths = {DEFAULT_FONT, *(record.path for record in catalog.records), *catalog.aliases.values()}
    revision = (font_file_revision(_catalog_path()),
                tuple((str(record.id), str(record.path)) for record in catalog.records),
                tuple(font_file_revision(path) for path in sorted(paths)))
    _font_library_revision_cache.clear()
    _font_library_revision_cache[key] = revision
    return revision


def resolve_font_id(font_id: str | None) -> Path | str:
    return load_font_catalog().resolve(font_id)


def list_font_records() -> list[dict[str, Any]]:
    return load_font_catalog().records_as_dicts()
