"""Semantic translation result cache (cache review 2026-12-21 P2-10).

Successful translations are cached by content, separate from job
checkpoints: checkpoints are deleted when a job completes, this cache is
not, so re-running a chapter skips AI calls for lines whose translation
inputs are unchanged. The key covers everything a translation depends on —
target language, normalized source text, kind, speaker/addressee, a digest
of the translation context (setting / characters / address matrix /
glossary / series memory), the character budget, the producing model, and
the prompt version — which itself hashes the shared rulebook for the
chapter's genre and comic format, so a genre/format change is a miss too.
Any of those changing is a miss by construction, so a stale-context
translation can never be served.

Entries are versioned (``TRANSLATION_CACHE_VERSION`` is part of every key),
TTL- and size-capped by the underlying store. Chunk-context entries store
the context a Pass 2 chunk established (learned glossary/characters/
address/setting) so a fully cached rerun rebuilds the same chapter context
instead of silently losing it.
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

from app.persistent_cache import ContentAddressedStore, canonical_json, content_key, get_store, sha256_hex

TRANSLATION_CACHE_VERSION = 1

_DEFAULT_MAX_BYTES = 64 * 1024 * 1024
_DEFAULT_TTL_S = 90 * 24 * 3600.0

_WS_RE = re.compile(r"\s+")


def normalize_source(text: Any) -> str:
    """Canonical source text for keying: NFC, whitespace-collapsed, stripped."""
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", str(text or ""))).strip()


def context_digest(context: dict[str, Any]) -> str:
    """Digest of everything contextual a translation depends on.

    Callers pass the context the model actually saw (setting, characters,
    address matrix, glossary incl. series memory, story notes). Canonical
    JSON makes dict ordering irrelevant; any value change changes the
    digest and therefore misses.
    """
    return sha256_hex(canonical_json(context or {}))


def translation_cache_key(
    *,
    target_lang: str,
    source_text: str,
    kind: str,
    spk: str,
    to: str,
    context_digest: str,
    max_chars: Any,
    prompt_version: str,
    model: str,
    source_lang: str = "",
    menu_hash: str = "",
) -> str:
    # Bug12: source language and the actual prompt-menu identity are part
    # of the key — same source string in another language, or under a
    # different genre menu, must miss instead of replaying.
    return content_key({
        "cache_version": TRANSLATION_CACHE_VERSION,
        "kind_of_entry": "translation",
        "target_lang": str(target_lang or "").strip().lower(),
        "source_lang": str(source_lang or "").strip().lower(),
        "menu_hash": str(menu_hash or ""),
        "source": normalize_source(source_text),
        "kind": str(kind or "").strip().lower(),
        "spk": str(spk or "").strip(),
        "to": str(to or "").strip(),
        "context_digest": str(context_digest or ""),
        "max_chars": max_chars,
        "prompt_version": str(prompt_version or ""),
        "model": str(model or "").strip(),
    })


def chunk_context_key(
    *,
    item_keys: list[str],
    context_digest: str,
    prompt_version: str,
    model: str,
) -> str:
    """Key for the context updates one translation chunk established."""
    return content_key({
        "cache_version": TRANSLATION_CACHE_VERSION,
        "kind_of_entry": "chunk_context",
        "item_keys": list(item_keys),
        "context_digest": str(context_digest or ""),
        "prompt_version": str(prompt_version or ""),
        "model": str(model or "").strip(),
    })


class TranslationCache:
    """JSON-payload facade over the content-addressed store."""

    def __init__(self, root: Path, *, max_bytes: int, ttl_s: float) -> None:
        self._store = ContentAddressedStore(Path(root), max_bytes=max_bytes, ttl_s=ttl_s)

    @classmethod
    def from_store(cls, store: ContentAddressedStore) -> "TranslationCache":
        obj = cls.__new__(cls)
        obj._store = store
        return obj

    def get(self, key: str) -> dict[str, Any] | None:
        """{"translation", "route", "created_at"} or None on miss."""
        raw = self._store.get(key)
        if raw is None:
            return None
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None
        if not isinstance(data, dict) or not str(data.get("translation") or "").strip():
            return None
        return data

    def put(self, key: str, translation: str, *, route: dict[str, Any] | None = None) -> bool:
        text = str(translation or "").strip()
        if not text:
            return False
        payload = canonical_json({
            "translation": text,
            "route": route or {},
            "created_at": time.time(),
        }).encode("utf-8")
        return self._store.put(key, payload, {"kind": "translation"})

    def get_chunk_context(self, key: str) -> dict[str, Any] | None:
        raw = self._store.get(key)
        if raw is None:
            return None
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def put_chunk_context(self, key: str, updates: dict[str, Any]) -> bool:
        payload = canonical_json(updates or {}).encode("utf-8")
        return self._store.put(key, payload, {"kind": "chunk_context"})


def get_translation_cache() -> TranslationCache | None:
    """Shared translation cache, or None when persistent caching is off."""
    store = get_store(
        "translation",
        max_bytes_env="MANGA_TRANSLATION_CACHE_MAX_BYTES",
        default_max_bytes=_DEFAULT_MAX_BYTES,
        ttl_env="MANGA_TRANSLATION_CACHE_TTL_S",
        default_ttl_s=_DEFAULT_TTL_S,
    )
    return TranslationCache.from_store(store) if store is not None else None
