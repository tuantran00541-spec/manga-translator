"""Conservative, local context selection. Never changes source objects or memory.

Only trim large historical name/term lists with positive lexical evidence.
Address forms, characters, notes, chapter glossary and manual entries are
protected. A weak OCR hint is not evidence that an entity is absent.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

MIN_LIST_SIZE = 40
MIN_EXACT_ANCHORS = 2
MAX_FUZZY_HINT_CHARS = 4000
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_EAST_ASIAN = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def normalize(value) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value or "")).casefold().split())


def _has_cjk(text: str) -> bool:
    return bool(_EAST_ASIAN.search(text))


def _exact(term: str, texts: Iterable[str]) -> bool:
    if not term:
        return False
    if _has_cjk(term):
        return any(term in text or term.replace(" ", "") in text.replace(" ", "") for text in texts)
    pattern = re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)")
    return any(pattern.search(text) for text in texts)


def _one_edit(a: str, b: str) -> bool:
    """At most one substitution/insertion/deletion; no fuzzy APIs."""
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]


def _fuzzy(term: str, words: set[str], compact: list[str]) -> bool:
    if not term or len(term) > 80:
        return False
    if _has_cjk(term):
        needle = term.replace(" ", "")
        if len(needle) < 3:
            return False
        for text in compact:
            for size in (len(needle) - 1, len(needle), len(needle) + 1):
                if size <= len(text) and any(_one_edit(needle, text[i:i + size])
                                             for i in range(len(text) - size + 1)):
                    return True
        return False
    tokens = term.split()
    if len(tokens) != 1 or len(term) < 4:
        return False
    return any(_one_edit(term, word) for word in words if abs(len(term) - len(word)) <= 1)


def protected_glossary_sources(chapter: dict, manual_keys: dict | None) -> dict[str, set[str]]:
    """Keep chapter-specific entries and explicitly saved historical terms."""
    locks = manual_keys if isinstance(manual_keys, dict) else {}
    return {
        kind: {normalize(entry.get("source")) for entry in (chapter.get(kind) or [])
               if isinstance(entry, dict) and entry.get("source")}
        | {normalize(value) for value in (locks.get(kind) or []) if isinstance(value, str)}
        for kind in ("names", "terms")
    }


def select_context(settled: dict | None, recent: dict | None, objects: list[dict], *,
                   protected: dict[str, set[str]] | None = None,
                   full: bool = False) -> tuple[dict | None, dict | None]:
    if full or not isinstance(settled, dict) or not objects:
        return settled, recent
    glossary = settled.get("glossary")
    if not isinstance(glossary, dict):
        return settled, recent
    groups = {kind: glossary.get(kind) for kind in ("names", "terms")}
    if not any(isinstance(entries, list) and len(entries) > MIN_LIST_SIZE for entries in groups.values()):
        return settled, recent
    hints = [normalize(item.get("source_text") or item.get("source")) if isinstance(item, dict) else ""
             for item in objects]
    # Empty, punctuation-only, or excessively large input is not reliable evidence.
    if any(not any(ch.isalpha() for ch in hint) for hint in hints):
        return settled, recent
    if sum(map(len, hints)) > MAX_FUZZY_HINT_CHARS:
        return settled, recent
    anchors = {normalize(entry.get("source")) for entries in groups.values() if isinstance(entries, list)
               for entry in entries if isinstance(entry, dict)
               and len(normalize(entry.get("source"))) >= 3
               and _exact(normalize(entry.get("source")), hints)}
    if len(anchors) < MIN_EXACT_ANCHORS:
        return settled, recent

    recent = recent if isinstance(recent, dict) else {}
    history = [normalize(line.get(key)) for line in (recent.get("recent_lines") or [])
               if isinstance(line, dict) for key in ("source", "text", "speaker")]
    speakers = [normalize(item.get("speaker")) for item in objects if isinstance(item, dict)]
    # Names needed to interpret implicit speakers/listeners are always protected.
    identities = [normalize(entry.get("name")) for entry in (recent.get("characters") or [])
                  if isinstance(entry, dict)]
    for entries in (glossary.get("address"), recent.get("address")):
        identities.extend(normalize(entry.get(key)) for entry in (entries or [])
                          if isinstance(entry, dict) for key in ("from", "to"))
    context_text = hints + history + speakers + identities
    # Avoid expensive fuzzy scans over a huge memory. Keep full context instead.
    if sum(map(len, context_text)) > MAX_FUZZY_HINT_CHARS * 2:
        return settled, recent
    words = {word for text in context_text for word in _WORD.findall(text)}
    compact = [text.replace(" ", "") for text in context_text if _has_cjk(text)]
    trimmed = dict(glossary)
    for kind, entries in groups.items():
        if not isinstance(entries, list) or len(entries) <= MIN_LIST_SIZE:
            continue
        locked = (protected or {}).get(kind, set())
        kept = []
        for entry in entries:
            if not isinstance(entry, dict):
                kept.append(entry)
                continue
            source, target = normalize(entry.get("source")), normalize(entry.get("target"))
            # Short tokens (especially CJK), manual entries, and any relevant
            # source/target spelling survive. Multiword Latin phrases are
            # conservatively retained because OCR may split them.
            if (not source or len(source) <= 3 or source in locked
                    or (" " in source and not _has_cjk(source))
                    or any(_exact(term, context_text) or _fuzzy(term, words, compact)
                           for term in (source, target) if term)):
                kept.append(entry)
        trimmed[kind] = kept
    return {**settled, "glossary": trimmed}, recent
