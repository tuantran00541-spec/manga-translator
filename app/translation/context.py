from __future__ import annotations

from app.translation.prompts import (CONTAINERS, TYPOGRAPHY_ROLES, SETTING_REGISTERS, SETTING_DESCRIPTIONS,
    _GENERAL_REGISTER, _TASK, _TEXT_TASK, _OUTPUT, _TEXT_OUTPUT,
    _VIETNAMESE, _VIETNAMESE_CORE, _VIETNAMESE_VISION_ADDON,
    parse_setting, setting_register, setting_question, system_prompt, text_system_prompt)

import threading
from collections import deque


MAX_NOTES_CHARS = 1500
MAX_CHARACTERS = 40
MAX_ADDRESS_PAIRS = 80
RECENT_LINES = 12
MAX_FIELD_CHARS = 80
MAX_LINE_CHARS = 160


def _clean(value, limit: int = MAX_FIELD_CHARS) -> str:
    text = " ".join(str(value or "").split())
    return text[:limit]


class ChapterMemory:
    def __init__(self, notes: str = "", glossary: dict | None = None):
        self.notes = _clean(notes, MAX_NOTES_CHARS)
        self.glossary = glossary or {}
        self.characters: dict[str, str] = {}
        self.address: dict[tuple[str, str], dict[str, str]] = {}
        self.recent: deque[dict] = deque(maxlen=RECENT_LINES)
        self._lock = threading.Lock()

    def settled(self) -> dict:
        return {**({"glossary": self.glossary} if self.glossary else {}), **({"story_notes": self.notes} if self.notes else {})}

    def snapshot(self, settled: bool = True) -> dict:
        with self._lock:
            return {
                **(self.settled() if settled else {}),
                "characters": [{"name": name, "note": note} for name, note in self.characters.items()],
                "address": [{"from": a, "to": b, **terms} for (a, b), terms in self.address.items()],
                "recent_lines": list(self.recent),
            }

    def update(self, slice_number: int, data: dict, translations: dict[str, str], order: list[str]) -> None:
        speakers = data.get("speakers") if isinstance(data.get("speakers"), dict) else {}
        sources = {str(entry.get("id")): entry.get("source") for entry in data.get("translations") or []
                   if isinstance(entry, dict) and isinstance(entry.get("source"), str)}
        with self._lock:
            for entry in data.get("characters") or []:
                if not isinstance(entry, dict):
                    continue
                name = _clean(entry.get("name"))
                if not name or (name not in self.characters and len(self.characters) >= MAX_CHARACTERS):
                    continue
                note = _clean(entry.get("note"), MAX_LINE_CHARS)
                self.characters[name] = note or self.characters.get(name, "")
            for entry in data.get("address") or []:
                if not isinstance(entry, dict):
                    continue
                pair = (_clean(entry.get("from")), _clean(entry.get("to")))
                if not all(pair) or (pair not in self.address and len(self.address) >= MAX_ADDRESS_PAIRS):
                    continue
                terms = {key: _clean(entry.get(key)) for key in ("self", "other") if _clean(entry.get(key))}
                if terms:
                    self.address[pair] = {**self.address.get(pair, {}), **terms}
            recent = list(self.recent)
            for item_id in order:
                text = translations.get(item_id)
                if text:
                    recent.append({
                        "slice": slice_number,
                        "speaker": _clean(speakers.get(item_id)) or "?",
                        **({"source": _clean(sources[item_id], MAX_LINE_CHARS)} if sources.get(item_id) else {}),
                        "text": _clean(text, MAX_LINE_CHARS),
                    })
            # Retain the latest narrative slices, not the latest completed requests.
            self.recent = deque(sorted(recent, key=lambda line: line["slice"])[-RECENT_LINES:],
                                maxlen=RECENT_LINES)


class DeferredChapterMemory:
    """Buffer chapter-memory updates until the translations they describe are committed.

    The vision translator used to write into the shared ChapterMemory as soon
    as the model answered, while the manifest commit happened later and could
    still be rejected (stale objects, preserved regions). The next request then
    received context for translations that were never accepted.
    """

    def __init__(self, memory: ChapterMemory):
        self._memory = memory
        self._pending: list[tuple] = []
        self._lock = threading.Lock()

    def settled(self) -> dict:
        return self._memory.settled()

    def snapshot(self, settled: bool = True) -> dict:
        return self._memory.snapshot(settled)

    def update(self, slice_number: int, data: dict, translations: dict[str, str], order: list[str]) -> None:
        with self._lock:
            self._pending.append((slice_number, data, dict(translations or {}), list(order or [])))

    def commit(self, accepted: dict[int, set[str]] | None = None) -> None:
        """Only learn lines whose exact object IDs survived the manifest commit.

        Unattributed character/address claims are safe to teach only when the
        complete response was accepted, not when a partial batch succeeded.
        """
        with self._lock:
            pending, self._pending = self._pending, []
        complete = accepted is None or all(
            set(order) <= accepted.get(slice_number, set()) and set(order) <= translations.keys()
            for slice_number, _data, translations, order in pending
        )
        for slice_number, data, translations, order in sorted(pending, key=lambda args: args[0]):
            allowed = set(order) if accepted is None else accepted.get(slice_number, set())
            kept = {key: value for key, value in translations.items() if key in allowed and value}
            if not kept:
                continue
            filtered = {**data, "translations": [
                entry for entry in data.get("translations") or []
                if isinstance(entry, dict) and str(entry.get("id")) in kept
            ]}
            if not complete:
                filtered.pop("characters", None)
                filtered.pop("address", None)
            self._memory.update(slice_number, filtered, kept, [key for key in order if key in kept])

    def rollback(self) -> None:
        with self._lock:
            self._pending.clear()
