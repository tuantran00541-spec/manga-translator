from __future__ import annotations

from app.translation import prompts as _prompts

CONTAINERS = _prompts.CONTAINERS
TYPOGRAPHY_ROLES = _prompts.TYPOGRAPHY_ROLES
SETTING_REGISTERS = _prompts.SETTING_REGISTERS
SETTING_DESCRIPTIONS = _prompts.SETTING_DESCRIPTIONS
_GENERAL_REGISTER = _prompts._GENERAL_REGISTER
_TASK = _prompts._TASK
_TEXT_TASK = _prompts._TEXT_TASK
_OUTPUT = _prompts._OUTPUT
_TEXT_OUTPUT = _prompts._TEXT_OUTPUT
_VIETNAMESE = _prompts._VIETNAMESE
_VIETNAMESE_CORE = _prompts._VIETNAMESE_CORE
_VIETNAMESE_VISION_ADDON = _prompts._VIETNAMESE_VISION_ADDON
parse_setting = _prompts.parse_setting
setting_register = _prompts.setting_register
setting_question = _prompts.setting_question
system_prompt = _prompts.system_prompt
text_system_prompt = _prompts.text_system_prompt

import threading
from collections import deque

from app.translation.retrieval import select_context


MAX_NOTES_CHARS = 1500
MAX_CHARACTERS = 40
MAX_ADDRESS_PAIRS = 80
RECENT_LINES = 24
MAX_FIELD_CHARS = 80
MAX_LINE_CHARS = 160


def _clean(value, limit: int = MAX_FIELD_CHARS) -> str:
    text = " ".join(str(value or "").split())
    return text[:limit]


class ChapterMemory:
    def __init__(self, notes: str = "", glossary: dict | None = None, *,
                 protected_sources: dict[str, set[str]] | None = None):
        self.notes = _clean(notes, MAX_NOTES_CHARS)
        self.glossary = glossary or {}
        self.characters: dict[str, str] = {}
        self.address: dict[tuple[str, str], dict[str, str]] = {}
        self.recent: deque[dict] = deque(maxlen=RECENT_LINES)
        self._lock = threading.Lock()
        self._protected_sources = protected_sources or {}
        self._line_history: dict[int, dict[str, dict]] = {}
        self._line_ranks: dict[int, dict[str, int]] = {}
        self._character_history: dict[str, dict[int, str]] = {}
        self._address_history: dict[tuple[str, str], dict[int, dict]] = {}
        self._glossary_history: dict[tuple[str, str], tuple[int, dict]] = {}

    def _new_glossary(self, before=None):
        out = {"names": [], "terms": []}
        for (kind, _), (slice_number, entry) in self._glossary_history.items():
            if before is None or slice_number < before:
                out[kind].append(dict(entry))
        return out

    def learned_glossary(self):
        with self._lock:
            return self._new_glossary()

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

    def snapshot_for(self, slice_number: int | None, objects: list[dict], *, full: bool = False):
        """Atomic scene snapshot. Dynamic observations must predate the current slice."""
        with self._lock:
            if slice_number is None or slice_number <= 0:
                # Unknown ordering: keep canonical context, omit potentially future dialogue.
                limit = 0
            else:
                limit = slice_number
            characters = []
            for name, note in self.characters.items():
                history = self._character_history.get(name)
                if history is not None:
                    eligible = [idx for idx in history if idx < limit or idx == -1]
                    if not eligible:
                        continue
                    note = history[max(eligible)]
                characters.append({"name": name, "note": note})
            address = []
            for pair, forms in self.address.items():
                history = self._address_history.get(pair)
                if history is not None:
                    eligible = [idx for idx in history if idx < limit or idx == -1]
                    if not eligible:
                        continue
                    forms = {}
                    for idx in sorted(eligible):
                        forms.update(history[idx])
                address.append({"from": pair[0], "to": pair[1], **forms})
            lines = [line for idx in sorted(self._line_history) if 0 < idx < limit
                     for line in self._ordered_lines(idx)][-RECENT_LINES:]
            recent = {"characters": characters, "address": address, "recent_lines": lines}
            settled = self.settled()
            learned = self._new_glossary(limit)
            if any(learned.values()):
                glossary = dict(self.glossary)
                for kind, entries in learned.items():
                    glossary[kind] = list(glossary.get(kind) or []) + entries
                settled = {**settled, "glossary": glossary}
        return select_context(settled, recent, objects, protected=self._protected_sources, full=full)

    def _ordered_lines(self, slice_number: int) -> list[dict]:
        lines = self._line_history[slice_number]
        ranks = self._line_ranks.get(slice_number, {})
        return [lines[key] for key in sorted(lines, key=lambda key: ranks.get(key, 10**9))]

    def update(self, slice_number: int, data: dict, translations: dict[str, str], order: list[str]) -> None:
        item_speakers = {
            str(entry.get("id")): entry.get("speaker")
            for entry in data.get("translations") or []
            if isinstance(entry, dict) and isinstance(entry.get("speaker"), str) and entry["speaker"].strip()
        }
        top_speakers = data.get("speakers") if isinstance(data.get("speakers"), dict) else {}
        speakers = {**item_speakers, **top_speakers}
        sources = {str(entry.get("id")): entry.get("source") for entry in data.get("translations") or []
                   if isinstance(entry, dict) and isinstance(entry.get("source"), str)}
        with self._lock:
            from app.security import contains_secret_token
            updates = data.get("glossary_updates")
            if isinstance(updates, list):
                for entry in updates[:6]:
                    if not isinstance(entry, dict):
                        continue
                    kind = entry.get("kind")
                    oid = str(entry.get("id"))
                    source = _clean(entry.get("source"))
                    target = _clean(entry.get("target"))
                    if kind not in ("names", "terms") or not source or not target or oid not in translations:
                        continue
                    if contains_secret_token(source + " " + target):
                        continue
                    if source.casefold() not in _clean(sources.get(oid), 4000).casefold() or target.casefold() not in _clean(translations[oid], 4000).casefold():
                        continue
                    key = (kind, source.casefold())
                    if any(_clean(e.get("source")).casefold() == key[1] for e in self.glossary.get(kind) or [] if isinstance(e, dict)):
                        continue
                    if key not in self._glossary_history and len(self._glossary_history) < 80:
                        self._glossary_history[key] = (slice_number, {"source": source, "target": target})
            for entry in data.get("characters") or []:
                if not isinstance(entry, dict):
                    continue
                name = _clean(entry.get("name"))
                if not name or (name not in self.characters and len(self.characters) >= MAX_CHARACTERS):
                    continue
                note = _clean(entry.get("note"), MAX_LINE_CHARS)
                history = self._character_history.setdefault(name, {-1: self.characters[name]} if name in self.characters else {})
                if note or slice_number not in history:
                    earlier = [idx for idx in history if idx < slice_number]
                    history[slice_number] = note or (history[max(earlier)] if earlier else "")
                self.characters[name] = history[max(history)]
            for entry in data.get("address") or []:
                if not isinstance(entry, dict):
                    continue
                pair = (_clean(entry.get("from")), _clean(entry.get("to")))
                if not all(pair) or (pair not in self.address and len(self.address) >= MAX_ADDRESS_PAIRS):
                    continue
                terms = {key: _clean(entry.get(key)) for key in ("self", "other") if _clean(entry.get(key))}
                if terms:
                    history = self._address_history.setdefault(pair, {-1: dict(self.address[pair])} if pair in self.address else {})
                    history[slice_number] = {**history.get(slice_number, {}), **terms}
                    merged = {}
                    for idx in sorted(history):
                        merged.update(history[idx])
                    self.address[pair] = merged
            for item_id in order:
                text = translations.get(item_id)
                if text:
                    line = {
                        "slice": slice_number,
                        "speaker": _clean(speakers.get(item_id)) or "?",
                        **({"source": _clean(sources[item_id], MAX_LINE_CHARS)} if sources.get(item_id) else {}),
                        "text": _clean(text, MAX_LINE_CHARS),
                    }
                    self._line_history.setdefault(slice_number, {})[item_id] = line
                    ranks = data.get("_reading_ranks") or {}
                    rank = ranks.get(item_id)
                    if type(rank) is int and rank >= 0:
                        self._line_ranks.setdefault(slice_number, {})[item_id] = rank
            # Keep compact accepted history for early-slice retries. Rebuild the
            # public window from unique IDs so retries never duplicate dialogue.
            recent = [line for idx in sorted(self._line_history)
                      for line in self._ordered_lines(idx)]
            self.recent = deque(recent[-RECENT_LINES:], maxlen=RECENT_LINES)


class DeferredChapterMemory:
    """Buffer chapter-memory updates until the translations they describe are committed.

    The vision translator used to write into the shared ChapterMemory as soon
    as the model answered, while the manifest commit happened later and could
    still be rejected (stale objects, preserved regions). The next request then
    received context for translations that were never accepted.
    """

    def __init__(self, memory: ChapterMemory, *, full_context: bool = False):
        self._memory = memory
        self._full_context = full_context
        self._pending: list[tuple] = []
        self._lock = threading.Lock()

    def settled(self) -> dict:
        return self._memory.settled()

    def snapshot(self, settled: bool = True) -> dict:
        return self._memory.snapshot(settled)

    def snapshot_for(self, slice_number: int | None, objects: list[dict], *, full: bool = False):
        return self._memory.snapshot_for(slice_number, objects, full=full or self._full_context)

    def update(self, slice_number: int, data: dict, translations: dict[str, str], order: list[str]) -> None:
        with self._lock:
            self._pending.append((slice_number, data, dict(translations or {}), list(order or [])))

    def commit(
        self,
        accepted: dict[int, set[str]] | None = None,
        *,
        settled_blank: dict[int, set[str]] | None = None,
    ) -> None:
        """Only learn lines whose exact object IDs survived the manifest commit.

        Unattributed character/address claims are safe to teach when no non-empty
        translation was rejected (intentionally blanked SFX/ads/duplicates do not
        invalidate batch-level character and pronoun memory).
        """
        with self._lock:
            pending, self._pending = self._pending, []
        if accepted is None:
            complete = True
        else:
            settled_map = settled_blank or {}
            complete = all(
                set(order) <= translations.keys()
                and all(
                    oid in accepted.get(slice_number, set())
                    or not translations.get(oid)
                    or oid in settled_map.get(slice_number, set())
                    for oid in order
                )
                for slice_number, _data, translations, order in pending
            )
        for slice_number, data, translations, order in sorted(pending, key=lambda args: args[0]):
            allowed = set(order) if accepted is None else accepted.get(slice_number, set())
            kept = {key: value for key, value in translations.items() if key in allowed and value}
            has_metadata = bool(complete and (data.get("characters") or data.get("address")))
            if not kept and not has_metadata:
                continue
            filtered = {**data, "translations": [
                entry for entry in data.get("translations") or []
                if isinstance(entry, dict) and str(entry.get("id")) in kept
            ]}
            filtered["glossary_updates"] = [e for e in data.get("glossary_updates") or []
                                            if isinstance(e, dict) and str(e.get("id")) in kept]
            if not complete:
                filtered.pop("characters", None)
                filtered.pop("address", None)
            self._memory.update(slice_number, filtered, kept, [key for key in order if key in kept])

    def rollback(self) -> None:
        with self._lock:
            self._pending.clear()
