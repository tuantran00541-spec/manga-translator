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

from app.translation import genre_menus as _genre_menus

GENRE_MENUS = _genre_menus.GENRE_MENUS
GENRE_DESCRIPTIONS = _genre_menus.GENRE_DESCRIPTIONS
SETTING_TO_GENRE = _genre_menus.SETTING_TO_GENRE
parse_genre = _genre_menus.parse_genre
select_genre = _genre_menus.select_genre
menu_block = _genre_menus.menu_block
system_prompt = _prompts.system_prompt
text_system_prompt = _prompts.text_system_prompt

import threading
from collections.abc import Mapping


MAX_NOTES_CHARS = 1500
MAX_CHARACTERS = 80
MAX_ADDRESS_PAIRS = 120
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
        self._lock = threading.Lock()

    def settled(self) -> dict:
        return {**({"glossary": self.glossary} if self.glossary else {}), **({"story_notes": self.notes} if self.notes else {})}

    def snapshot(self, settled: bool = True) -> dict:
        with self._lock:
            return {
                **(self.settled() if settled else {}),
                "characters": [{"name": name, "note": note} for name, note in self.characters.items()],
                "address": [{"from": a, "to": b, **terms} for (a, b), terms in self.address.items()],
            }

    def character_notes(self) -> dict[str, str]:
        with self._lock:
            return dict(self.characters)

    def seed_characters(self, entries, *, require_note: bool = False) -> None:
        """Merge prior-known characters with caps and cleaning.

        Series entries may carry an empty note (series clean() keeps them);
        director entries historically required a note, hence ``require_note``.
        Seeding overwrites the current note.
        """
        if isinstance(entries, Mapping):
            raw_items = entries.items()
        else:
            raw_items = (
                (entry.get("name"), entry.get("note"))
                for entry in entries or []
                if isinstance(entry, Mapping)
            )
        with self._lock:
            for raw_name, raw_note in raw_items:
                name = _clean(raw_name)
                note = _clean(raw_note, MAX_LINE_CHARS)
                if not name or (require_note and not note):
                    continue
                if name not in self.characters and len(self.characters) >= MAX_CHARACTERS:
                    continue
                self.characters[name] = note

    def seed_address(self, entries) -> None:
        """Merge prior-known address pairs with caps and cleaning.

        Seeding overwrites the current terms for a pair.
        """
        if isinstance(entries, Mapping):
            raw_items = entries.items()
        else:
            raw_items = (
                ((entry.get("from"), entry.get("to")), {key: entry.get(key) for key in ("self", "other")})
                for entry in entries or []
                if isinstance(entry, Mapping)
            )
        with self._lock:
            for raw_pair, raw_terms in raw_items:
                pair, terms = self._seed_address_entry(raw_pair, raw_terms)
                if pair is None:
                    continue
                if pair not in self.address and len(self.address) >= MAX_ADDRESS_PAIRS:
                    continue
                self.address[pair] = dict(terms)

    @staticmethod
    def _seed_address_entry(raw_pair, raw_terms):
        if isinstance(raw_pair, (tuple, list)) and len(raw_pair) == 2:
            frm, to = _clean(raw_pair[0]), _clean(raw_pair[1])
            terms_source = raw_terms
        elif isinstance(raw_pair, str) and "->" in raw_pair:
            parts = raw_pair.split("->", 1)
            frm, to = _clean(parts[0]), _clean(parts[1])
            terms_source = raw_terms
        else:
            return None, {}
        if not frm or not to:
            return None, {}
        if isinstance(terms_source, Mapping):
            terms = {key: _clean(terms_source.get(key)) for key in ("self", "other") if _clean(terms_source.get(key))}
        elif isinstance(terms_source, str):
            r_text = terms_source.strip()
            sep = "/" if "/" in r_text else ("-" if "-" in r_text else None)
            if sep is None:
                return None, {}
            slf, oth = (part.strip() for part in r_text.split(sep, 1))
            terms = {"self": _clean(slf), "other": _clean(oth)}
        else:
            terms = {}
        if not (terms.get("self") or terms.get("other")):
            return None, {}
        return (frm, to), terms

