"""Conservative, local context prioritization for series memory.

Entries evidenced in the current chapter script rank first; the rest keep
their order up to the caller's caps. A weak OCR hint is not evidence that
an entity is absent.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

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


_GENERIC_CHAR_TOKENS: frozenset[str] = frozenset({
    "lord", "lady", "king", "queen", "duke", "duchess", "prince", "princess",
    "maid", "butler", "knight", "captain", "elder", "master", "boss", "guard",
    "teacher", "doctor", "student", "sister", "brother", "father", "mother",
})


def _term_relevant_to_script(
    term: str,
    script_texts: list[str],
    words: set[str],
    compact: list[str],
    *,
    allow_subtokens: bool = False,
) -> bool:
    norm = normalize(term)
    if not norm:
        return False
    if _exact(norm, script_texts) or _fuzzy(norm, words, compact):
        return True
    if allow_subtokens:
        tokens = [
            tok for tok in _WORD.findall(norm)
            if tok not in _GENERIC_CHAR_TOKENS and (len(tok) >= 2 if _has_cjk(tok) else len(tok) >= 4)
        ]
        if len(tokens) > 1:
            return any(_exact(tok, script_texts) or _fuzzy(tok, words, compact) for tok in tokens)
    return False


def prioritize_series_context(
    series_characters: dict | None,
    series_glossary: list | None,
    series_address: list | None,
    script_texts: Iterable[str],
    *,
    char_limit: int = 40,
    glossary_limit: int = 60,
    address_limit: int = 40,
) -> tuple[list[tuple[str, str]], list[dict], list[dict]]:
    """Prioritize series characters/glossary/address entries evidenced in the current chapter."""
    norm_scripts = [normalize(t) for t in script_texts if normalize(t)]
    words = {word for text in norm_scripts for word in _WORD.findall(text)}
    compact = [text.replace(" ", "") for text in norm_scripts if _has_cjk(text)]

    matched_chars: list[tuple[str, str]] = []
    other_chars: list[tuple[str, str]] = []
    active_char_names: list[str] = []
    for k, v in (series_characters or {}).items():
        ks, vs = str(k).strip(), str(v).strip()
        if not ks or not vs:
            continue
        if norm_scripts and _term_relevant_to_script(ks, norm_scripts, words, compact, allow_subtokens=True):
            matched_chars.append((ks, vs))
            active_char_names.append(normalize(ks))
        else:
            other_chars.append((ks, vs))
    selected_chars = (matched_chars + other_chars)[:char_limit]

    matched_gloss: list[dict] = []
    other_gloss: list[dict] = []
    for entry in (series_glossary or []):
        if not isinstance(entry, dict):
            continue
        src = str(entry.get("source") or "").strip()
        tgt = str(entry.get("target") or "").strip()
        if not src or not tgt:
            continue
        if norm_scripts and _term_relevant_to_script(src, norm_scripts, words, compact):
            matched_gloss.append(entry)
        else:
            other_gloss.append(entry)
    selected_gloss = (matched_gloss + other_gloss)[:glossary_limit]

    matched_addr: list[dict] = []
    other_addr: list[dict] = []
    selected_char_set = {normalize(k) for k, _ in selected_chars}
    for entry in (series_address or []):
        if not isinstance(entry, dict):
            continue
        frm = str(entry.get("from") or "").strip()
        to = str(entry.get("to") or "").strip()
        slf = str(entry.get("self") or "").strip()
        oth = str(entry.get("other") or "").strip()
        if not (frm and to and (slf or oth)):
            continue
        frm_n, to_n = normalize(frm), normalize(to)
        evidenced = (
            (frm_n in active_char_names or to_n in active_char_names)
            or (frm_n in selected_char_set and to_n in selected_char_set)
            or (norm_scripts and (
                _term_relevant_to_script(frm, norm_scripts, words, compact)
                or _term_relevant_to_script(to, norm_scripts, words, compact)
            ))
        )
        if evidenced:
            matched_addr.append(entry)
        else:
            other_addr.append(entry)
    selected_addr = (matched_addr + other_addr)[:address_limit]

    return selected_chars, selected_gloss, selected_addr

