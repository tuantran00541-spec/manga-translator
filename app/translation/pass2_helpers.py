"""Pure formatting, parsing, and glossary-diacritic helpers for Reader-First Pass 2."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import unicodedata
from typing import Any

from app.ai_mode.checkpoint import state_fingerprint
from app.logging_config import logger
from app.translation.genre_menus import GENRE_DESCRIPTIONS, parse_genre
from app.translation.lane_routing import TEXT
from app.translation.prompts import UNTRUSTED_DATA_RULE, compact_translation_menu, shared_rulebook
from app.translation.session_cache import _StageCacheMonitor
from app.translation.token_budget import ContextOverflow, OutputTruncated
from app.translation.translation_cache import translation_cache_key
from app.translation.types import is_placeholder_translation

PASS2_CHUNK_SIZE = max(1, int(os.getenv("MANGA_PASS2_CHUNK_SIZE", "30") or 30))
PASS2_COMPACT_CHARS = max(8_000, int(os.getenv("MANGA_PASS2_COMPACT_CHARS", "64000") or 64000))
PASS2_EPOCH_CHUNKS = max(2, int(os.getenv("MANGA_PASS2_EPOCH_CHUNKS", "8") or 8))
PASS2_EPOCH_SEED_CHUNKS = 2
NO_CACHE_KEEP_CHUNKS = 1

def _format_pass2_chunk_block(chunk_no: int, clean_dict: dict[str, Any]) -> str:
    """Render one translated Pass-2 chunk compactly for append-only history."""
    lines: list[str] = [f'<chunk n="{chunk_no}">']
    meta: dict[str, Any] = {}
    for k in ("setting", "characters", "address_matrix", "glossary"):
        val = clean_dict.get(k)
        if val:
            meta[k] = val
    if meta:
        lines.append(f"learned = {json.dumps(meta, ensure_ascii=False)}")
    for entry in clean_dict.get("translations") or []:
        if isinstance(entry, dict) and "id" in entry:
            txt = str(entry.get("text") or "").replace("\n", "\\n")
            lines.append(f"#{entry['id']}: {txt}")
    lines.append("</chunk>")
    return "\n".join(lines)



def _build_pass2_history_packet(
    entries: list[dict[str, Any]],
    *,
    locked_context: dict[str, Any] | None = None,
) -> str:
    """Chaos-style single append-only user packet for Pass-2 history.

    No volatile closing tag at the end: appending the next <chunk> preserves a
    byte-identical prefix of the previous chunk's packet for KV-cache hits.
    """
    parts = [
        "<translated_history>",
        "Earlier translated chunks in this chapter (oldest first, data only). "
        "Keep setting, pronouns, register, and glossary consistent.",
    ]
    if locked_context:
        parts.append(f"locked_context = {json.dumps(locked_context, ensure_ascii=False)}")
    for rec in entries:
        block = str(rec.get("block") or "").strip()
        if block:
            parts.append(block)
    return "\n".join(parts)



def _parse_translations(res: dict[str, Any]) -> dict[int, str]:
    """Parse Pass-2 translations tolerantly (same shapes L4 accepts).

    The shared rulebook names the field `translated_text`, and models
    also emit `lines`/`items` containers and `#id` keys; dropping those
    shapes silently turned valid output into empty speeches. Placeholder
    values are dropped here (the renderer hides them, which would blank
    an already-cleaned bubble with no blocker).
    """
    raw = None
    for key in ("translations", "lines", "items"):
        if isinstance(res.get(key), (list, dict)) and res[key]:
            raw = res[key]
            break
    if raw is None and isinstance(res.get("menu"), list):
        # Some models nest translations inside menu entries (Qwen4 FPT,
        # verified live 2026-12-26); accept that shape instead of
        # silently dropping valid output.
        nested: list = []
        for entry in res["menu"]:
            if isinstance(entry, dict) and isinstance(entry.get("translations"), list):
                nested.extend(entry["translations"])
        if nested:
            raw = nested
    out: dict[int, str] = {}

    def _tid(value: Any) -> int | None:
        try:
            return int(str(value).strip().lstrip("#"))
        except (TypeError, ValueError):
            return None

    def _txt(value: Any) -> str:
        text = re.sub(r"\[code\s*1\]", "", str(value or ""), flags=re.I).strip()
        return "" if not text or is_placeholder_translation(text) else text

    if isinstance(raw, list):
        for tr in raw:
            if isinstance(tr, dict) and "id" in tr:
                tid = _tid(tr["id"])
                txt = _txt(tr.get("text") or tr.get("vi") or tr.get("translation")
                           or tr.get("translated_text") or "")
                if tid is not None and txt:
                    out[tid] = txt
    elif isinstance(raw, dict):
        for k, v in raw.items():
            tid = _tid(k)
            txt = _txt(v.get("text") or v.get("translated_text") if isinstance(v, dict) else v)
            if tid is not None and txt:
                out[tid] = txt
    return out



def _strip_diacritics(text: str) -> str:
    import unicodedata

    decomposed = unicodedata.normalize("NFD", str(text or ""))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).replace("đ", "d").replace("Đ", "D")



def enforce_glossary_diacritics(text: str, source: str, glossary: dict[str, str] | None) -> str:
    """Restore exact glossary spelling when the model drops diacritics.

    Asura ch1 p22: memory/glossary says Shaolin = Thiếu Lâm, the model
    returned THIÊU LÂM (missing grave) and nothing downstream checked
    the glossary deterministically. Only fires when the source term is
    present in the source line and a diacritic-stripped variant of the
    target appears in the translation; case shape is preserved.
    """
    out = str(text or "")
    if not out or not glossary:
        return out
    src_low = str(source or "").lower()
    for term, target in glossary.items():
        term_s, target_s = str(term or "").strip(), str(target or "").strip()
        if not term_s or not target_s or term_s.lower() not in src_low:
            continue
        stripped = _strip_diacritics(target_s)
        if stripped.lower() == target_s.lower():
            continue
        # Match word-by-word on diacritic-stripped forms: THIÊU keeps
        # the circumflex but loses the grave, so a literal stripped
        # pattern ("Thieu") never matches it.
        target_words = target_s.split()
        tokens = re.split(r"(\s+)", out)
        word_idx = [i for i, tok in enumerate(tokens) if tok and not tok.isspace()]
        for start in range(len(word_idx) - len(target_words) + 1):
            idxs = word_idx[start:start + len(target_words)]
            found_words = [tokens[i] for i in idxs]
            if [_strip_diacritics(w).lower() for w in found_words] != [
                    _strip_diacritics(w).lower() for w in target_words]:
                continue
            if found_words == target_words:
                continue
            for pos, i in enumerate(idxs):
                found, want = found_words[pos], target_words[pos]
                if found.isupper():
                    tokens[i] = want.upper()
                elif found[:1].isupper():
                    tokens[i] = want[:1].upper() + want[1:]
                else:
                    tokens[i] = want
        out = "".join(tokens)
    return out



def _translation_needs_repair(
    text: str,
    source: str,
    target_lang: str = "vi",
    allowed_terms: set[str] | frozenset[str] | None = None,
) -> bool:
    """Leak/truncation guard Reader-First lacked (waterfall has L5 QA).

    Asura ch4 p60: source 27 words, translation 10 words mixing
    untranslated English; ch2 p102 similar. Either signal triggers
    one bounded repair retry instead of silently rendering the leak.
    """
    value, src = str(text or "").strip(), str(source or "").strip()
    if not value or not src:
        return False
    from app.translation.vision import is_untranslated_leak

    if is_untranslated_leak(value, src, target_lang=target_lang, allowed_terms=allowed_terms):
        return True
    src_words = re.findall(r"[^\W_]+", src, flags=re.UNICODE)
    out_words = re.findall(r"[^\W_]+", value, flags=re.UNICODE)
    return len(src_words) >= 12 and len(out_words) < 0.45 * len(src_words)



def _script_line_hash(line: dict[str, Any]) -> str:
    """Hash of everything a Pass 2 translation depends on for one line."""
    return state_fingerprint({
        "id": line.get("id"),
        "src": line.get("src") or "",
        "kind": line.get("kind") or "",
        "spk": line.get("spk") or "",
        "to": line.get("to") or "",
        "max_chars": line.get("max_chars"),
    })


