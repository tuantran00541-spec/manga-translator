"""Pass 2 (Chapter-Level Translation) — Chaos 3-slot history, resilient halving, leak repair & diacritics."""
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



class Pass2Mixin:
    def _build_pass2_system_prompt(self, *, session: bool = False) -> str:
        return (
            f"You are an expert {self.target_lang_name} comic/manga translator. "
            "Follow the JSON output schema below exactly."
        )


    def _pass2_prompt_skeleton(self) -> str:
        return (
            f"You are an expert {self.target_lang_name} comic/manga translator.\n"
            "1. Follow the active genre menu strictly for `setting`, register, pronouns (`characters` and `address_matrix` as 'Speaker -> Listener': 'self/other'), and terminology.\n"
            "2. Translate EVERY item in `script` into natural, concise "
            f"{self.target_lang_name} matching `spk`, `to`, `kind`, and staying <= `max_chars` without dropping core meaning.\n"
            "3. Keep `ui`/`system` impersonal (never first-person). For ambiguous/neutral speaker or listener labels (without explicit female evidence), use gender-neutral address matching the active genre — never assume 'cô'/'chị'/'nàng'.\n"
            "4. Translate EVERY id given and never return an empty value or placeholder.\n"
            "5. When an item includes an `ocr` field, cross-check `src` against `ocr` (especially numbers, proper nouns, and unclear words) and translate the most accurate reading.\n"
        )


    @staticmethod
    def _pass2_output_schema(genre: str | None = None) -> str:
        g = str(genre or "").strip().lower()
        if g == "murim":
            example = (
                "@setting: murim\n"
                "@char: Chun = trưởng lão phái\n"
                "@addr: Chun -> Lin = ta/ngươi\n"
                "@term: sect = môn phái\n"
                "#901: Bản dịch dòng 901"
            )
        elif g == "royal-romance":
            example = (
                "@setting: court\n"
                "@char: Duke = công tước\n"
                "@addr: Aide -> Duke = thần/ngài\n"
                "@term: palace = hoàng cung\n"
                "#901: Bản dịch dòng 901"
            )
        else:
            example = (
                "@setting: modern\n"
                "@char: Min = nhân vật chính\n"
                "@addr: Min -> Jun = tôi/cậu\n"
                "@term: guild = bang hội\n"
                "#901: Bản dịch dòng 901"
            )
        return (
            "Return ONLY flat lines (no JSON, no markdown, no extra prose):\n"
            "@setting: <one key from {murim, cultivation, court, western, modern, game, scifi, military, horror, family}>\n"
            "@char: <Name> = <brief role>   (optional, only newly learned)\n"
            "@addr: <Speaker> -> <Listener> = <self>/<other>   (optional, only newly learned)\n"
            "@term: <source term> = <target term>   (optional, only newly learned)\n"
            "#<id>: <translation>   (one line for EVERY script id; use \\n for explicit line breaks)\n"
            f"Example:\n{example}\n\n"
        )


    def _pass2_static_prompt(self) -> str:
        return self._pass2_prompt_skeleton() + self._pass2_output_schema()


    def _pass2_prompt_version(self, genre: str | None = None, comic_format: str | None = None) -> str:
        """Prompt identity for semantic-cache keys.

        Hashes the shared rulebook (the static bulk of the Pass 2 prompt)
        so a rulebook edit busts cached translations automatically; bump
        the ``rf-pass2-v4`` prefix when the inline instruction skeleton in
        ``_translate_script_chunk`` changes. Genre and comic_format select
        different rulebook menus, so they are part of the identity: a
        cached line produced under one menu must never replay under
        another. (Setting is covered by the context digest.)
        """
        # Bug3: hash what the model actually receives — skeleton + schema +
        # compact menu carrying the genre menu — plus the shared rulebook.
        # Prefix bumped v3 -> v4: genre menu now reaches Pass 2, so every
        # pre-fix cached translation must miss.
        if not getattr(self, "target_lang_name", None):
            self.target_lang_name = str(getattr(self, "target_lang", "") or "")
        material = "\n".join([
            self._pass2_prompt_skeleton(),
            self._pass2_output_schema(),
            compact_translation_menu(
                self.target_lang, getattr(self, "target_lang_name", None),
                genre=genre, comic_format=comic_format, include_genre=True),
            shared_rulebook(
                self.target_lang, None, genre=genre, comic_format=comic_format,
                include_ingest_rules=False,
            ),
        ])
        digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:12]
        return f"rf-pass2-v5:{digest}"


    def _pass2_line_key(self, line: dict[str, Any], ctx_digest: str, model_id: str,
                        genre: str | None = None, comic_format: str | None = None) -> str:
        src_val = str(line.get("src") or "")
        ocr_val = str(line.get("ocr") or "").strip()
        combined_src = f"{src_val}\n[ocr:{ocr_val}]" if ocr_val else src_val
        return translation_cache_key(
            target_lang=self.target_lang,
            source_text=combined_src,
            kind=str(line.get("kind") or ""),
            spk=str(line.get("spk") or ""),
            to=str(line.get("to") or ""),
            context_digest=ctx_digest,
            max_chars=line.get("max_chars"),
            prompt_version=self._pass2_prompt_version(genre, comic_format),
            model=model_id,
            source_lang=str(getattr(self, "source_lang", "") or ""),
            menu_hash=hashlib.sha256(compact_translation_menu(
                self.target_lang, getattr(self, "target_lang_name", None),
                genre=genre, comic_format=comic_format, include_genre=True).encode("utf-8")).hexdigest()[:12],
        )


    def _translate_chunk_resilient(self, chunk, *, history: list[dict[str, Any]] | None = None, **kwargs):
        """Translate a chunk; split on ANY failure down to single lines.

        A provider 524 on a 30-line chunk used to drop the whole chunk,
        then one bounded rescue at the same size 524'd again and the
        lines stayed untranslated forever (Genius ch1: 18 lines, ch3: 5).
        Splitting to per-line calls deletes that acceptance path: a
        transient chunk failure can only lose a line if the single-line
        call itself fails.
        """
        try:
            return self._translate_script_chunk(chunk, history=history, **kwargs)
        except ContextOverflow:
            # L3: drop conversation turns / compacted history packet but RETAIN
            # frozen system/developer prompt — clearing system wholesale lost
            # the Pass-2 contract on the overflow retry.
            p2_state = getattr(self, "_pass2_state", None)
            dropped = False
            if isinstance(p2_state, dict) and p2_state.get("entries"):
                p2_state["entries"] = []
                p2_state["epoch_locked_ctx"] = None
                p2_state["overflow_reset"] = True
                p2_state["compactions"] = int(p2_state.get("compactions") or 0) + 1
                dropped = True
            if history and any(m.get("role") not in ("system", "developer") for m in history):
                history[:] = [m for m in history
                              if m.get("role") in ("system", "developer")]
                dropped = True
            if dropped:
                return self._translate_chunk_resilient(chunk, history=history, **kwargs)
            raise
        except Exception:
            if len(chunk) <= 1:
                raise
            mid = len(chunk) // 2
            merged: dict[str, Any] = {}
            trans: list[dict[str, Any]] = []
            usages: list[dict[str, Any]] = []
            failures: list[Exception] = []
            for part in (chunk[:mid], chunk[mid:]):
                try:
                    res, part_usages = self._translate_chunk_resilient(part, history=history, **kwargs)
                except Exception as exc:
                    # Keep the successful half's paid output; the failed
                    # half's lines stay missing and reach the rescue.
                    failures.append(exc)
                    continue
                if isinstance(res, dict):
                    for k, v in res.items():
                        if k != "translations":
                            merged.setdefault(k, v)
                    if isinstance(res.get("translations"), list):
                        trans.extend(res["translations"])
                usages.extend(part_usages)
            if failures and not trans:
                raise failures[0]
            merged["translations"] = trans
            return merged, usages


    def _classify_webtoon_genre(
        self,
        script_lines: list[dict[str, Any]],
        story_notes: str = "",
        series_title: str = "",
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Classify a webtoon's genre once from Pass-1 transcript before Pass-2 chunk 1."""
        non_empty = [
            f"{ln.get('spk') or '?'}: {ln.get('src') or ''}"
            for ln in script_lines
            if str(ln.get("src") or "").strip()
        ]
        head = non_empty[:45]
        tail_pool = non_empty[45:]
        if tail_pool:
            step = max(1, len(tail_pool) // 25)
            tail = tail_pool[::step][:25]
        else:
            tail = []
        sample = head + tail
        if not sample and not (story_notes or "").strip() and not (series_title or "").strip():
            return None, []
        options = "\n".join(f"- {k}: {v}" for k, v in GENRE_DESCRIPTIONS.items())
        prompt = (
            "Classify this webtoon/manhwa chapter into ONE specific genre key for Vietnamese localization register:\n"
            f"{options}\n"
            "- Prefer the most specific world genre; ONLY choose 'generic-webtoon' when there are zero world cues.\n"
            "- Cues: sects, clans, alliances, sword/blade/qi/inner energy, elixirs/herbs, Demon Faction/Orthodox -> 'murim'; "
            "ranks/gates/hunters/dungeons/system windows -> 'hunter-gate'; noble/palace/duke/queen/emperor -> 'royal-romance'.\n"
            f"- SECURITY: {UNTRUSTED_DATA_RULE}\n"
            'Return ONLY JSON: {"genre": "<key>"}\n\n'
            + (f"series_title: {series_title}\n" if (series_title or "").strip() else "")
            + (f"story_notes: {story_notes}\n" if (story_notes or "").strip() else "")
            + "lines:\n"
            + "\n".join(sample)
        )
        try:
            data, _, usage, _ = self._call_chat_json(
                [{"role": "user", "content": prompt}],
                reasoning_effort=self._reasoning_effort_for_stage("scan"),
                max_tokens=4096,
                reasoning_max_tokens=None,
                stage_tag="scan",
            )
        except Exception as exc:
            logger.warning("Reader-First webtoon genre classify failed ({}); using fallback", exc)
            return None, []
        raw_genre = data.get("genre") if isinstance(data, dict) else None
        parsed = parse_genre(raw_genre)
        if parsed and parsed != "manga":
            logger.info("Reader-First webtoon genre classified as '{}' (Pass-2 menu)", parsed)
            return parsed, ([usage] if usage else [])
        return None, ([usage] if usage else [])


    def _translate_script_chunk(
        self,
        chunk: list[dict[str, Any]],
        *,
        story_notes: str,
        existing_setting: str | None,
        known_characters: dict[str, str],
        known_address: dict[str, str],
        known_glossary: dict[str, str],
        history: list[dict[str, Any]] | None = None,
        genre: str | None = None,
        comic_format: str | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        self._check_cancel()
        stable = getattr(self, "_stable_pass2_context", None)
        if stable is not None:
            base_block = {
                "target_lang": stable["target_lang"],
                "story_notes": stable["story_notes"],
                "setting": stable["setting"],
                "characters": stable["characters"],
                "address_matrix": stable["address"],
                "glossary": stable["glossary"],
            }
            updates_block: dict[str, Any] = {}
            cur_setting = str(existing_setting or "").strip()
            if cur_setting and cur_setting != stable["setting"]:
                updates_block["setting"] = cur_setting
            for name, current, key in (
                ("characters", known_characters, "characters"),
                ("address_matrix", known_address, "address"),
                ("glossary", known_glossary, "glossary"),
            ):
                added = {k: v for k, v in current.items() if stable[key].get(k) != v}
                if added:
                    updates_block[name] = added
            context_block = base_block
        else:
            context_block = {
                "target_lang": self.target_lang_name,
                "story_notes": story_notes or "",
                "setting": existing_setting or "",
                "characters": known_characters,
                "address_matrix": known_address,
                "glossary": known_glossary,
            }
            updates_block = {}

        stateless = os.getenv("MANGA_PASS2_STATELESS", "") == "1"
        p2_state = getattr(self, "_pass2_state", None)
        if not stateless and not isinstance(p2_state, dict):
            p2_state = {
                "frozen_system": "",
                "entries": [],
                "chunk_counter": 0,
                "epoch_locked_ctx": None,
                "overflow_reset": False,
                "compactions": 0,
            }
            self._pass2_state = p2_state
        p2_monitor = getattr(self, "_pass2_cache_monitor", None)
        if not isinstance(p2_monitor, _StageCacheMonitor):
            p2_monitor = _StageCacheMonitor("pass2")
            self._pass2_cache_monitor = p2_monitor

        sent_ctx = getattr(self, "_last_sent_pass2_ctx", None) or stable
        incremental_updates: dict[str, Any] = {}
        if sent_ctx is not None:
            cur_setting = str(existing_setting or "").strip()
            if cur_setting and cur_setting != sent_ctx.get("setting"):
                incremental_updates["setting"] = cur_setting
            for name, current, key in (
                ("characters", known_characters, "characters"),
                ("address_matrix", known_address, "address"),
                ("glossary", known_glossary, "glossary"),
            ):
                base_map = sent_ctx.get(key) or {}
                added = {k: v for k, v in current.items() if base_map.get(k) != v}
                if added:
                    incremental_updates[name] = added

        prefix_chars = 0
        if stateless:
            rulebook = compact_translation_menu(
                self.target_lang, self.target_lang_name,
                genre=genre, setting=existing_setting, comic_format=comic_format, include_genre=True)
            user_prompt = (
                self._pass2_prompt_skeleton()
                + f"{rulebook}\n"
                + self._pass2_output_schema(genre=genre)
                + f"context = {json.dumps(context_block, ensure_ascii=False)}\n"
                + (f"chapter_updates = {json.dumps(updates_block, ensure_ascii=False)}\n" if updates_block else "")
                + f"script = {json.dumps(chunk, ensure_ascii=False)}"
            )
            messages = [{"role": "user", "content": user_prompt}]
        else:
            # Chaos 3-slot Pass 2:
            # Slot 0 (system): frozen rulebook + schema + stable base context
            #   (byte-identical from chunk 1 through the last rescue).
            # Slot 1 (user, chunk 2+): single append-only <translated_history>
            #   packet (never rewrites prior chunks); contracts automatically on
            #   no-cache providers (e.g. Luna) or when exceeding epoch/char cap.
            # Slot 2 (user, volatile tail): incremental updates + current script.
            frozen_sys = str(p2_state.get("frozen_system") or "")
            if not frozen_sys:
                rulebook = compact_translation_menu(
                    self.target_lang, self.target_lang_name,
                    genre=genre, setting=existing_setting, comic_format=comic_format, include_genre=True)
                frozen_sys = (
                    self._build_pass2_system_prompt(session=False)
                    + "\n\n"
                    + self._pass2_prompt_skeleton()
                    + f"{rulebook}\n"
                    + self._pass2_output_schema(genre=genre)
                    + f"context = {json.dumps(context_block, ensure_ascii=False)}"
                )
                p2_state["frozen_system"] = frozen_sys

            entries: list[dict[str, Any]] = list(p2_state.get("entries") or [])
            history_packet = ""
            if entries:
                import sys as _sys
                _rf_mod = _sys.modules.get("app.translation.reader_first")
                _p2_keep = getattr(_rf_mod, "NO_CACHE_KEEP_CHUNKS", NO_CACHE_KEEP_CHUNKS) if _rf_mod else NO_CACHE_KEEP_CHUNKS
                _p2_epoch = getattr(_rf_mod, "PASS2_EPOCH_CHUNKS", PASS2_EPOCH_CHUNKS) if _rf_mod else PASS2_EPOCH_CHUNKS
                _p2_chars = getattr(_rf_mod, "PASS2_COMPACT_CHARS", PASS2_COMPACT_CHARS) if _rf_mod else PASS2_COMPACT_CHARS
                _p2_seed = getattr(_rf_mod, "PASS2_EPOCH_SEED_CHUNKS", PASS2_EPOCH_SEED_CHUNKS) if _rf_mod else PASS2_EPOCH_SEED_CHUNKS
                if p2_monitor.is_no_cache:
                    # No-cache provider (e.g. Luna): minimal rolling context
                    # prevents O(T^2) uncached re-billing across chunks.
                    trimmed = entries[-_p2_keep:]
                    locked_ctx = updates_block or None
                    history_packet = _build_pass2_history_packet(trimmed, locked_context=locked_ctx)
                else:
                    locked_ctx = p2_state.get("epoch_locked_ctx")
                    candidate = _build_pass2_history_packet(entries, locked_context=locked_ctx)
                    if (
                        len(entries) >= _p2_epoch
                        or len(candidate) > _p2_chars
                    ):
                        entries = entries[-_p2_seed:]
                        locked_ctx = copy.deepcopy(updates_block) if updates_block else None
                        p2_state["entries"] = entries
                        p2_state["epoch_locked_ctx"] = locked_ctx
                        p2_state["compactions"] = int(p2_state.get("compactions") or 0) + 1
                        history_packet = _build_pass2_history_packet(entries, locked_context=locked_ctx)
                    else:
                        history_packet = candidate

            from app.translation.flat_format import format_pass2_script_lines

            script_block = format_pass2_script_lines(chunk)
            if history_packet:
                upd_line = (
                    f"Locked chapter_updates (follow strictly): {json.dumps(incremental_updates, ensure_ascii=False)}\n"
                    if incremental_updates
                    else ""
                )
                user_prompt = (
                    "Continue translating the next chunk in the same flat line format, keeping "
                    "established setting, characters, address_matrix, and glossary consistent.\n"
                    + upd_line
                    + f"script:\n{script_block}"
                )
                messages = [
                    {"role": "system", "content": frozen_sys},
                    {"role": "user", "content": history_packet},
                    {"role": "user", "content": user_prompt},
                ]
                prefix_chars = len(frozen_sys) + len(history_packet)
            else:
                if p2_state.get("overflow_reset") and updates_block:
                    # Preserve all context learned before ContextOverflow for subsequent chunks.
                    p2_state["epoch_locked_ctx"] = copy.deepcopy(updates_block)
                upd_line = (
                    f"chapter_updates = {json.dumps(updates_block, ensure_ascii=False)}\n"
                    if updates_block
                    else ""
                )
                user_prompt = upd_line + f"script:\n{script_block}"
                messages = [
                    {"role": "system", "content": frozen_sys},
                    {"role": "user", "content": user_prompt},
                ]
                prefix_chars = len(frozen_sys)

        from app.translation.flat_format import parse_pass2_flat_lines

        chunk_expected_ids = {int(line["id"]) for line in chunk if "id" in line}
        data, raw_text, usage, _ = self._call_chat_json(
            messages,
            reasoning_effort=self._reasoning_effort_for_stage("l4_translate"),
            max_tokens=256000,
            reasoning_max_tokens=None,
            stage_tag="l4_translate",
            json_mode=False,
            parse_fn=lambda txt, truncated=False: parse_pass2_flat_lines(
                txt, expected_ids=chunk_expected_ids, truncated=truncated
            ),
        )
        if usage:
            p2_monitor.record(usage, prefix_chars=prefix_chars)
        # L3: retry/repair usages ACCUMULATE; overwriting `usage` dropped
        # the first (billed) call from cost/cache accounting.
        _usages: list[dict[str, Any]] = [usage] if usage else []
        if sent_ctx is not None:
            cur_s = str(existing_setting or "").strip()
            if cur_s:
                sent_ctx["setting"] = cur_s
            sent_ctx["characters"] = dict(known_characters)
            sent_ctx["address"] = dict(known_address)
            sent_ctx["glossary"] = dict(known_glossary)
        out_dict = data if isinstance(data, dict) else {}
        if out_dict.get("_code_1") or out_dict.get("code_1") or "[code 1]" in str(raw_text or "").lower():
            flags = getattr(self, "_code_1_flags", None)
            if flags is None:
                flags = self._code_1_flags = []
            flags.append({"stage": "pass2", "ids": [line.get("id") for line in chunk]})
            logger.warning("[code 1] model flagged clean/blur image issue in Pass 2 chunk ids={}",
                           [line.get("id") for line in chunk])
        if not _parse_translations(out_dict):
            # Weak/free models (Qwen4 FPT live: ~50% of 10-line chunks
            # echo the script) often succeed on one explicit retry.
            retry_messages = [*messages, {"role": "user", "content":
                "Your previous reply had no translations. Reply ONLY with "
                "top-level JSON {\"translations\": [{\"id\": <id>, "
                f"\"text\": \"<{self.target_lang_name} translation>\""
                "}]} with one entry for EVERY script id above. Do not echo the script."}]
            try:
                data2, raw2, usage2, _ = self._call_chat_json(
                    retry_messages,
                    reasoning_effort=self._reasoning_effort_for_stage("l4_translate"),
                    max_tokens=256000, reasoning_max_tokens=None,
                    stage_tag="l4_translate",
                )
                if usage2:
                    _usages.append(usage2)
                if isinstance(data2, dict) and _parse_translations(data2):
                    data, raw_text, out_dict = data2, raw2, data2
            except Exception:
                logger.exception("Reader-First Pass 2 retry failed")
        if not _parse_translations(out_dict):
            logger.warning(
                "Reader-First Pass 2 returned no parseable translations; raw[:800]={}",
                str(raw_text or "")[:800],
            )
        # Leak/truncation repair: Reader-First has no L5 QA fork, so a
        # mixed-language or truncated line used to render as-is
        # (Asura ch4 p60, ch2 p102). One bounded retry for bad ids only.
        _parsed_now = _parse_translations(out_dict)
        _allowed_terms: set[str] = set()
        for _d in (known_glossary, known_characters):
            if isinstance(_d, dict):
                for _k, _v in _d.items():
                    if str(_k or "").strip():
                        _allowed_terms.add(str(_k).strip())
                    if str(_v or "").strip():
                        _allowed_terms.add(str(_v).strip())
        _bad_lines = [
            line for line in chunk
            if line.get("id") in _parsed_now
            and _translation_needs_repair(
                _parsed_now[line["id"]],
                str(line.get("src") or ""),
                self.target_lang,
                allowed_terms=_allowed_terms or None,
            )
        ]
        if _bad_lines:
            _bad_ids = [line["id"] for line in _bad_lines]
            logger.warning(
                "Reader-First Pass 2 leak/truncation repair for ids {}", _bad_ids)
            repair_messages = [*messages, {"role": "user", "content": (
                "Some translations above are incomplete or still contain "
                f"untranslated source language: ids {_bad_ids}. "
                "Reply ONLY with top-level JSON {\"translations\": [{\"id\": <id>, "
                "\"text\": \"<complete translation>\"}]} for ONLY those ids. "
                "Translate EVERY word of the source, keep glossary terms "
                "exactly, no source-language words left."
            )}]
            accepted: dict[int, str] = {}
            try:
                data3, _raw3, usage3, _ = self._call_chat_json(
                    repair_messages,
                    reasoning_effort=self._reasoning_effort_for_stage("l4_translate"),
                    max_tokens=256000, reasoning_max_tokens=None,
                    stage_tag="l4_translate",
                )
                repaired = _parse_translations(data3) if isinstance(data3, dict) else {}
                accepted = {
                    seq: text for seq, text in repaired.items()
                    if seq in _bad_ids and not _translation_needs_repair(
                        text,
                        str(next((l.get("src") for l in _bad_lines if l["id"] == seq), "")),
                        self.target_lang,
                        allowed_terms=_allowed_terms or None,
                    )
                }
                if usage3:
                    _usages.append(usage3)
            except Exception:
                logger.exception("Reader-First Pass 2 leak repair failed")
            # A bad line whose repair also leaked (Mieruko ch2 id 81:
            # CJK word survived both calls) must not render as-is.
            # Drop unrepaired ids so the missing-translation rescue
            # retries them at shrinking chunk sizes instead.
            merged = {seq: text for seq, text in _parsed_now.items()
                      if seq not in _bad_ids}
            merged.update(accepted)
            if set(merged) != set(_parsed_now) or accepted:
                out_dict = {**out_dict, "translations": [
                    {"id": seq, "text": text} for seq, text in sorted(merged.items())]}
        _chunk_ids = [line.get("id") for line in chunk]
        _parsed_ids = sorted(_parse_translations(out_dict))
        if set(_parsed_ids) != set(_chunk_ids):
            _raw_log = getattr(self, "_pass2_raw_chunks", None)
            if _raw_log is None:
                _raw_log = self._pass2_raw_chunks = []
            _raw_log.append({
                "chunk_ids": _chunk_ids,
                "parsed_ids": _parsed_ids,
                "missing_ids": [i for i in _chunk_ids if i not in _parsed_ids],
                "raw": str(raw_text or "")[:4000],
            })
            logger.warning(
                "Reader-First Pass 2 partial chunk: ids={} parsed={} raw[:800]={}",
                _chunk_ids, _parsed_ids, str(raw_text or "")[:800])
        menu_entries = out_dict.get("menu")
        if isinstance(menu_entries, list):
            unmet = [
                str(e.get("id") or "?")
                for e in menu_entries
                if isinstance(e, dict) and e.get("done") is False
            ]
            if unmet:
                logger.warning("Reader-First menu self-check reported done=false: {}", ", ".join(unmet))
        # Bug4: history must carry a CLEAN out_dict (parsed translations +
        # learned context only), never raw model text (echoed script, menu
        # ticks, [code 1], leaked lines poison every later chunk), and an
        # empty result appends NOTHING (an empty assistant turn taught the
        # model to keep returning empty).
        _clean_parsed = _parse_translations(out_dict)
        clean_dict: dict[str, Any] = {
            "translations": [{"id": seq, "text": text}
                             for seq, text in sorted(_clean_parsed.items())],
        }
        for _k in ("setting", "characters", "address_matrix", "glossary"):
            if isinstance(out_dict.get(_k), (dict, str)) and out_dict.get(_k):
                clean_dict[_k] = out_dict[_k]
        if not stateless and _clean_parsed and isinstance(p2_state, dict):
            p2_state["chunk_counter"] = int(p2_state.get("chunk_counter") or 0) + 1
            block = _format_pass2_chunk_block(p2_state["chunk_counter"], clean_dict)
            p2_state.setdefault("entries", []).append({
                "chunk": p2_state["chunk_counter"],
                "block": block,
            })
            p2_state["overflow_reset"] = False
        merged_usage = self._merge_usages(_usages)
        return clean_dict, ([merged_usage] if merged_usage else [])

