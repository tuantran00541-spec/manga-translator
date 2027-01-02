"""Pass 2 (Chapter-Level Translation) — Chaos 3-slot history, resilient halving, leak repair & diacritics."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from typing import Any

from app.logging_config import logger
from app.translation.genre_menus import GENRE_DESCRIPTIONS, parse_genre
from app.translation.prompts import UNTRUSTED_DATA_RULE, compact_translation_menu, shared_rulebook
from app.translation.session_cache import _StageCacheMonitor
from app.translation.token_budget import ContextOverflow
from app.translation.translation_cache import translation_cache_key

PASS2_CHUNK_SIZE = max(1, int(os.getenv("MANGA_PASS2_CHUNK_SIZE", "30") or 30))
PASS2_COMPACT_CHARS = max(8_000, int(os.getenv("MANGA_PASS2_COMPACT_CHARS", "64000") or 64000))
PASS2_EPOCH_CHUNKS = max(2, int(os.getenv("MANGA_PASS2_EPOCH_CHUNKS", "8") or 8))
PASS2_EPOCH_SEED_CHUNKS = 2
NO_CACHE_KEEP_CHUNKS = 1

from app.translation.pass2_helpers import (  # noqa: F401
    _build_pass2_history_packet,
    _format_pass2_chunk_block,
    _parse_translations,
    _script_line_hash,
    _strip_diacritics,
    _translation_needs_repair,
    enforce_glossary_diacritics,
)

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
        kind_l = str(line.get("kind") or "").strip().lower()
        spk_s = str(line.get("spk") or "").strip()
        to_s = str(line.get("to") or "").strip()
        # Item 56: short repeated UI/system labels without speaker/addressee
        # do not depend on per-chapter story_notes, allowing cross-chapter hits.
        effective_ctx = (
            "ui-static"
            if kind_l in ("ui", "system", "sign", "label") and len(src_val.strip()) <= 40 and spk_s in ("", "?") and to_s in ("", "?")
            else ctx_digest
        )
        return translation_cache_key(
            target_lang=self.target_lang,
            source_text=combined_src,
            kind=kind_l,
            spk=spk_s,
            to=to_s,
            context_digest=effective_ctx,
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
        except Exception as exc:
            # Never split on global/account/rate-limit/budget errors, and never
            # recursively shatter a chunk below 10 lines (prevents 1+2+4+...+64
            # = 127 request storms on transient provider outages).
            err_l = str(exc).lower()
            is_global_err = any(
                tok in err_l
                for tok in ("401", "402", "403", "429", "rate limit", "quota", "budget", "cancel", "unauthorized", "billing")
            )
            if is_global_err or len(chunk) < 10:
                raise
            mid = len(chunk) // 2
            merged: dict[str, Any] = {}
            trans: list[dict[str, Any]] = []
            usages: list[dict[str, Any]] = []
            failures: list[Exception] = []
            for part in (chunk[:mid], chunk[mid:]):
                try:
                    res, part_usages = self._translate_chunk_resilient(part, history=history, **kwargs)
                except Exception as part_exc:
                    failures.append(part_exc)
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
        slim_rescue: bool = False,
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
            # Slot 0 (system): pure cross-chapter static rulebook + schema
            #   (byte-identical across chapters of the same genre/lang, so
            #   Project Mode hits cache on chunk 1 of ch2..chN too).
            # Slot 1 (user, chunk 2+): chapter base context + append-only
            #   <translated_history> packet (byte-identical prefix across chunks).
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
                )
                p2_state["frozen_system"] = frozen_sys
            context_line = f"context = {json.dumps(context_block, ensure_ascii=False)}"

            entries: list[dict[str, Any]] = [] if slim_rescue else list(p2_state.get("entries") or [])
            history_packet = ""
            if entries:
                import sys as _sys
                _rf_mod = _sys.modules.get("app.translation.reader_first")
                _p2_keep = getattr(_rf_mod, "NO_CACHE_KEEP_CHUNKS", NO_CACHE_KEEP_CHUNKS) if _rf_mod else NO_CACHE_KEEP_CHUNKS
                _p2_epoch = getattr(_rf_mod, "PASS2_EPOCH_CHUNKS", PASS2_EPOCH_CHUNKS) if _rf_mod else PASS2_EPOCH_CHUNKS
                _p2_chars = getattr(_rf_mod, "PASS2_COMPACT_CHARS", PASS2_COMPACT_CHARS) if _rf_mod else PASS2_COMPACT_CHARS
                _p2_seed = getattr(_rf_mod, "PASS2_EPOCH_SEED_CHUNKS", PASS2_EPOCH_SEED_CHUNKS) if _rf_mod else PASS2_EPOCH_SEED_CHUNKS
                if p2_monitor.is_no_cache:
                    trimmed = entries[-_p2_keep:]
                    locked_ctx = updates_block or None
                    history_packet = context_line + "\n" + _build_pass2_history_packet(trimmed, locked_context=locked_ctx)
                else:
                    locked_ctx = p2_state.get("epoch_locked_ctx")
                    candidate = context_line + "\n" + _build_pass2_history_packet(entries, locked_context=locked_ctx)
                    if (
                        len(entries) >= _p2_epoch
                        or len(candidate) > _p2_chars
                    ):
                        entries = entries[-_p2_seed:]
                        locked_ctx = copy.deepcopy(updates_block) if updates_block else None
                        p2_state["entries"] = entries
                        p2_state["epoch_locked_ctx"] = locked_ctx
                        p2_state["compactions"] = int(p2_state.get("compactions") or 0) + 1
                        history_packet = context_line + "\n" + _build_pass2_history_packet(entries, locked_context=locked_ctx)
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
                    p2_state["epoch_locked_ctx"] = copy.deepcopy(updates_block)
                upd_line = (
                    f"chapter_updates = {json.dumps(updates_block, ensure_ascii=False)}\n"
                    if updates_block
                    else ""
                )
                user_prompt = context_line + "\n" + upd_line + f"script:\n{script_block}"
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
            max_tokens=65536,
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
                    max_tokens=65536, reasoning_max_tokens=None,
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
            _lr_stats = getattr(self, "_leak_repair_stats", None)
            if not isinstance(_lr_stats, dict):
                _lr_stats = self._leak_repair_stats = {"calls": 0, "ids_attempted": 0, "ids_repaired": 0}
            _lr_stats["calls"] += 1
            _lr_stats["ids_attempted"] += len(_bad_ids)
            # Item 52: send slim repair payload containing only system prompt + bad lines
            # instead of re-sending full conversation history and all 30 chunk lines.
            bad_items_text = "\n".join(
                f"- id={line['id']} | src={line.get('src') or ''} | prev={_parsed_now.get(line['id'], '')}"
                for line in _bad_lines
            )
            sys_msgs = [m for m in messages if m.get("role") in ("system", "developer")][:1]
            repair_messages = [
                *sys_msgs,
                {"role": "user", "content": (
                    f"Fix these incomplete or source-language-leaking translations (target: {self.target_lang_name}):\n"
                    f"{bad_items_text}\n"
                    "Reply ONLY with top-level JSON {\"translations\": [{\"id\": <id>, "
                    "\"text\": \"<complete translation>\"}]} for ONLY those ids. "
                    "Translate EVERY word of the source, keep glossary terms "
                    "exactly, no source-language words left."
                )},
            ]
            accepted: dict[int, str] = {}
            try:
                data3, _raw3, usage3, _ = self._call_chat_json(
                    repair_messages,
                    reasoning_effort=self._reasoning_effort_for_stage("l4_translate"),
                    max_tokens=65536, reasoning_max_tokens=None,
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
                _lr_stats["ids_repaired"] += len(accepted)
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

