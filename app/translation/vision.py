from __future__ import annotations

from app.translation.prompts import (
    BATCH_OVERLAPPING_STRIPS,
    OVERLAPPING_STRIPS,
    append_vision_prompt,
    compact_vision_prompt,
    memory_context,
    split_vision_prompt,
    text_user_prompt,
    vision_fewshot_messages,
    vision_recency_anchor,
    vision_user_prompt,
)
from app.translation.token_budget import BillableResponseError, ContextOverflow, OutputTruncated, context_retrieval_enabled, output_budget
from app.translation.reading_order import ordered_translation_items

import json
import re
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import requests
from fastapi import HTTPException

from app import api_proxy
from app.ai_mode.vision_json import request_vision_json, stage_headers, sum_usage_dicts
from app.box_format import scaled_box
from app.ai_providers import PROVIDERS, AIProvider, auth_headers, reasoning_payload_fields
from app.logging_config import logger
from app.parameters import TRANSLATION_CONNECT_TIMEOUT_SECONDS, TRANSLATION_READ_TIMEOUT_SECONDS
from app.security import contains_secret_token, validate_url
from app.render.font_guide import DEFAULT_LETTERING_FONT, font_for
from app.translation.context import CONTAINERS, TYPOGRAPHY_ROLES, ChapterMemory, system_prompt, setting_question, parse_setting
from app.translation.cost import language_name, response_cost_usd
from app.visual_qc.deepseek_region_client import _extract_output_text, _safe_error_detail
from app.visual_qc.gemini import _read_image, encode_image_strips
from app.visual_qc.gemini_interactions import (
    GEMINI_INTERACTIONS_URL,
    extract_output_text as gemini_output_text,
    safe_error_detail as gemini_safe_error,
)

_TRANSLATIONS_SCHEMA = {
    "type": "object",
    "properties": {
        "translations": {"type": "array", "items": {
            "type": "object",
            "properties": {"id": {"type": "string"}, "source": {"type": "string"}, "translated_text": {"type": "string"},
                           "speaker": {"type": "string"}, "role": {"type": "string"}, "container": {"type": "string"},
                           "color": {"type": "string"}, "enlarge": {"type": "boolean"}, "review": {"type": "boolean"}},
            "required": ["id", "translated_text", "speaker"],
        }},
        "speakers": {"type": "object"},
        "characters": {"type": "array", "items": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "note": {"type": "string"}},
            "required": ["name"],
        }},
        "glossary_updates": {"type": "array", "items": {"type": "object",
            "properties": {k: {"type": "string"} for k in ("id", "kind", "source", "target")},
            "required": ["id", "kind", "source", "target"]}},
        # Corners are required by name: without this, models reported missed
        # text as {"box": [...]} / {"box": "x1,y1,x2,y2"} and the parser
        # dropped it. scaled_box still accepts the box forms as a fallback
        # for lanes that do not enforce this schema.
        "unboxed": {"type": "array", "items": {"type": "object", "properties": {
            k: {"type": "number"} for k in ("x1", "y1", "x2", "y2", "slice")},
            "required": ["x1", "y1", "x2", "y2"]}},
        "address": {"type": "array", "items": {
            "type": "object",
            "properties": {k: {"type": "string"} for k in ("from", "to", "self", "other")},
            "required": ["from", "to"],
        }},
    },
    "required": ["translations", "characters", "address", "unboxed"],
}


@dataclass(frozen=True)
class VisionTranslationResult:
    translations: dict[str, str]
    model: str
    usage: dict
    estimated_cost_usd: float | None
    font_choices: dict[str, dict] = field(default_factory=dict)
    roles: dict[str, str] = field(default_factory=dict)
    review_ids: frozenset[str] = frozenset()
    missing_ids: frozenset[str] = frozenset()
    enlarge_ids: frozenset[str] = frozenset()
    colors: dict[str, str] = field(default_factory=dict)
    containers: dict[str, str] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    speakers: dict[str, str] = field(default_factory=dict)
    unboxed: tuple[tuple[int, int, int, int], ...] = ()
    truncated: bool = False
    coverage_complete: bool = False
    usage_by_stage: dict[str, dict] = field(default_factory=dict)
    cost_by_stage: dict[str, float | None] = field(default_factory=dict)


def _with_attempt(result: VisionTranslationResult, usage: dict, cost: float | None) -> VisionTranslationResult:
    combined: dict = {}
    sum_usage_dicts(combined, usage)
    sum_usage_dicts(combined, result.usage)
    total = cost + result.estimated_cost_usd if cost is not None and result.estimated_cost_usd is not None else None
    stage_usage = {key: dict(value) for key, value in result.usage_by_stage.items()}
    stage_cost = dict(result.cost_by_stage)
    if stage_usage or stage_cost:
        prior: dict = {}
        sum_usage_dicts(prior, usage)
        sum_usage_dicts(prior, stage_usage.get("vision"))
        stage_usage["vision"] = prior
        previous = stage_cost.get("vision")
        stage_cost["vision"] = cost + previous if cost is not None and previous is not None else None
    return replace(result, usage=combined, estimated_cost_usd=total,
                   usage_by_stage=stage_usage, cost_by_stage=stage_cost)


def _merge_translation_results(
    first: VisionTranslationResult, second: VisionTranslationResult,
) -> VisionTranslationResult:
    usage: dict = {}
    for part in (first.usage, second.usage):
        sum_usage_dicts(usage, part)
    cost = None
    if first.estimated_cost_usd is not None and second.estimated_cost_usd is not None:
        cost = (first.estimated_cost_usd or 0.0) + (second.estimated_cost_usd or 0.0)
    stages: dict[str, dict] = {}
    stage_costs: dict[str, float | None] = {}
    for part in (first, second):
        for stage, values in part.usage_by_stage.items():
            sum_usage_dicts(stages.setdefault(stage, {}), values)
        for stage, value in part.cost_by_stage.items():
            previous = stage_costs.get(stage, 0.0)
            stage_costs[stage] = previous + value if previous is not None and value is not None else None
    return VisionTranslationResult(
        translations={**first.translations, **second.translations},
        model=first.model,
        usage=usage,
        estimated_cost_usd=cost,
        font_choices={**first.font_choices, **second.font_choices},
        roles={**first.roles, **second.roles},
        review_ids=first.review_ids | second.review_ids,
        missing_ids=(first.missing_ids | second.missing_ids) - {
            k for k, v in {**first.translations, **second.translations}.items() if str(v or "").strip()
        },
        enlarge_ids=first.enlarge_ids | second.enlarge_ids,
        colors={**first.colors, **second.colors},
        containers={**first.containers, **second.containers},
        sources={**first.sources, **second.sources},
        speakers={**first.speakers, **second.speakers},
        unboxed=tuple(dict.fromkeys(tuple(first.unboxed) + tuple(second.unboxed))),
        truncated=first.truncated or second.truncated,
        coverage_complete=first.coverage_complete and second.coverage_complete,
        usage_by_stage=stages, cost_by_stage=stage_costs,
    )


PLACEHOLDER_TRANSLATIONS = {"n/a", "na", "n/a.", "none", "none.", "null", "undefined", "[n/a]", "(n/a)", "not applicable"}


def collapse_repeated_lines(text: str) -> str:
    if not isinstance(text, str):
        return text
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) > 1 and len(set(lines)) == 1:
        return lines[0]
    return text


def parse_vision_translation(content: str, expected_ids: set[str], *, allow_missing: bool = False) -> dict[str, str]:
    source = str(content or "").strip()
    if source.startswith(chr(96) * 3):
        source = source.split("\n", 1)[-1].rsplit(chr(96) * 3, 1)[0].strip()
    try:
        data = json.loads(source)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Vision model returned invalid JSON") from exc
    entries = data.get("translations") if isinstance(data, dict) else None
    if isinstance(entries, dict):
        entries = [{"id": key, "translated_text": value} for key, value in entries.items()]
    if isinstance(entries, list):
        entries = [
            {**entry, "id": str(entry["id"])}
            if isinstance(entry, dict) and isinstance(entry.get("id"), int) and not isinstance(entry.get("id"), bool)
            else entry
            for entry in entries
        ]
    if not isinstance(entries, list):
        shape = sorted(data)[:8] if isinstance(data, dict) else type(data).__name__
        raise RuntimeError(f"Vision model must return a translations array (got {shape})")
    results: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            raise RuntimeError("Vision model returned an invalid object ID")
        obj_id = entry["id"]
        value = entry.get("translated_text")
        if allow_missing and (obj_id not in expected_ids or obj_id in results):
            continue
        if obj_id not in expected_ids or obj_id in results or not isinstance(value, str):
            raise RuntimeError("Vision model returned an unknown, repeated or malformed translation")
        if len(value) > 4000:
            raise RuntimeError("Vision model returned oversized text")
        cleaned = value.strip().replace("…", "...")
        results[obj_id] = "" if cleaned.lower() in PLACEHOLDER_TRANSLATIONS else cleaned
    if set(results) != expected_ids:
        if not allow_missing or not results:
            raise RuntimeError("Vision model omitted one or more text-object IDs")
        results.update({item_id: "" for item_id in expected_ids - set(results)})
    return results


def _salvage_translation_entries(choice: dict, expected_ids: set[str]) -> list[dict]:
    message = choice.get("message") if isinstance(choice, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        return []
    start = content.find('"translations"')
    open_bracket = content.find("[", start) if start >= 0 else -1
    if open_bracket < 0:
        return []
    salvaged: list[dict] = []
    seen_ids: set[str] = set()
    depth = 0
    in_string = False
    escaped = False
    element_start: int | None = None
    for pos in range(open_bracket + 1, len(content)):
        char = content[pos]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                element_start = pos
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0 and element_start is not None:
                try:
                    entry = json.loads(content[element_start:pos + 1])
                except ValueError:
                    entry = None
                if (isinstance(entry, dict) and isinstance(entry.get("id"), str)
                        and entry["id"] in expected_ids and isinstance(entry.get("translated_text"), str)
                        and entry["id"] not in seen_ids):
                    salvaged.append(entry)
                    seen_ids.add(entry["id"])
                element_start = None
        elif char == "]" and depth == 0:
            break
    return salvaged


def _parse_vision_payload(content: str, expected_ids: set[str]) -> tuple[dict[str, str], dict[str, dict], dict]:
    source = str(content or "").strip()
    if source.startswith(chr(96) * 3):
        source = source.split("\n", 1)[-1].rsplit(chr(96) * 3, 1)[0].strip()
    try:
        data = json.loads(source)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Vision model returned invalid JSON") from exc
    translations = parse_vision_translation(source, expected_ids, allow_missing=True)
    if isinstance(data, dict) and isinstance(data.get("translations"), dict):
        data["translations"] = [{"id": str(k), "translated_text": v} for k, v in data["translations"].items()]
    choices = {item_id: {"font_id": DEFAULT_LETTERING_FONT, "font_mode": "ai"} for item_id in translations}
    return translations, choices, data if isinstance(data, dict) else {}


def _unalias(result: VisionTranslationResult, data: dict, real: dict[str, str]) -> tuple[VisionTranslationResult, dict]:
    back = lambda key: real.get(str(key), str(key))  # noqa: E731
    data = dict(data)
    if isinstance(data.get("translations"), list):
        data["translations"] = [
            {**entry, "id": back(entry.get("id"))} if isinstance(entry, dict) else entry
            for entry in data["translations"]
        ]
    if isinstance(data.get("speakers"), dict):
        data["speakers"] = {back(k): v for k, v in data["speakers"].items()}
    if isinstance(data.get("glossary_updates"), list):
        data["glossary_updates"] = [{**e, "id": back(e.get("id"))} for e in data["glossary_updates"]
                                    if isinstance(e, dict) and str(e.get("id")) in real]
    return replace(
        result,
        translations={back(k): v for k, v in result.translations.items()},
        font_choices={back(k): v for k, v in (result.font_choices or {}).items()},
    ), data


MAX_UNBOXED_AREA_RATIO = 0.35
MAX_UNBOXED_HEIGHT_RATIO = 0.55


def _safe_unboxed_box(raw: object, width: int, height: int) -> tuple[int, int, int, int] | None:
    box = scaled_box(raw, width, height)
    if box is None or width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]) + 1, int(box[3]) + 1
    bw, bh = max(0, x2 - x1), max(0, y2 - y1)
    if bw <= 0 or bh <= 0:
        return None
    if (bw * bh) / (width * height) > MAX_UNBOXED_AREA_RATIO:
        return None
    if bh / height > MAX_UNBOXED_HEIGHT_RATIO:
        return None
    return (x1, y1, x2, y2)
_HEX_COLOR = re.compile(r"#[0-9a-fA-F]{6}")

_FOREIGN_SCRIPT = re.compile("[\u1100-\u11ff\u3040-\u30ff\u3130-\u318f\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]")


_ENGLISH_WORDS = frozenset(
    "the and with you your of is are was were its it's this that for my we what i".split())
_WEAK_ENGLISH_WORDS = frozenset("to me in on".split())

_ENGLISH_CONTENT_WORDS = frozenset(
    "senior brother sister problem school teacher student please thanks thank sorry hello goodbye "
    "friend friends family father mother morning tonight today tomorrow yesterday people person "
    "woman women children world think thought want need help stop wait come look know good great "
    "little first never always really very much many thing things something nothing everything "
    "everyone somebody nobody where when why how which whose about after before because could "
    "should would there here then".split())

_CONFUSABLES = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "“": '"', "”": '"', "„": '"',
    " ": " ", "…": "...", "—": "-", "–": "-",
})
_ZERO_WIDTH = ("​", "‌", "‍", "﻿")


def _normalize_for_script_check(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(text or ""))
    normalized = normalized.translate(_CONFUSABLES)
    for char in _ZERO_WIDTH:
        normalized = normalized.replace(char, "")
    return "".join(
        " " if char.isspace() else ("" if unicodedata.category(char) == "Cf" else char)
        for char in normalized)


_ASCII_WORD = re.compile(r"[A-Za-z]+")


def _ascii_words(text: str) -> list[str]:
    return _ASCII_WORD.findall(unicodedata.normalize("NFKC", text or ""))


_WORD = re.compile(r"[^\W\d_]+")


def _letter_words(text: str) -> list[str]:
    return _WORD.findall(text or "")


def _has_non_ascii_letter(text: str) -> bool:
    return any(char.isalpha() and ord(char) > 127 for char in (text or ""))


def _english_segment_spans(line: str) -> list[tuple[int, int]]:
    normalized = _normalize_for_script_check(line)
    norm_words = [(match.group(0), match.start(), match.end())
                  for match in _WORD.finditer(normalized)]
    orig_words = [(match.group(0), match.start(), match.end())
                  for match in _WORD.finditer(line)]
    if len(norm_words) != len(orig_words):
        return []
    spans: list[tuple[int, int]] = []
    run: list[int] = []

    def flush() -> None:
        nonlocal run
        if run and any(norm_words[i][0].lower() in _ENGLISH_CONTENT_WORDS for i in run):
            spans.append((orig_words[run[0]][1], orig_words[run[-1]][2]))
        run = []

    for index, (_word, _start, _end) in enumerate(orig_words):
        if norm_words[index][0].isascii():
            run.append(index)
        else:
            flush()
    flush()
    return spans


def _strip_english_segments(line: str) -> str:
    spans = _english_segment_spans(line)
    if not spans:
        return line
    out, pos = [], 0
    for start, end in spans:
        while end < len(line) and not line[end].isalnum() and not line[end].isspace():
            end += 1
        out.append(line[pos:start])
        pos = end
    out.append(line[pos:])
    return re.sub(r"\s+", " ", "".join(out)).strip()


def drawn_in_art(source: str) -> bool:
    return bool(_FOREIGN_SCRIPT.search(source or ""))


_ENGLISH_SINGLE_CRY_RE = re.compile(
    r"^(?:no{3,}|u+gh+|ga+h+|a+ck+|hu+ff+|a+rgh+|h+mph+|tch|pfft|gasp|gulp|shriek|screech)$",
    re.IGNORECASE,
)


def _is_untranslated_english_cry(text: str) -> bool:
    """Detect single-word untranslated English cries/SFX for review/retry without destructive blanking."""
    norm = _normalize_for_script_check(text)
    if _has_non_ascii_letter(norm):
        return False
    words = [word.lower() for word in _letter_words(norm)]
    return len(words) == 1 and bool(_ENGLISH_SINGLE_CRY_RE.match(words[0]))


def _line_is_english(line: str) -> bool:
    line = _normalize_for_script_check(line)
    words = [word.lower() for word in _letter_words(line)]
    if len(words) < 2:
        return False
    if not _has_non_ascii_letter(line):
        if any(word in _ENGLISH_WORDS or word in _ENGLISH_CONTENT_WORDS for word in words):
            return True
        return sum(1 for word in words if word in _WEAK_ENGLISH_WORDS) >= 2
    return bool(_english_segment_spans(line))


def _untranslated_english(text: str) -> bool:
    lines = str(text or "").splitlines()
    if any(_line_is_english(line) for line in lines):
        return True
    if lines and not any(_has_non_ascii_letter(line) for line in lines):
        return _line_is_english(" ".join(lines))
    return False


_BARE_VIETNAMESE = frozenset(
    "khong mot nguoi cua dang duoc nhung chung toi nay that roi cung minh phai trong nhu thanh dieu ngay".split())


def _missing_diacritics(text: str) -> bool:
    for line in text.splitlines():
        line = _normalize_for_script_check(line)
        if _has_non_ascii_letter(line):
            continue
        words = [word.lower() for word in _ascii_words(line)]
        if sum(word in _BARE_VIETNAMESE for word in words) >= 2:
            return True
    return False


def _latin_noise(text: str) -> bool:
    return any(_line_is_latin_noise(line) for line in str(text or "").splitlines())


def _line_is_latin_noise(line: str) -> bool:
    words = _ascii_words(line)
    if any(len(word) >= 2 for word in words) or _has_non_ascii_letter(line):
        return False
    normalized = _normalize_for_script_check(line)
    return "/" in normalized or len(words) >= 2


_HANGUL = re.compile(r"[\uac00-\ud7a3\u1100-\u11ff\u3130-\u318f]")
_VOWELS = frozenset("aeiou")


def _hangul_misread(source: str, text: str) -> bool:
    if not _HANGUL.search(source or ""):
        return False
    return any(_line_is_hangul_misread(source, line) for line in str(text or "").splitlines())


def _line_is_hangul_misread(source: str, line: str) -> bool:
    if not _HANGUL.search(source or ""):
        return False
    if _has_non_ascii_letter(line):
        return False
    words = _ascii_words(line)
    return bool(words) and not any(
        char.lower() in _VOWELS for word in words for char in word)


def _filter_foreign_lines(value: str, source: str) -> str:
    lines = str(value or "").splitlines()
    if not any(_has_non_ascii_letter(line) for line in lines):
        if _untranslated_english(value):
            return ""
        kept = [line for line in lines
                if not (_missing_diacritics(line) or _latin_noise(line)
                        or _hangul_misread(source, line))]
        return "\n".join(kept)
    kept = []
    ascii_lines = [line for line in lines if not _has_non_ascii_letter(line)]
    ascii_group_english = (
        bool(ascii_lines)
        and not any(_untranslated_english(line) for line in ascii_lines)
        and _untranslated_english("\n".join(ascii_lines)))
    for line in lines:
        if _FOREIGN_SCRIPT.search(line):
            continue
        if not _has_non_ascii_letter(line):
            if (ascii_group_english or _untranslated_english(line) or _missing_diacritics(line)
                    or _latin_noise(line)
                    or _hangul_misread(source, line)):
                continue
            kept.append(line)
        else:
            stripped = _strip_english_segments(line)
            if stripped.strip():
                kept.append(stripped)
    return "\n".join(kept)


_ENGLISH_PRONOUNS = frozenset(
    "i me my mine myself you your yours yourself we us our ours ourselves "
    "he him his she her hers they them their sir ma'am madam mister miss".split()
)


def _address_pronoun_is_english(entry: dict) -> bool:
    if not isinstance(entry, dict):
        return False
    for field in ("self", "other"):
        raw = str(entry.get(field) or "").strip()
        if not raw or _has_non_ascii_letter(raw):
            continue
        words = [w.lower() for w in _letter_words(_normalize_for_script_check(raw))]
        if words and (all(w in _ENGLISH_PRONOUNS for w in words) or _untranslated_english(raw)):
            return True
    return False


def _drop_foreign_script(result: VisionTranslationResult, data: dict) -> tuple[VisionTranslationResult, dict]:
    sources = {str(entry.get("id")): str(entry.get("source") or "")
               for entry in data.get("translations") or []
               if isinstance(entry, dict)}
    foreign: set[str] = set()
    kept: dict[str, str] = {}
    for key, value in result.translations.items():
        filtered = _filter_foreign_lines(value, sources.get(key, ""))
        if filtered == "":
            if value.strip():
                foreign.add(key)
        elif filtered != value:
            kept[key] = filtered
    data = dict(data)
    if isinstance(data.get("translations"), list):
        updated = []
        for entry in data["translations"]:
            if not isinstance(entry, dict):
                updated.append(entry)
                continue
            entry_id = str(entry.get("id"))
            if entry_id in foreign:
                continue
            if entry_id in kept:
                entry = {**entry, "translated_text": kept[entry_id]}
            updated.append(entry)
        data["translations"] = updated
    if isinstance(data.get("characters"), list):
        data["characters"] = [
            entry for entry in data["characters"]
            if not _FOREIGN_SCRIPT.search(json.dumps(entry, ensure_ascii=False))
        ]
    if isinstance(data.get("address"), list):
        data["address"] = [
            entry for entry in data["address"]
            if not _FOREIGN_SCRIPT.search(json.dumps(entry, ensure_ascii=False))
            and not _address_pronoun_is_english(entry)
        ]
    if foreign or kept:
        result = replace(result, translations={key: ("" if key in foreign else kept.get(key, value))
                                               for key, value in result.translations.items()})
    return result, data


def _flag_untranslated_lines(result: VisionTranslationResult, data: dict) -> tuple[VisionTranslationResult, dict]:
    """Keep the original model output and flag text that needs language review."""
    sources = {str(entry.get("id")): str(entry.get("source") or "")
               for entry in data.get("translations") or [] if isinstance(entry, dict)}
    flagged = {
        key for key, value in result.translations.items()
        if value.strip() and (
            _filter_foreign_lines(value, sources.get(key, "")) != value
            or _is_untranslated_english_cry(value)
        )
    }
    if not flagged:
        return result, data
    updated = dict(data)
    if isinstance(updated.get("translations"), list):
        updated["translations"] = [
            {**entry, "review": True} if isinstance(entry, dict) and str(entry.get("id")) in flagged else entry
            for entry in updated["translations"]
        ]
    return replace(result, review_ids=result.review_ids | frozenset(flagged)), updated


MARK_COLOR = (0, 0, 230)
ELSEWHERE_COLOR = (128, 128, 128)
ELSEWHERE_LABEL = "X"


def mark_objects(image, objects: list[dict], elsewhere: list | tuple = ()):
    marked = image.copy()
    width = marked.shape[1]
    thickness = max(2, width // 400)
    scale = max(0.6, width / 1000)
    boxes = [(obj["bbox_xyxy"], str(obj["id"]), MARK_COLOR) for obj in objects]
    boxes += [(box, ELSEWHERE_LABEL, ELSEWHERE_COLOR) for box in elsewhere]
    originals = [tuple(int(v) for v in box) for box, _, _ in boxes]
    for box, label, color in boxes:
        pad = 2 * thickness
        x1, y1, x2, y2 = (int(v) for v in box)
        x1, y1, x2, y2 = x1 - pad, y1 - pad, x2 + pad, y2 + pad
        cv2.rectangle(marked, (x1, y1), (x2, y2), color, thickness)
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        lw, lh = tw + 4, th + base
        lx = min(max(x1, 0), max(0, width - lw))
        cy = (y1 + y2) // 2 - lh // 2
        candidates = [(lx, y1 - lh, lx + lw, y1), (lx, y2, lx + lw, y2 + lh),
                      (x2, cy, x2 + lw, cy + lh), (x1 - lw, cy, x1, cy + lh)]

        def _intrusion(rect) -> int:
            rx1, ry1, rx2, ry2 = rect
            if rx1 < 0 or rx2 > width or ry1 < 0 or ry2 > marked.shape[0]:
                return 1 << 30
            return sum(max(0, min(rx2, ox2) - max(rx1, ox1)) * max(0, min(ry2, oy2) - max(ry1, oy1))
                       for ox1, oy1, ox2, oy2 in originals)

        lx, top, _, bottom = min(candidates, key=_intrusion)
        cv2.rectangle(marked, (lx, top), (lx + lw, bottom), color, -1)
        cv2.putText(marked, label, (lx + 2, bottom - base), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness)
    return marked


def retranslate_text(
    provider: AIProvider, model: str, api_key: str, pairs: list[tuple[str, str]],
    *, source_lang: str, target_lang: str, memory_snapshot: dict | None = None,
    settled: dict | None = None, setting: str | None = None, max_tokens: int = 65536,
    item_meta: dict[str, dict] | None = None,
) -> tuple[dict[str, str], float | None, dict]:
    pairs = [(str(i), str(s).strip()) for i, s in pairs if str(s).strip()]
    if not pairs:
        return {}, None, {}
    source_name = (
        "the original language"
        if str(source_lang or "").lower() in {"", "auto"}
        else language_name(source_lang)
    )
    meta_map = item_meta or {}
    payload_objects = []
    for i, s in pairs:
        obj = {"id": i, "source": s}
        m = meta_map.get(i)
        if isinstance(m, dict):
            for k in ("speaker", "role", "max_chars"):
                if m.get(k):
                    obj[k] = m[k]
        payload_objects.append(obj)
    prompt = text_user_prompt(language_name(target_lang), target_lang, setting, settled,
                              memory_snapshot, source_name, payload_objects)
    limit = max_tokens if provider.protocol == "gemini" else output_budget(
        payload_objects, legacy_limit=max_tokens, vision=False)
    try:
        result = request_vision_json(provider, model, api_key, prompt, [], max_tokens=limit, stage="retranslate")
    except OutputTruncated as exc:
        if limit >= max_tokens:
            raise
        try:
            result = request_vision_json(provider, model, api_key, prompt, [], max_tokens=max_tokens, stage="retranslate")
        except (RuntimeError, ValueError, OSError) as error:
            usage: dict = {}
            sum_usage_dicts(usage, exc.usage)
            sum_usage_dicts(usage, getattr(error, "usage", {}))
            second_cost = getattr(error, "cost", None)
            total = exc.cost + second_cost if exc.cost is not None and second_cost is not None else None
            raise BillableResponseError(str(error), usage, total) from error
        usage = {}
        sum_usage_dicts(usage, exc.usage)
        sum_usage_dicts(usage, result.usage)
        cost = exc.cost + result.estimated_cost_usd if exc.cost is not None and result.estimated_cost_usd is not None else None
        result = replace(result, usage=usage, estimated_cost_usd=cost)
    expected = {i for i, _ in pairs}
    out = {}
    translations = result.data.get("translations") or []
    if isinstance(translations, dict):
        translations = [{"id": key, "translated_text": value} for key, value in translations.items()]
    for entry in translations:
        if not isinstance(entry, dict):
            continue
        key, value = str(entry.get("id") or ""), entry.get("translated_text")
        if key in expected and isinstance(value, str) and value.strip():
            out[key] = value
    if pairs and not out:
        logger.warning("Re-translate returned no translations for {} pairs; keeping the vision wording", len(pairs))
    return out, result.estimated_cost_usd, result.usage


class VisionPageTranslator:
    def __init__(self, provider: AIProvider, model: str, *, translate_provider: AIProvider | None = None,
                 translate_model: str | None = None, translate_api_key: str | None = None):
        if not provider.supports_visual_qc:
            raise ValueError(f"{provider.label} cannot receive image inputs")
        self.provider, self.model = provider, model
        self.translate_provider, self.translate_model, self.translate_api_key = (
            translate_provider, translate_model, translate_api_key,
        )

    def detect_setting(self, original_paths: Path | str | list[Path] | tuple[Path, ...], api_key: str, *, on_cost=None, max_attempts: int = 2) -> str | None:
        if isinstance(original_paths, (str, Path)):
            paths = [Path(original_paths)]
        else:
            paths = [Path(p) for p in list(original_paths)[:3]]
        if not paths:
            return None
        loaded = [_read_image(p) for p in paths]
        images = [("page", loaded[0])] if len(loaded) == 1 else [
            (f"SLICE {idx}", img) for idx, img in enumerate(loaded, start=1)
        ]
        setting = None
        for budget in (1024, 2048)[:max(1, min(2, max_attempts))]:
            try:
                result = request_vision_json(self.provider, self.model, api_key, setting_question(),
                                             images, max_tokens=budget, reasoning_effort="low",
                                             stage="setting")
            except RuntimeError:
                if on_cost is not None:
                    on_cost(None)
                continue
            if on_cost is not None:
                on_cost(result.estimated_cost_usd)
            setting = parse_setting((result.data or {}).get("setting"))
            if setting:
                break
        logger.info("Chapter setting detected ({} slice(s)): {}", len(images), setting or "unknown (general register)")
        return setting

    def translate_page(
        self, original_path: Path, cleaned_path: Path, items: list[dict],
        *, api_key: str, source_lang: str, target_lang: str,
        memory: ChapterMemory | None = None, slice_number: int | None = None, slice_total: int | None = None,
        elsewhere: list | tuple = (), setting: str | None = None, _max_tokens: int = 8192,
        discover_empty: bool = False,
    ) -> VisionTranslationResult:
        if not api_key.strip():
            raise ValueError(f"{self.provider.label} API key is not configured")
        if not items and not discover_empty:
            return VisionTranslationResult({}, self.model, {}, 0.0 if self.provider.tracks_cost else None)
        items = [{**item, "_reading_rank": item.get("_reading_rank", rank)}
                 for rank, item in enumerate(ordered_translation_items(items))]
        try:
            return self._translate_batch(
                original_path, cleaned_path, items, api_key=api_key, source_lang=source_lang,
                target_lang=target_lang, memory=memory, slice_number=slice_number,
                slice_total=slice_total, elsewhere=elsewhere, setting=setting, max_tokens=_max_tokens,
            )
        except RuntimeError as exc:
            if not isinstance(exc, (OutputTruncated, ContextOverflow)) and "finish_reason=length" not in str(exc):
                raise
            failed_usage = getattr(exc, "usage", {})
            failed_cost = getattr(exc, "cost", None)
            if len(items) >= 2:
                mid = len(items) // 2
                first = self.translate_page(
                    original_path, cleaned_path, items[:mid], api_key=api_key, source_lang=source_lang,
                    target_lang=target_lang, memory=memory, slice_number=slice_number,
                    slice_total=slice_total, elsewhere=elsewhere, setting=setting, _max_tokens=_max_tokens,
                )
                try:
                    second = self.translate_page(
                        original_path, cleaned_path, items[mid:], api_key=api_key, source_lang=source_lang,
                        target_lang=target_lang, memory=memory, slice_number=slice_number,
                        slice_total=slice_total, elsewhere=elsewhere, setting=setting, _max_tokens=_max_tokens,
                    )
                except (RuntimeError, ValueError, OSError) as error:
                    logger.warning("Split translation failed; keeping first half: {}", str(error)[:120])
                    partial = replace(first, coverage_complete=False,
                                      missing_ids=first.missing_ids | frozenset(str(i["id"]) for i in items[mid:]))
                    partial = _with_attempt(partial, getattr(error, "usage", {}), getattr(error, "cost", None))
                    return _with_attempt(partial, failed_usage, failed_cost)
                return _with_attempt(_merge_translation_results(first, second), failed_usage, failed_cost)
            if not isinstance(exc, ContextOverflow) and _max_tokens < 16384:
                recovered = self.translate_page(
                    original_path, cleaned_path, items, api_key=api_key, source_lang=source_lang,
                    target_lang=target_lang, memory=memory, slice_number=slice_number,
                    slice_total=slice_total, elsewhere=elsewhere, setting=setting,
                    _max_tokens=min(16384, _max_tokens * 2), discover_empty=discover_empty,
                )
                return _with_attempt(recovered, failed_usage, failed_cost)
            raise

    def _translate_batch(
        self, original_path: Path, cleaned_path: Path, items: list[dict],
        *, api_key: str, source_lang: str, target_lang: str,
        memory: ChapterMemory | None = None, slice_number: int | None = None, slice_total: int | None = None,
        elsewhere: list | tuple = (), setting: str | None = None, max_tokens: int = 8192,
    ) -> VisionTranslationResult:
        original, cleaned = _read_image(original_path), _read_image(cleaned_path)
        if original.shape[:2] != cleaned.shape[:2]:
            raise ValueError("Original and cleaned slices have different dimensions")
        h, w = original.shape[:2]
        items = ordered_translation_items(items)
        real = {str(n): str(item["id"]) for n, item in enumerate(items, start=1)}
        objects = [{"id": alias, "source_text": item["text"],
                    "bbox_xyxy": item.get("source_region") or item["region"],
                    **({"verified_balloon": True} if item.get("balloon_mask") else {}),
                    **({"max_chars": item["max_chars"]} if item.get("max_chars") else {})}
                   for alias, item in zip(real, items)]
        source_name = (
            "the original language shown in the image"
            if str(source_lang or "").lower() in {"", "auto"}
            else language_name(source_lang)
        )
        system = system_prompt(language_name(target_lang), target_lang, None, setting=setting)
        prompt = vision_user_prompt(memory, source_name, objects, width=w, height=h,
                                    slice_number=slice_number, slice_total=slice_total, elsewhere=elsewhere)
        marked_b64 = encode_image_strips(mark_objects(original, objects, elsewhere), "RAW SLICE WITH TEXT BOXES")
        if len(marked_b64) > 1:
            prompt = append_vision_prompt(prompt, OVERLAPPING_STRIPS)
        ids = set(real)
        result, data = self._request_with_budget(system, prompt, marked_b64, objects, api_key=api_key,
                                                 ids=ids, max_tokens=max_tokens)
        result = replace(result, usage_by_stage={"vision": result.usage},
                         cost_by_stage={"vision": result.estimated_cost_usd})
        result, data = _unalias(result, data, real)
        ids = set(real.values())
        read_sources = {
            str(entry.get("id")): " ".join(str(entry.get("source") or "").split())[:1000]
            for entry in data.get("translations") or []
            if isinstance(entry, dict) and str(entry.get("source") or "").strip()
        }
        if self.translate_provider is not None and self.translate_model:
            pairs = [
                (str(item["id"]), (read_sources.get(str(item["id"]))
                                   or str(item.get("text") or "").strip()))
                for item in items
            ]
            raw_speakers = data.get("speakers") if isinstance(data.get("speakers"), dict) else {}
            raw_roles = {
                str(e.get("id")): str(e.get("role") or "").strip().lower()
                for e in (data.get("translations") or [])
                if isinstance(e, dict) and str(e.get("role") or "").strip()
            }
            item_meta = {
                str(item["id"]): {
                    **({"speaker": str(raw_speakers.get(str(item["id"])) or "").strip()}
                       if str(raw_speakers.get(str(item["id"])) or "").strip() else {}),
                    **({"role": raw_roles[str(item["id"])]} if str(item["id"]) in raw_roles else {}),
                    **({"max_chars": item["max_chars"]} if item.get("max_chars") else {}),
                }
                for item in items
            }
            # Use the corrected visual reading and speaker hints for retrieval;
            # do not expose dialogue from later slices to the text model.
            context_objects = [{"source": source, **item_meta.get(oid, {})} for oid, source in pairs]
            settled_context, recent_context = memory_context(
                memory, slice_number, context_objects,
                full=not context_retrieval_enabled() or any(oid not in read_sources for oid, _source in pairs),
            )
            retold, retold_cost, retold_usage = {}, None, {}
            try:
                retold, retold_cost, retold_usage = retranslate_text(
                    self.translate_provider, self.translate_model, self.translate_api_key or "",
                    pairs, source_lang=source_lang, target_lang=target_lang,
                    memory_snapshot=recent_context,
                    settled=settled_context,
                    setting=setting,
                    item_meta=item_meta,
                )
            except (RuntimeError, ValueError, OSError) as exc:
                retold_cost = getattr(exc, "cost", None)
                retold_usage = getattr(exc, "usage", {})
                logger.warning("Re-translate failed for slice {}: {}; keeping the vision wording",
                               slice_number, str(exc)[:150])
            usage: dict = {}
            sum_usage_dicts(usage, result.usage)
            sum_usage_dicts(usage, retold_usage)
            cost = result.estimated_cost_usd
            cost = (cost + retold_cost) if cost is not None and retold_cost is not None else None
            result = replace(result, usage=usage, estimated_cost_usd=cost,
                             usage_by_stage={**result.usage_by_stage, "retranslate": retold_usage},
                             cost_by_stage={**result.cost_by_stage, "retranslate": retold_cost})
            if retold:
                result = replace(result, translations={**result.translations,
                                                       **{k: v for k, v in retold.items() if k in result.translations}})
                for entry in data.get("translations") or []:
                    if isinstance(entry, dict) and str(entry.get("id")) in retold:
                        entry["translated_text"] = retold[str(entry["id"])]
        active_secrets = tuple(s for s in (api_key, self.translate_api_key or "") if s and len(str(s).strip()) >= 8)
        scrubbed_ids: set[str] = set()
        if result.translations:
            cleaned_translations = dict(result.translations)
            for oid, text in list(cleaned_translations.items()):
                if contains_secret_token(str(text or ""), active_secrets):
                    logger.warning("Blocked secret-like token from translation output for object {}", oid)
                    cleaned_translations[oid] = ""
                    scrubbed_ids.add(str(oid))
            if scrubbed_ids:
                result = replace(result, translations=cleaned_translations)
                for entry in data.get("translations") or []:
                    if isinstance(entry, dict) and str(entry.get("id")) in scrubbed_ids:
                        entry["translated_text"] = ""
                        entry["review"] = True
        if str(target_lang or "").lower() in {"vi", "vie", "vietnamese"}:
            for entry in data.get("translations") or []:
                if isinstance(entry, dict) and not str(entry.get("source") or "").strip():
                    ocr = next((str(item.get("text") or "")
                                for item in items if str(item.get("id")) == str(entry.get("id"))), "")
                    if ocr.strip():
                        entry["source"] = ocr
            result, data = _flag_untranslated_lines(result, data)
        roles, containers, review, answered, enlarge, colors, sources = {}, {}, set(scrubbed_ids) | set(result.review_ids), set(), set(), {}, {}
        for entry in data.get("translations") or []:
            if not isinstance(entry, dict) or str(entry.get("id")) not in ids:
                continue
            answered.add(str(entry["id"]))
            role = str(entry.get("role") or "").strip().lower()
            if role in TYPOGRAPHY_ROLES:
                roles[str(entry["id"])] = role
            container = str(entry.get("container") or "").strip().lower()
            if container in CONTAINERS:
                containers[str(entry["id"])] = container
            if entry.get("review") is True:
                review.add(str(entry["id"]))
            if entry.get("enlarge") is True:
                enlarge.add(str(entry["id"]))
            if str(entry.get("id")) in read_sources:
                sources[str(entry["id"])] = read_sources[str(entry["id"])]
            elif str(entry.get("source") or "").strip():
                sources[str(entry["id"])] = " ".join(str(entry["source"]).split())[:1000]
            if isinstance(entry.get("color"), str) and _HEX_COLOR.fullmatch(entry["color"].strip()):
                colors[str(entry["id"])] = entry["color"].strip().lower()
        fonts = {key: {"font_id": font_for(roles.get(key), containers.get(key), target_lang), "font_mode": "ai"}
                 for key in (result.font_choices or {})}
        if memory is not None:
            _, memory_data = (_drop_foreign_script(result, data)
                              if str(target_lang or "").lower() in {"vi", "vie", "vietnamese"}
                              else (result, data))
            memory_data = {**memory_data, "_reading_ranks": {
                str(item["id"]): item.get("_reading_rank", rank) for rank, item in enumerate(items)
            }}
            memory.update(slice_number or 0, memory_data,
                          {key: collapse_repeated_lines(value) for key, value in result.translations.items()
                           if key not in review},
                          [str(item["id"]) for item in items])
        item_speakers = {
            str(entry["id"]): " ".join(str(entry.get("speaker") or "").split())[:80]
            for entry in data.get("translations") or []
            if isinstance(entry, dict) and str(entry.get("id")) in ids
            and isinstance(entry.get("speaker"), str) and entry["speaker"].strip()
        }
        top_speakers = {str(k): " ".join(str(v).split())[:80] for k, v in (data.get("speakers") or {}).items()
                        if str(k) in ids and isinstance(v, str) and v.strip()} if isinstance(data.get("speakers"), dict) else {}
        speakers = {**item_speakers, **top_speakers}
        raw_unboxed = data.get("unboxed")
        unboxed_valid_type = raw_unboxed is None or isinstance(raw_unboxed, list)
        unboxed_entries = raw_unboxed if isinstance(raw_unboxed, list) else []
        checked_boxes = [_safe_unboxed_box(raw, w, h) for raw in unboxed_entries]
        unboxed = tuple(dict.fromkeys(box for box in checked_boxes if box is not None))
        return replace(
            result, font_choices=fonts, roles=roles, unboxed=unboxed, review_ids=frozenset(review), missing_ids=frozenset(ids - answered),
            coverage_complete=not result.truncated and unboxed_valid_type,
            enlarge_ids=frozenset(enlarge), colors=colors, containers=containers, sources=sources, speakers=speakers,
        )

    def translate_pages_batch(
        self,
        pages_spec: list[dict],
        *,
        api_key: str,
        source_lang: str,
        target_lang: str,
        memory: ChapterMemory | None = None,
        slice_total: int | None = None,
        setting: str | None = None,
        max_tokens: int = 8192,
    ) -> dict[int, VisionTranslationResult]:
        """Translate 2..3 consecutive light slices in ONE multi-image Vision LLM call (full resolution per slice)."""
        if not api_key.strip():
            raise ValueError(f"{self.provider.label} API key is not configured")
        if not pages_spec:
            return {}
        pages_spec = sorted(pages_spec, key=lambda spec: int(spec["page_index"]))
        if len(pages_spec) == 1:
            spec = pages_spec[0]
            res = self.translate_page(
                spec["original_path"], spec["cleaned_path"], spec["items"],
                api_key=api_key, source_lang=source_lang, target_lang=target_lang,
                memory=memory, slice_number=int(spec["page_index"]) + 1,
                slice_total=slice_total, elsewhere=spec.get("elsewhere") or (),
                setting=setting, _max_tokens=max_tokens, discover_empty=not spec["items"],
            )
            return {int(spec["page_index"]): res}

        real_map: dict[str, tuple[int, str]] = {}
        flat_objects: list[dict] = []
        marked_parts: list[tuple[str, str]] = []
        slice_nums: list[int] = []
        slice_dims: dict[str, list[int]] = {}
        elsewhere_by_slice: dict[str, list[list[int]]] = {}
        alias_num = 1

        for spec in pages_spec:
            orig = _read_image(spec["original_path"])
            pidx = int(spec["page_index"])
            snum = pidx + 1
            slice_nums.append(snum)
            slice_dims[str(snum)] = [int(orig.shape[1]), int(orig.shape[0])]

            page_objs: list[dict] = []
            for item in ordered_translation_items(spec["items"]):
                alias = str(alias_num)
                alias_num += 1
                real_map[alias] = (pidx, str(item["id"]))
                r = item.get("source_region") or item["region"]
                local_obj = {
                    "id": alias,
                    "source_text": item["text"],
                    "bbox_xyxy": [int(r[0]), int(r[1]), int(r[2]), int(r[3])],
                    **({"verified_balloon": True} if item.get("balloon_mask") else {}),
                    **({"max_chars": item["max_chars"]} if item.get("max_chars") else {}),
                }
                page_objs.append(local_obj)
                flat_objects.append({**local_obj, "slice": snum})

            page_elsewhere = spec.get("elsewhere") or ()
            if page_elsewhere:
                elsewhere_by_slice[str(snum)] = [list(map(int, b)) for b in page_elsewhere]
            marked_img = mark_objects(orig, page_objs, page_elsewhere)
            marked_parts.extend(encode_image_strips(marked_img, f"RAW SLICE {snum} WITH TEXT BOXES"))

        source_name = (
            "the original language shown in the image"
            if str(source_lang or "").lower() in {"", "auto"}
            else language_name(source_lang)
        )
        system = system_prompt(language_name(target_lang), target_lang, None, setting=setting)
        prompt = vision_user_prompt(memory, source_name, flat_objects, slice_numbers=slice_nums,
                                    slice_total=slice_total, slice_dimensions=slice_dims,
                                    elsewhere_by_slice=elsewhere_by_slice)
        if len(marked_parts) > len(pages_spec):
            prompt = append_vision_prompt(prompt, BATCH_OVERLAPPING_STRIPS)
        ids = set(real_map)
        try:
            result, data = self._request_with_budget(system, prompt, marked_parts, flat_objects, api_key=api_key,
                                                     ids=ids, max_tokens=max_tokens)
        except (ContextOverflow, OutputTruncated) as exc:
            recovered = {}
            for spec in pages_spec:
                pidx = int(spec["page_index"])
                try:
                    recovered[pidx] = self.translate_page(
                        spec["original_path"], spec["cleaned_path"], spec["items"], api_key=api_key,
                        source_lang=source_lang, target_lang=target_lang, memory=memory, slice_number=pidx + 1,
                        slice_total=slice_total, elsewhere=spec.get("elsewhere") or (), setting=setting,
                        _max_tokens=max_tokens, discover_empty=not spec["items"],
                    )
                except (RuntimeError, ValueError, OSError) as error:
                    recovered[pidx] = VisionTranslationResult(
                        {}, self.model, getattr(error, "usage", {}), getattr(error, "cost", None),
                        missing_ids=frozenset(str(i["id"]) for i in spec["items"]),
                        usage_by_stage={"vision": getattr(error, "usage", {})},
                        cost_by_stage={"vision": getattr(error, "cost", None)},
                    )
            first_page = int(pages_spec[0]["page_index"])
            recovered[first_page] = _with_attempt(recovered[first_page], exc.usage, exc.cost)
            return recovered

        if str(target_lang or "").lower() in {"vi", "vie", "vietnamese"}:
            result, data = _flag_untranslated_lines(result, data)

        # Boxes the model reports outside the marked objects must survive the
        # batch call: attribute each one to its slice so the per-page recovery
        # path can OCR and translate it instead of silently losing it.
        unboxed_by_page: dict[int, list[tuple[int, int, int, int]]] = {}
        raw_unboxed = data.get("unboxed")
        valid_coverage = (raw_unboxed is None or isinstance(raw_unboxed, list)) and not result.truncated
        for raw in raw_unboxed if isinstance(raw_unboxed, list) else []:
            if not isinstance(raw, dict):
                continue
            try:
                snum = int(raw.get("slice"))
            except (TypeError, ValueError):
                continue
            dims = slice_dims.get(str(snum))
            if not dims:
                continue
            box = _safe_unboxed_box(raw, int(dims[0]), int(dims[1]))
            if box is not None:
                page_boxes = unboxed_by_page.setdefault(snum - 1, [])
                if box not in page_boxes:
                    page_boxes.append(box)

        roles, containers, review, answered, enlarge, colors, sources = {}, {}, set(result.review_ids), set(), set(), {}, {}
        for entry in data.get("translations") or []:
            if not isinstance(entry, dict) or str(entry.get("id")) not in ids:
                continue
            aid = str(entry["id"])
            answered.add(aid)
            role = str(entry.get("role") or "").strip().lower()
            if role in TYPOGRAPHY_ROLES:
                roles[aid] = role
            container = str(entry.get("container") or "").strip().lower()
            if container in CONTAINERS:
                containers[aid] = container
            if entry.get("review") is True:
                review.add(aid)
            if entry.get("enlarge") is True:
                enlarge.add(aid)
            if isinstance(entry.get("color"), str) and _HEX_COLOR.fullmatch(entry["color"].strip()):
                colors[aid] = entry["color"].strip().lower()
            src = " ".join(str(entry.get("source") or "").split())[:1000]
            if src:
                sources[aid] = src

        item_speakers = {
            str(entry["id"]): " ".join(str(entry.get("speaker") or "").split())[:80]
            for entry in data.get("translations") or []
            if isinstance(entry, dict) and str(entry.get("id")) in ids
            and isinstance(entry.get("speaker"), str) and entry["speaker"].strip()
        }
        raw_speakers = data.get("speakers") if isinstance(data.get("speakers"), dict) else {}
        top_speakers = {
            str(k): " ".join(str(v or "").split())[:80]
            for k, v in raw_speakers.items()
            if str(k) in ids and isinstance(v, str) and v.strip()
        }
        speakers = {**item_speakers, **top_speakers}
        fonts = {
            aid: {"font_id": font_for(roles.get(aid), containers.get(aid), target_lang), "font_mode": "ai"}
            for aid in answered
        }
        memory_data = None
        if memory is not None:
            _, memory_data = (_drop_foreign_script(result, data)
                              if str(target_lang or "").lower() in {"vi", "vie", "vietnamese"}
                              else (result, data))

        per_page_cost = (
            round(result.estimated_cost_usd / max(1, len(pages_spec)), 6)
            if result.estimated_cost_usd is not None else None
        )
        out: dict[int, VisionTranslationResult] = {}
        for spec in pages_spec:
            pidx = int(spec["page_index"])
            page_aliases = {alias: oid for alias, (pi, oid) in real_map.items() if pi == pidx}
            if memory is not None and memory_data is not None:
                page_data = {
                    "translations": [{**entry, "id": page_aliases[str(entry["id"])]}
                                     for entry in memory_data.get("translations") or []
                                     if isinstance(entry, dict) and str(entry.get("id")) in page_aliases],
                    "speakers": {oid: speakers[alias] for alias, oid in page_aliases.items() if alias in speakers},
                    "glossary_updates": [{**e, "id": page_aliases[str(e["id"])]}
                                         for e in memory_data.get("glossary_updates") or []
                                         if isinstance(e, dict) and str(e.get("id")) in page_aliases],
                    "_reading_ranks": {str(item["id"]): item.get("_reading_rank", rank)
                                       for rank, item in enumerate(ordered_translation_items(spec["items"]))},
                }
                # Unattributed batch observations become visible only AFTER the batch.
                if pidx == int(pages_spec[-1]["page_index"]):
                    page_data["characters"] = memory_data.get("characters") or []
                    page_data["address"] = memory_data.get("address") or []
                memory.update(pidx + 1, page_data,
                              {oid: collapse_repeated_lines(result.translations.get(alias, ""))
                               for alias, oid in page_aliases.items() if alias not in review and alias in answered},
                              list(page_aliases.values()))
            out[pidx] = VisionTranslationResult(
                translations={oid: result.translations.get(a, "") for a, oid in page_aliases.items()},
                model=result.model,
                # One physical batch usage record, not one copy per page.
                usage=result.usage if pidx == int(pages_spec[0]["page_index"]) else {},
                estimated_cost_usd=per_page_cost,
                usage_by_stage={"vision": result.usage} if pidx == int(pages_spec[0]["page_index"]) else {},
                cost_by_stage={"vision": per_page_cost},
                review_ids=frozenset(oid for a, oid in page_aliases.items() if a in review),
                missing_ids=frozenset(oid for a, oid in page_aliases.items() if a not in answered),
                roles={oid: roles[a] for a, oid in page_aliases.items() if a in roles},
                containers={oid: containers[a] for a, oid in page_aliases.items() if a in containers},
                font_choices={oid: fonts[a] for a, oid in page_aliases.items() if a in fonts},
                colors={oid: colors[a] for a, oid in page_aliases.items() if a in colors},
                enlarge_ids=frozenset(oid for a, oid in page_aliases.items() if a in enlarge),
                sources={oid: sources[a] for a, oid in page_aliases.items() if a in sources},
                speakers={oid: speakers[a] for a, oid in page_aliases.items() if a in speakers},
                unboxed=tuple(unboxed_by_page.get(pidx, ())),
                truncated=result.truncated,
                coverage_complete=valid_coverage,
            )
        return out

    def _request_with_budget(self, system, prompt, marked, objects, *, api_key, ids, max_tokens):
        call = self._gemini if self.provider.protocol == "gemini" else self._openai
        # Gemini does not currently expose a reliably tested termination signal
        # in this adapter. Keep its legacy limit, as well as multi-image calls.
        limit = max_tokens if self.provider.protocol == "gemini" else output_budget(
            objects, legacy_limit=max_tokens, vision=True,
            images=len(marked) if isinstance(marked, list) else 1)
        try:
            result, data = call(system, prompt, marked, api_key=api_key, ids=ids, max_tokens=limit)
        except ContextOverflow as exc:
            compact = compact_vision_prompt(prompt)
            if compact == prompt:
                raise
            try:
                result, data = call(system, compact, marked, api_key=api_key, ids=ids, max_tokens=limit)
            except (RuntimeError, ValueError, OSError) as error:
                usage: dict = {}
                sum_usage_dicts(usage, exc.usage)
                sum_usage_dicts(usage, getattr(error, "usage", {}))
                other = getattr(error, "cost", None)
                cost = exc.cost + other if exc.cost is not None and other is not None else None
                error_type = type(error) if isinstance(error, BillableResponseError) else BillableResponseError
                raise error_type(str(error), usage, cost) from error
            return _with_attempt(result, exc.usage, exc.cost), data
        except OutputTruncated as exc:
            if limit >= max_tokens:
                raise
            try:
                result, data = call(system, prompt, marked, api_key=api_key, ids=ids, max_tokens=max_tokens)
            except (RuntimeError, ValueError, OSError) as replay_error:
                usage: dict = {}
                sum_usage_dicts(usage, exc.usage)
                sum_usage_dicts(usage, getattr(replay_error, "usage", {}))
                other = getattr(replay_error, "cost", None)
                cost = exc.cost + other if exc.cost is not None and other is not None else None
                error_type = type(replay_error) if isinstance(replay_error, BillableResponseError) else BillableResponseError
                raise error_type(str(replay_error), usage, cost) from replay_error
            return _with_attempt(result, exc.usage, exc.cost), data
        # A failed or partial replay must never discard valid salvaged entries.
        if limit < max_tokens and result.truncated:
            try:
                replay, replay_data = call(system, prompt, marked, api_key=api_key, ids=ids, max_tokens=max_tokens)
            except (RuntimeError, ValueError, OSError) as exc:
                logger.warning("Translation replay failed; retaining salvaged IDs: {}", str(exc)[:120])
                return _with_attempt(result, getattr(exc, "usage", {}), getattr(exc, "cost", None)), data
            first_entries = {str(e.get("id")): e for e in data.get("translations") or []
                             if isinstance(e, dict) and result.translations.get(str(e.get("id")))}
            entries = {str(e.get("id")): e for e in replay_data.get("translations") or []
                       if isinstance(e, dict) and str(e.get("id")) in ids}
            for key, entry in first_entries.items():
                if not replay.translations.get(key):
                    entries[key] = entry
            merged_data = {**replay_data, "translations": [entries[key] for key in sorted(entries, key=lambda k: (len(k), k))]}
            translations, fonts, merged_data = _parse_vision_payload(json.dumps(merged_data, ensure_ascii=False), ids)
            replay = replace(replay, translations=translations, font_choices=fonts)
            return _with_attempt(replay, result.usage, result.estimated_cost_usd), merged_data
        return result, data

    def _parse_with_repair(self, answer: str, ids: frozenset[str]):
        try:
            return _parse_vision_payload(answer, ids)
        except (ValueError, RuntimeError):
            repaired = api_proxy.repair_json_object(answer)
            if not repaired:
                raise
            parsed = _parse_vision_payload(json.dumps(repaired, ensure_ascii=False), ids)
            api_proxy.record_external_rescue(
                caller="translation",
                provider=self.provider.label,
                model=self.model,
                status="rescued",
                error_detail="JSON translation output malformed or truncated",
                error_category="malformed_json",
                rescue_action="Tự sửa JSON dịch bị lỗi/cắt",
                rescue_type="json_repair",
            )
            return parsed

    def _openai(self, system, prompt, marked, *, api_key, ids, max_tokens):
        url = str(self.provider.chat_url or "")
        if not url:
            raise ValueError("Provider does not have chat completions")
        if not self.provider.builtin:
            validate_url(url)
        prefix, suffix = split_vision_prompt(prompt)
        user_content: list[dict] = [{"type": "text", "text": prefix}] if prefix else []
        if isinstance(marked, list):
            for label, b64 in marked:
                user_content.append({"type": "text", "text": label})
                user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        else:
            user_content.append({"type": "text", "text": "RAW SLICE WITH TEXT BOXES"})
            user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{marked}"}})
        anchor = vision_recency_anchor(system)
        user_content.append({"type": "text", "text": suffix + anchor})
        messages = [
            {"role": "system", "content": system},
            *vision_fewshot_messages(system),
            {"role": "user", "content": user_content},
        ]
        payload = {
            "model": self.model,
            "messages": messages,
            "response_format": {"type": "json_object"},
            "max_tokens": max_tokens,
            "stream": False,
        }
        payload.update(self.provider.chat_completion_extras(self.model))
        for k, v in reasoning_payload_fields(self.model, stage="translate").items():
            payload.setdefault(k, v)
        response = None
        try:
            try:
                response, _, _ = api_proxy.proxy_post(
                    url=url,
                    headers={**auth_headers(self.provider, api_key), "Content-Type": "application/json",
                             **stage_headers(self.provider, "translate")},
                    payload=payload,
                    provider=self.provider,
                    api_key=api_key,
                    caller="translation",
                    timeout=(TRANSLATION_CONNECT_TIMEOUT_SECONDS, TRANSLATION_READ_TIMEOUT_SECONDS),
                    stream=False,
                    is_gemini=False,
                    allow_image_strip=False,
                    allow_local=self.provider.builtin,
                )
            except (requests.RequestException, HTTPException) as exc:
                raise RuntimeError(f"{self.provider.label} vision request failed") from exc
            status = int(getattr(response, "status_code", 0) or 0)
            if 300 <= status < 400:
                raise RuntimeError(f"{self.provider.label} redirected the image request")
            if not api_proxy.is_success_response(response):
                detail = _safe_error_detail(response, api_key.strip())
                if api_proxy.CONTEXT_OVERFLOW_RE.search(detail):
                    raise ContextOverflow(f"{self.provider.label} context overflow", {}, None)
                raise RuntimeError(f"{self.provider.label} HTTP {status}: {detail}")
            body = None
            try:
                body = response.json()
                answer = _extract_output_text(body)
            except (TypeError, KeyError, ValueError) as exc:
                choice = (body.get("choices") or [{}])[0] if isinstance(body, dict) else {}
                reason = choice.get("finish_reason") if isinstance(choice, dict) else None
                salvaged = _salvage_translation_entries(choice, ids) if reason == "length" else []
                if salvaged:
                    translations, font_choices, data = _parse_vision_payload(
                        json.dumps({"translations": salvaged}, ensure_ascii=False), ids)
                    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
                    cost = response_cost_usd(usage, self.provider.id, self.model, getattr(response, "headers", None))
                    return VisionTranslationResult(translations, str(body.get("model") or self.model), usage, cost, font_choices, truncated=True), data
                if reason == "length":
                    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
                    cost = response_cost_usd(usage, self.provider.id, self.model, getattr(response, "headers", None))
                    raise OutputTruncated(f"{self.provider.label} finish_reason=length", usage, cost) from exc
                usage = body.get("usage") if isinstance(body, dict) and isinstance(body.get("usage"), dict) else {}
                cost = response_cost_usd(usage, self.provider.id, self.model, getattr(response, "headers", None))
                raise BillableResponseError(f"{self.provider.label} returned no translation text", usage, cost) from exc
            usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
            cost = response_cost_usd(usage, self.provider.id, self.model, getattr(response, "headers", None))
            choice = (body.get("choices") or [{}])[0]
            truncated = isinstance(choice, dict) and choice.get("finish_reason") == "length"
            try:
                translations, font_choices, data = self._parse_with_repair(answer, ids)
            except (RuntimeError, ValueError) as exc:
                salvaged = _salvage_translation_entries(choice, ids) if truncated else []
                if not salvaged:
                    if truncated:
                        raise OutputTruncated(f"{self.provider.label} finish_reason=length", usage, cost) from exc
                    raise BillableResponseError(str(exc), usage, cost) from exc
                translations, font_choices, data = _parse_vision_payload(json.dumps({"translations": salvaged}, ensure_ascii=False), ids)
            return VisionTranslationResult(translations, str(body.get("model") or self.model), usage, cost, font_choices, truncated=truncated), data
        finally:
            if response is not None and hasattr(response, "close"):
                response.close()

    def _gemini(self, system, prompt, marked, *, api_key, ids, max_tokens):
        prefix, suffix = split_vision_prompt(prompt)
        inputs: list[dict] = [{"type": "text", "text": prefix}] if prefix else []
        if isinstance(marked, list):
            for label, b64 in marked:
                inputs.append({"type": "text", "text": label})
                inputs.append({"type": "image", "data": b64, "mime_type": "image/jpeg"})
        else:
            inputs.append({"type": "text", "text": "RAW SLICE WITH TEXT BOXES"})
            inputs.append({"type": "image", "data": marked, "mime_type": "image/jpeg"})
        inputs.append({"type": "text", "text": suffix + vision_recency_anchor(system)})
        payload = {
            "model": self.model, "store": False,
            "system_instruction": system,
            "input": inputs,
            "response_format": {"type": "text", "mime_type": "application/json", "schema": _TRANSLATIONS_SCHEMA},
            "generation_config": {
                "thinking_level": "minimal" if str(self.model or "").lower().startswith("gemma-") else "low",
                "max_output_tokens": max_tokens,
            },
        }
        response = None
        try:
            try:
                response, _, _ = api_proxy.proxy_post(
                    url=GEMINI_INTERACTIONS_URL,
                    headers={"Content-Type": "application/json", "x-goog-api-key": api_key.strip(), "Api-Revision": "2026-05-20"},
                    payload=payload,
                    provider=PROVIDERS["gemini"],
                    api_key=api_key,
                    caller="translation:gemini",
                    timeout=(TRANSLATION_CONNECT_TIMEOUT_SECONDS, TRANSLATION_READ_TIMEOUT_SECONDS),
                    stream=False,
                    is_gemini=True,
                    allow_image_strip=False,
                    allow_local=True,
                )
            except (requests.RequestException, HTTPException) as exc:
                raise RuntimeError("Gemini vision translation failed") from exc
            status = int(getattr(response, "status_code", 0) or 0)
            if 300 <= status < 400:
                raise RuntimeError("Gemini redirected the image request")
            if not api_proxy.is_success_response(response):
                detail = gemini_safe_error(response, api_key.strip())
                if api_proxy.CONTEXT_OVERFLOW_RE.search(detail):
                    raise ContextOverflow("Gemini context overflow", {}, None)
                raise RuntimeError(f"Gemini HTTP {status}: {detail}")
            try:
                body = response.json()
                answer = gemini_output_text(body)
            except (TypeError, KeyError, ValueError) as exc:
                raise RuntimeError("Gemini returned no translation text") from exc
            translations, font_choices, data = self._parse_with_repair(answer, ids)
            return VisionTranslationResult(
                translations, self.model,
                body.get("usage", {}) if isinstance(body, dict) and isinstance(body.get("usage"), dict) else {}, None,
                font_choices,
            ), data
        finally:
            if response is not None and hasattr(response, "close"):
                response.close()
