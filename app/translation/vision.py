"""Shared translation text hygiene helpers used by render and editorial gates."""
from __future__ import annotations

import re
import unicodedata


PLACEHOLDER_TRANSLATIONS = {
    "n/a", "na", "n/a.", "none", "none.", "null", "undefined", "[n/a]", "(n/a)", "not applicable",
}


def collapse_repeated_lines(text: str) -> str:
    if not isinstance(text, str):
        return text
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) > 1 and len(set(lines)) == 1:
        return lines[0]
    return text


_FOREIGN_SCRIPT = re.compile(
    "[\u1100-\u11ff\u3040-\u30ff\u3130-\u318f\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]"
)
_ENGLISH_WORDS = frozenset(
    "the and with you your of is are was were its it's this that for my we what i".split()
)
_WEAK_ENGLISH_WORDS = frozenset("to me in on".split())
_ENGLISH_CONTENT_WORDS = frozenset(
    "senior brother sister problem school teacher student please thanks thank sorry hello goodbye "
    "friend friends family father mother morning tonight today tomorrow yesterday people person "
    "woman women children world think thought want need help stop wait come look know good great "
    "little first never always really very much many thing things something nothing everything "
    "everyone somebody nobody where when why how which whose about after before because could "
    "should would there here then".split()
)
# Words that are common Titlecase comic/UI/action phrases (not personal names),
# checked only inside the proper-name-only echo exemption in is_untranslated_leak.
_COMMON_TITLECASE_NON_NAMES = frozenset(
    "attack now skill activated level up down mission failed complete completed clear cleared "
    "quest system error warning danger power magic sword shield battle fight kill die dead death "
    "win lose game over start end open close next back chapter episode part page stage floor "
    "rank class status window alert notice target locked unlocked acquired obtained gained lost "
    "hit miss critical damage heal defend guard retreat charge fire ice wind dark light shadow "
    "blood king queen lord master knight guild dungeon tower gate portal dragon demon monster "
    "room hall academy records ruins northern southern eastern western european".split()
)
_NAME_PARTICLES = frozenset({"de", "del", "della", "la", "le", "van", "von", "da", "di", "du", "el", "al", "st"})


def _is_proper_name_shape(raw_words: list[str]) -> bool:
    """True for Titlecase/initial/Mc-prefixed/particle personal names (1-4 tokens)."""
    if not raw_words or len(raw_words) > 4:
        return False
    has_substantive_name = False
    for idx, w in enumerate(raw_words):
        if w.lower() in _NAME_PARTICLES and 0 < idx < len(raw_words) - 1 or (
            w.lower() in _NAME_PARTICLES and idx == 0 and len(raw_words) >= 2
        ):
            continue
        if len(w) == 1 and w.isupper():
            continue
        if w[:1].isupper() and any(c.islower() for c in w[1:]) and not w.isupper():
            has_substantive_name = True
            continue
        return False
    return has_substantive_name
_CONFUSABLES = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201c": '"', "\u201d": '"', "\u201e": '"',
    "\u00a0": " ", "\u2026": "...", "\u2014": "-", "\u2013": "-",
})
_ZERO_WIDTH = ("\u200b", "\u200c", "\u200d", "\ufeff")
_ASCII_WORD = re.compile(r"[A-Za-z]+")
_WORD = re.compile(r"[^\W\d_]+")
_BARE_VIETNAMESE = frozenset(
    "khong mot nguoi cua dang duoc nhung chung toi nay that roi cung minh phai trong nhu thanh dieu ngay".split()
)
_HANGUL = re.compile(r"[\uac00-\ud7a3\u1100-\u11ff\u3130-\u318f]")
_VOWELS = frozenset("aeiou")


def _normalize_for_script_check(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(text or ""))
    normalized = normalized.translate(_CONFUSABLES)
    for char in _ZERO_WIDTH:
        normalized = normalized.replace(char, "")
    return "".join(
        " " if char.isspace() else ("" if unicodedata.category(char) == "Cf" else char)
        for char in normalized
    )


def _ascii_words(text: str) -> list[str]:
    return _ASCII_WORD.findall(unicodedata.normalize("NFKC", text or ""))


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


_SINGLE_WORD_EN_LEAKS: frozenset[str] = frozenset({
    "honestly", "seriously", "really", "wait", "stop", "what", "why", "please",
    "sorry", "thanks", "damn", "crap", "huh", "whoa", "wow", "aagh", "ugh",
    "gah", "ack", "huff", "hey", "yeah", "nope", "fine", "sure", "maybe",
    "whatever", "obviously", "actually", "literally", "exactly", "enough",
    "quiet", "hurry", "run", "help", "look", "listen", "no", "yes", "well",
})

_KEEP_VERBATIM_ASCII: frozenset[str] = frozenset({
    "hp", "mp", "xp", "exp", "lv", "lvl", "ok", "npc", "boss", "sss", "ss",
    "sr", "ssr", "ui", "ai", "vs", "ko", "id", "max", "min", "km", "cm", "kg",
})


def is_untranslated_leak(
    vi_text: str,
    raw_source: str = "",
    *,
    target_lang: str = "vi",
    allowed_terms: set[str] | frozenset[str] | None = None,
) -> bool:
    """~0ms guard catching untranslated English lines, 1-word EN leaks, and ASCII source echoes."""
    if str(target_lang or "vi").strip().lower() != "vi":
        return False
    text = str(vi_text or "").strip()
    if not text:
        return False
    norm = _normalize_for_script_check(text)
    words = [w.lower() for w in _letter_words(norm)]
    if not words:
        return False
    if allowed_terms:
        low_text = " ".join(words)
        allowed_low = {str(t).strip().lower() for t in allowed_terms if str(t).strip()}
        if low_text in allowed_low or text.lower() in allowed_low:
            return False
    if all(w in _KEEP_VERBATIM_ASCII for w in words):
        return False
    if _FOREIGN_SCRIPT.search(norm):
        return True
    if _untranslated_english(text):
        return True
    if not _has_non_ascii_letter(norm):
        if len(words) == 1 and words[0] in _SINGLE_WORD_EN_LEAKS:
            return True
        src_norm = _normalize_for_script_check(str(raw_source or ""))
        src_words = [w.lower() for w in _letter_words(src_norm)]
        if src_words and not _has_non_ascii_letter(src_norm):
            joined = " ".join(words)
            if joined == " ".join(src_words) and sum(len(w) for w in words) >= 3:
                # Proper-name-only line (Academy ch5 p020: source
                # '"ESMERALDA RISNERGER."', model returned the name in
                # Titlecase): the correct rendering IS the name verbatim.
                # Flagging it as a leak dropped the id after repair
                # returned the same name, blanking a cleaned bubble.
                # All-caps echoes (untranslated signs/sentences) and any
                # known English word stay leaks.
                raw_words = _letter_words(norm)
                if (_is_proper_name_shape(raw_words)
                        and not any(w in _SINGLE_WORD_EN_LEAKS
                                    or w in _ENGLISH_WORDS
                                    or w in _ENGLISH_CONTENT_WORDS
                                    or w in _COMMON_TITLECASE_NON_NAMES
                                    for w in words)):
                    return False
                if len(words) >= 2 or words[0] in _SINGLE_WORD_EN_LEAKS or words[0] in _ENGLISH_WORDS or words[0] in _ENGLISH_CONTENT_WORDS:
                    return True
    return False


def _missing_diacritics(text: str) -> bool:
    for line in text.splitlines():
        line = _normalize_for_script_check(line)
        if _has_non_ascii_letter(line):
            continue
        words = [word.lower() for word in _ascii_words(line)]
        if sum(word in _BARE_VIETNAMESE for word in words) >= 2:
            return True
    return False


def _line_is_latin_noise(line: str) -> bool:
    words = _ascii_words(line)
    if any(len(word) >= 2 for word in words) or _has_non_ascii_letter(line):
        return False
    normalized = _normalize_for_script_check(line)
    return "/" in normalized or len(words) >= 2


def _latin_noise(text: str) -> bool:
    return any(_line_is_latin_noise(line) for line in str(text or "").splitlines())


def _line_is_hangul_misread(source: str, line: str) -> bool:
    if not _HANGUL.search(source or ""):
        return False
    if _has_non_ascii_letter(line):
        return False
    words = _ascii_words(line)
    return bool(words) and not any(
        char.lower() in _VOWELS for word in words for char in word
    )


def _hangul_misread(source: str, text: str) -> bool:
    if not _HANGUL.search(source or ""):
        return False
    return any(_line_is_hangul_misread(source, line) for line in str(text or "").splitlines())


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
