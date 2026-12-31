"""Flat line-based LLM output formats & dual parsers (flat-first, JSON fallback).

Replaces fragile nested JSON outputs on Pass 1, Pass 1.5, Pass 2, and Genre
classification so:
- Dialogue quotes/colons/pipes never break syntax.
- Partial truncation (finish_reason == "length") keeps all complete lines
  above the cut instead of discarding the entire chunk.
- Structural token scaffolding drops by ~75% while keeping exact Python dict
  return shapes for downstream checkpoints and caches.
"""
from __future__ import annotations

import re
from typing import Any

from app.ai_mode.vision_json import parse_json_object

_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE_LINE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*$")
_CODE1_LINE_RE = re.compile(r"^\s*\[code\s*1\]\s*$", re.I)
_PASS1_LINE_RE = re.compile(
    r"^\s*#?(\d+)\s*[|｜]\s*([^|｜]+?)\s*[|｜]\s*([^|｜]*?)\s*[|｜]\s*(.*)$"
)
_ARROW_RE = re.compile(r"\s*(?:->|→|=>)\s*")
_PASS2_META_RE = re.compile(r"^\s*@(setting|char|character|addr|address|term|glossary)\s*[:：]\s*(.+)$", re.I)
_PASS2_HASH_LINE_RE = re.compile(r"^\s*#(\d+)\s*[:：]\s*(.*)$")
_PASS2_BARE_LINE_RE = re.compile(r"^\s*(\d+)\s*[:：]\s*(.*)$")


def _clean_raw_lines(raw_text: str, *, truncated: bool = False) -> list[str]:
    text = _THINK_RE.sub("", str(raw_text or "")).strip("\r\n")
    lines = text.splitlines()
    if truncated and lines and not str(raw_text or "").endswith(("\n", "\r")):
        # Drop only the final cut-off line so all complete lines above survive.
        lines = lines[:-1]
    out: list[str] = []
    for ln in lines:
        if _FENCE_LINE_RE.match(ln) or _CODE1_LINE_RE.match(ln):
            continue
        out.append(ln)
    return out


def _unescape_line_breaks(value: str) -> str:
    return value.replace("\\n", "\n").strip()


def parse_pass1_flat_lines(
    raw_text: str,
    *,
    allowed_ids: set[int] | None = None,
    truncated: bool = False,
) -> dict[str, Any]:
    """Parse Pass 1 flat lines (`id | kind | spk -> to | src`) with JSON fallback."""
    items: list[dict[str, Any]] = []
    for ln in _clean_raw_lines(raw_text, truncated=truncated):
        m = _PASS1_LINE_RE.match(ln)
        if not m:
            continue
        seq = int(m.group(1))
        if allowed_ids is not None and seq not in allowed_ids:
            continue
        kind = m.group(2).strip().lower()
        pair_raw = m.group(3).strip()
        src = _unescape_line_breaks(m.group(4))
        parts = _ARROW_RE.split(pair_raw, maxsplit=1) if pair_raw else []
        spk = parts[0].strip() if len(parts) >= 1 and parts[0].strip() not in ("", "-") else "?"
        to = parts[1].strip() if len(parts) >= 2 and parts[1].strip() not in ("", "-") else "?"
        items.append({"id": seq, "src": src, "kind": kind, "spk": spk, "to": to})
    if items:
        return {"items": items}
    if "{" in str(raw_text or ""):
        data = parse_json_object(raw_text)
        if isinstance(data, dict):
            return data
    return {"items": []}


def parse_pass2_flat_lines(
    raw_text: str,
    *,
    expected_ids: set[int] | None = None,
    truncated: bool = False,
) -> dict[str, Any]:
    """Parse Pass 2 flat lines (`@meta` + `#id: text`) with JSON fallback."""
    setting = ""
    characters: dict[str, str] = {}
    address_matrix: dict[str, str] = {}
    glossary: dict[str, str] = {}
    translations: list[dict[str, Any]] = []
    seen_first_entry = False

    for ln in _clean_raw_lines(raw_text, truncated=truncated):
        stripped = ln.strip()
        if not stripped:
            continue
        mm = _PASS2_META_RE.match(stripped)
        if mm:
            seen_first_entry = True
            tag = mm.group(1).lower()
            val = mm.group(2).strip()
            if tag == "setting":
                setting = val.split()[0].strip().lower() if val else setting
            elif tag in ("char", "character") and "=" in val:
                k, v = val.split("=", 1)
                if k.strip() and v.strip():
                    characters[k.strip()] = v.strip()
            elif tag in ("addr", "address") and "=" in val:
                k, v = val.split("=", 1)
                if k.strip() and v.strip():
                    address_matrix[k.strip()] = v.strip()
            elif tag in ("term", "glossary") and "=" in val:
                k, v = val.split("=", 1)
                if k.strip() and v.strip():
                    glossary[k.strip()] = v.strip()
            continue

        mh = _PASS2_HASH_LINE_RE.match(ln)
        if mh:
            seen_first_entry = True
            tid = int(mh.group(1))
            if expected_ids is None or tid in expected_ids:
                translations.append({"id": tid, "text": _unescape_line_breaks(mh.group(2))})
            continue

        mb = _PASS2_BARE_LINE_RE.match(ln)
        if mb and expected_ids is not None and int(mb.group(1)) in expected_ids:
            seen_first_entry = True
            tid = int(mb.group(1))
            translations.append({"id": tid, "text": _unescape_line_breaks(mb.group(2))})
            continue

        # Continuation line for wrapped dialogue when model emits raw newline.
        if seen_first_entry and translations and not stripped.startswith("{") and not stripped.startswith("}"):
            translations[-1]["text"] = (
                (translations[-1]["text"] + "\n" + stripped).strip()
                if translations[-1]["text"]
                else stripped
            )

    if translations:
        out: dict[str, Any] = {"translations": translations}
        if setting:
            out["setting"] = setting
        if characters:
            out["characters"] = characters
        if address_matrix:
            out["address_matrix"] = address_matrix
        if glossary:
            out["glossary"] = glossary
        return out

    if "{" in str(raw_text or ""):
        data = parse_json_object(raw_text)
        if isinstance(data, dict):
            return data
    return {"translations": []}


def format_pass2_script_lines(chunk: list[dict[str, Any]]) -> str:
    """Compact flat script representation for Pass 2 input (~70% fewer tokens than JSON)."""
    lines: list[str] = []
    for entry in chunk:
        tid = entry.get("id")
        kind = str(entry.get("kind") or "speech")
        mc = entry.get("max_chars")
        spk = str(entry.get("spk") or "?")
        to = str(entry.get("to") or "?")
        src = str(entry.get("src") or "").replace("\n", "\\n")
        ocr = str(entry.get("ocr") or "").replace("\n", "\\n").strip()
        meta = f"{kind}, <={mc}" if mc else kind
        line = f"#{tid} [{meta}] {spk} -> {to}: {src}"
        if ocr:
            line += f" [ocr: {ocr}]"
        lines.append(line)
    return "\n".join(lines)


def parse_pass15_flat(raw_text: str, box_count: int) -> list[int] | None:
    """Parse flat comma/space-separated Pass 1.5 IDs or NONE; returns None to let JSON fallback run."""
    text = _THINK_RE.sub("", str(raw_text or "")).strip()
    if not text or ("{" in text and '"save"' in text):
        return None
    # Strip code fences
    cleaned_lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not _FENCE_LINE_RE.match(ln)]
    if not cleaned_lines:
        return None
    joined = " ".join(cleaned_lines).strip()
    if joined.upper() in ("NONE", "EMPTY", "[]", "0"):
        return []
    # Accept strictly numbers separated by commas/spaces/semicolons
    if not re.fullmatch(r"[\d\s,;]+", joined):
        return None
    out: list[int] = []
    for tok in re.split(r"[\s,;]+", joined):
        if not tok:
            continue
        n = int(tok)
        if not 1 <= n <= box_count:
            raise ValueError(f"pass15: save entry {n} out of range 1..{box_count}")
        if n not in out:
            out.append(n)
    return sorted(out)
