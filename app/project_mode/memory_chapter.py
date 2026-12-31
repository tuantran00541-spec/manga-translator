"""memory_chapter.md — per-project chapter memory, updated after each chapter.

Structure (user design, 2026-12-26):
1. Characters and how many times each appears, per chapter.
2. Translation principles and things to watch.
3. What happened in the most recent chapter (the closing section).

The model writes the latest-chapter summary after translation; counts and
rules are merged deterministically so re-running a chapter is idempotent.
"""
from __future__ import annotations

import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.config import BASE_DIR

_LOCK = threading.Lock()
MAX_RULES = 60
MAX_SUMMARY = 4000

HEAD_CHARACTERS = "## Nhân vật và số lần xuất hiện"
HEAD_RULES = "## Nguyên tắc dịch và điều cần để tâm"
HEAD_LATEST = "## Diễn biến chapter gần nhất"


def _dir(project_id: str) -> Path:
    override = os.getenv("MANGA_PROJECT_MEMORY_DIR", "").strip()
    base = Path(override) if override else BASE_DIR / "data" / "project_mode"
    cleaned = re.sub(r"[^A-Za-z0-9-]", "", str(project_id or ""))[:64]
    return base / cleaned


def memory_path(project_id: str) -> Path:
    return _dir(project_id) / "memory_chapter.md"


def _clean(value: object, limit: int = 300) -> str:
    return " ".join(str(value or "").split())[:limit]


def empty_state() -> dict:
    return {"characters": {}, "rules": [], "latest_label": "", "latest_summary": ""}


def parse(text: str) -> dict:
    state = empty_state()
    section = ""
    latest_lines: list[str] = []
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if line == HEAD_CHARACTERS:
            section = "characters"; continue
        if line == HEAD_RULES:
            section = "rules"; continue
        if line == HEAD_LATEST:
            section = "latest"; continue
        if section == "characters" and line.startswith("|") and "---" not in line:
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) >= 4 and cells[0] and cells[0] != "Nhân vật":
                per_chapter = {}
                for part in cells[3].split(","):
                    label, _, count = part.strip().rpartition(":")
                    if label and count.strip().isdigit():
                        per_chapter[label.strip()] = int(count)
                if per_chapter:
                    state["characters"][cells[0]] = per_chapter
        elif section == "rules" and line.startswith("- "):
            rule = _clean(line[2:], 300)
            if rule and rule not in state["rules"]:
                state["rules"].append(rule)
        elif section == "latest":
            if line.startswith("**Chapter:**"):
                state["latest_label"] = _clean(line.removeprefix("**Chapter:**"), 200)
            elif line:
                latest_lines.append(line)
    state["latest_summary"] = "\n".join(latest_lines).strip()[:MAX_SUMMARY]
    return state


def render(project_name: str, state: dict) -> str:
    lines = [f"# Bộ nhớ chương — {_clean(project_name, 200) or 'Project'}", ""]
    lines += [HEAD_CHARACTERS, "",
              "| Nhân vật | Tổng số lần xuất hiện | Ở chapter gần nhất | Theo từng chương |",
              "|---|---:|---:|---|"]
    latest_label = state.get("latest_label") or ""
    rows = []
    for name, per_chapter in (state.get("characters") or {}).items():
        total = sum(per_chapter.values())
        rows.append((total, name, per_chapter))
    for total, name, per_chapter in sorted(rows, key=lambda r: (-r[0], r[1].lower())):
        by_chapter = ", ".join(f"{label}:{count}" for label, count in per_chapter.items())
        lines.append(f"| {name} | {total} | {per_chapter.get(latest_label, 0)} | {by_chapter} |")
    if not rows:
        lines.append("| (chưa có) | 0 | 0 | - |")
    lines += ["", HEAD_RULES, ""]
    rules = [_clean(r, 300) for r in state.get("rules") or [] if _clean(r, 300)][-MAX_RULES:]
    lines += [f"- {rule}" for rule in rules] or ["- (chưa có)"]
    lines += ["", HEAD_LATEST, ""]
    if latest_label:
        lines.append(f"**Chapter:** {latest_label}")
        lines.append("")
    lines.append((state.get("latest_summary") or "(chưa có chapter nào hoàn tất)")[:MAX_SUMMARY])
    lines.append("")
    return "\n".join(lines)


def _quarantine_corrupt(path: Path) -> Path:
    """Move a corrupt memory file aside instead of overwriting it."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    target = path.with_name(f"{path.name}.corrupt-{stamp}-{uuid.uuid4().hex[:8]}")
    path.replace(target)  # raises if it cannot: caller must not overwrite
    return target


def read(project_id: str, project_name: str = "") -> str:
    try:
        return memory_path(project_id).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return render(project_name, empty_state())


def story_notes_context(project_id: str, base_notes: str = "", limit: int = 1500) -> str:
    """Base story_notes + memory_chapter rules/latest, fitted to ``limit``.

    This is the wiring that makes chapter N+1 actually read what chapter N
    taught memory_chapter.md; without it the file was write-only. Memory
    (newest rules + latest summary) is reserved space first so a long base
    note cannot truncate it away.
    """
    base = str(base_notes or "").strip()
    limit = max(0, limit)
    try:
        state = parse(memory_path(project_id).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return base[:limit]
    rules = [r for r in state.get("rules") or [] if r and r != "(chưa có)"][-20:]
    summary_part = ""
    if state.get("latest_summary"):
        label = state.get("latest_label") or "chapter trước"
        summary_part = f"Diễn biến {label}: {state['latest_summary']}"
    if not rules and not summary_part:
        return base[:limit]
    full_memory = "\n".join(
        part for part in (
            "Nguyên tắc từ bộ nhớ chương: " + "; ".join(rules) if rules else "",
            summary_part,
        ) if part)
    if not base:
        memory_budget = limit
    else:
        # Protect concise user base_notes intact (up to half of limit), while
        # still reserving at least half of limit for chapter memory.
        base_keep = min(len(base), limit // 2)
        memory_budget = min(len(full_memory), max(0, limit - base_keep - 1))
    # Never let a long summary starve rules to 0 chars: cap summary to at most
    # 550 chars (and at most 55% of memory_budget) when rules are present.
    if summary_part and rules:
        summary_cap = min(550, max(120, int(memory_budget * 0.55)))
        summary = summary_part[:summary_cap]
    else:
        summary = summary_part[:memory_budget]
    rules_budget = memory_budget - len(summary) - (1 if summary and rules else 0)
    rules_part = ""
    if rules and rules_budget > 0:
        prefix = "Nguyên tắc từ bộ nhớ chương: "
        kept: list[str] = []
        used = len(prefix)
        for rule in reversed(rules):
            add = len(rule) + (2 if kept else 0)
            if used + add > rules_budget:
                break
            kept.append(rule)
            used += add
        if kept:
            rules_part = prefix + "; ".join(reversed(kept))
        elif rules_budget > len(prefix):
            # Not even the newest rule fits whole; keep its head rather
            # than dropping the newest guidance entirely.
            rules_part = (prefix + rules[-1])[:rules_budget]
    memory = "\n".join(part for part in (rules_part, summary) if part)
    if not memory:
        return base[:limit]
    if not base:
        return memory[:limit]
    return (base[: max(0, limit - len(memory) - 1)] + "\n" + memory)[:limit]


def update_after_chapter(
    project_id: str,
    project_name: str,
    chapter_label: str,
    character_counts: dict[str, int],
    rules: list[str],
    latest_summary: str,
) -> str:
    """Merge one finished chapter into memory_chapter.md and return its text.

    Idempotent per chapter label: re-running the same chapter replaces its
    counts instead of double-counting.
    """
    label = _clean(chapter_label, 200) or "chapter"
    with _LOCK:
        path = memory_path(project_id)
        try:
            state = parse(path.read_text(encoding="utf-8"))
        except UnicodeDecodeError:
            # Corrupt encoding: preserve the bytes aside, then rebuild
            # from empty instead of crashing the chapter finish or
            # silently erasing the file on the save below.
            _quarantine_corrupt(path)
            state = empty_state()
        except OSError:
            state = empty_state()
        for name, count in (character_counts or {}).items():
            clean_name = _clean(name, 80).replace("|", "/")
            if not clean_name:
                continue
            try:
                n = max(0, int(count))
            except (TypeError, ValueError):
                continue
            state["characters"].setdefault(clean_name, {})[label] = n
        def _rule_key(rule_text: str) -> str | None:
            m_pair = re.match(r"^(Xưng hô)\s*:\s*(.+?)\s*(?:->|→|=>)\s*(.+?)\s*:", rule_text, re.I)
            if m_pair:
                return f"addr:{m_pair.group(2).strip().lower()}->{m_pair.group(3).strip().lower()}"
            m_eq = re.match(r"^(Tên|Thuật ngữ)\s*:\s*(.+?)\s*=", rule_text, re.I)
            if m_eq:
                return f"{m_eq.group(1).strip().lower()}:{m_eq.group(2).strip().lower()}"
            if rule_text.lower().startswith("bối cảnh:"):
                return "notes"
            return None

        for rule in rules or []:
            clean_rule = _clean(rule, 300)
            if not clean_rule:
                continue
            rk = _rule_key(clean_rule)
            if rk is not None:
                # Supersede conflicting older rule for the same entity/pair.
                state["rules"] = [r for r in state["rules"] if _rule_key(r) != rk]
                state["rules"].append(clean_rule)
            elif clean_rule not in state["rules"]:
                state["rules"].append(clean_rule)
        state["rules"] = state["rules"][-MAX_RULES:]  # keep newest, drop oldest
        state["latest_label"] = label
        if str(latest_summary or "").strip():
            state["latest_summary"] = validate_summary(latest_summary)
        text = render(project_name, state)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".md.tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
        return text


def count_appearances(characters: list[str], texts: list[str]) -> dict[str, int]:
    """Count name mentions in chapter text (no floor: absent = 0)."""
    blob = "\n".join(texts or [])
    counts: dict[str, int] = {}
    for name in characters or []:
        clean_name = _clean(name, 80)
        if not clean_name:
            continue
        mentions = len(re.findall(re.escape(clean_name), blob, flags=re.I))
        # Also count the last word (surname/given name) when it is distinctive.
        parts = clean_name.split()
        if len(parts) > 1 and len(parts[-1]) >= 3:
            mentions = max(mentions, len(re.findall(rf"\b{re.escape(parts[-1])}\b", blob, flags=re.I)))
        counts[clean_name] = mentions
    return counts


def rules_from_memory(series: dict, cast_bible: dict | None = None) -> list[str]:
    from app.series_memory import is_generic_cast_label, _is_generated_memory_notes

    rules: list[str] = []
    for entry in series.get("names") or []:
        src = str(entry.get("source") or "").strip()
        if src and not is_generic_cast_label(src):
            rules.append(f"Tên: {src} = {entry.get('target')}")
    for entry in series.get("terms") or []:
        rules.append(f"Thuật ngữ: {entry.get('source')} = {entry.get('target')}")
    for entry in series.get("address") or []:
        frm = str(entry.get("from") or "").strip()
        to = str(entry.get("to") or "").strip()
        if frm and to and not is_generic_cast_label(frm) and not is_generic_cast_label(to):
            rules.append(
                f"Xưng hô: {frm} -> {to}: "
                f"{str(entry.get('self', '')).strip()} / {str(entry.get('other', '')).strip()}")
    if series.get("notes") and not _is_generated_memory_notes(series.get("notes")):
        rules.append(f"Bối cảnh: {_clean(series['notes'], 300)}")
    cast = cast_bible or {}
    for source, target in (cast.get("glossary") or {}).items():
        if str(source or "").strip() and not is_generic_cast_label(source):
            rules.append(f"Thuật ngữ: {source} = {target}")
    for pair, forms in (cast.get("address_matrix") or {}).items():
        parts = re.split(r"\s*(?:->|→|=>)\s*", str(pair or "").strip(), maxsplit=1)
        if len(parts) == 2 and not is_generic_cast_label(parts[0]) and not is_generic_cast_label(parts[1]):
            f_parts = [p.strip() for p in str(forms or "").split("/", 1)]
            norm_forms = f"{f_parts[0]} / {f_parts[1]}" if len(f_parts) == 2 else str(forms or "").strip()
            rules.append(f"Xưng hô: {parts[0].strip()} -> {parts[1].strip()}: {norm_forms}")
    seen, out = set(), []
    for rule in rules:
        clean_rule = _clean(rule, 300)
        if clean_rule and clean_rule.lower() not in seen:
            seen.add(clean_rule.lower()); out.append(clean_rule)
    return out[:MAX_RULES]


def chapter_texts_and_cast(manifest: dict) -> tuple[list[str], list[str], dict]:
    texts: list[str] = []
    for page in manifest.get("pages") or []:
        for obj in page.get("text_objects") or []:
            for field in ("translation", "source_text", "text"):
                value = str(obj.get(field) or "").strip()
                if value:
                    texts.append(value)
                    break
    cast = manifest.get("cast_bible") or {}
    characters = list((cast.get("characters") or {}).keys())
    return texts, characters, cast


MAX_SUMMARY_CHARS = 1400
MAX_SUMMARY_SENTENCES = 9


def validate_summary(text: str) -> str:
    """Keep the model-written section neat, ordered and concise.

    Only the latest-chapter section may be long, and even it is capped:
    strip markdown/headings, drop duplicate lines, keep at most
    MAX_SUMMARY_SENTENCES sentences / MAX_SUMMARY_CHARS characters,
    cutting at a sentence boundary.
    """
    lines = []
    seen = set()
    for raw in str(text or "").splitlines():
        line = raw.strip().lstrip("#").strip()
        line = re.sub(r"^\*\*(.+)\*\*$", r"\1", line)
        if not line or line.lower() in seen:
            continue
        seen.add(line.lower())
        lines.append(line)
    body = " ".join(lines)
    sentences = re.split(r"(?<=[.!?…])\s+", body)
    body = " ".join(sentences[:MAX_SUMMARY_SENTENCES]).strip()
    if len(body) > MAX_SUMMARY_CHARS:
        cut = body[:MAX_SUMMARY_CHARS]
        boundary = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        body = cut[: boundary + 1].strip() if boundary > 200 else cut.strip()
    return body


def fallback_summary(chapter_label: str, texts: list[str]) -> str:
    lines = [t for t in texts if len(t) > 12][:3]
    tail = [t for t in texts if len(t) > 12][-2:]
    body = " ".join(lines + tail)
    return _clean(f"{chapter_label}: {body}", 1200) if body else f"{chapter_label}: (không có thoại)"


def summarize_with_model(
    provider_id: str,
    model: str,
    target_lang: str,
    chapter_label: str,
    texts: list[str],
    characters: list[str],
    cancel_check=None,
) -> tuple[str, bool, dict]:
    """Ask the project model to write the latest-chapter section.

    Goes through api_proxy.proxy_post (the standard path): 429/quota
    rescue, key-pool rotation, circuit breaker + lane failover, and
    request-ledger accounting. Returns (summary, model_written, meta).
    The extract fallback is last resort only and is logged/reported in
    meta["fallback_reason"]; it never silently replaces a rescuable call.
    """
    from app.logging_config import logger

    sample = "\n".join(texts)[:12000]
    if not sample.strip():
        return fallback_summary(chapter_label, texts), False, {"fallback_reason": "no dialogue"}
    if cancel_check is not None and cancel_check():
        return fallback_summary(chapter_label, texts), False, {"fallback_reason": "cancelled"}
    lang_name = "tiếng Việt" if target_lang == "vi" else target_lang
    prompt = (
        f"Bạn là người ghi bộ nhớ chương cho một bộ truyện. Dưới đây là toàn bộ "
        f"thoại đã dịch của {chapter_label}. Nhân vật: {', '.join(characters) or '(chưa rõ)'}.\n"
        f"Viết phần \"Diễn biến chapter gần nhất\" bằng {lang_name}, ngăn nắp và "
        f"đúng trình tự thời gian, theo đúng schema này:\n"
        f"1) Mở đầu chapter: 1 câu.\n"
        f"2) Biến cố chính theo thứ tự xảy ra: 3-5 câu, mỗi sự kiện một câu, "
        f"không lặp lại, không suy diễn ngoài thoại.\n"
        f"3) Kết chapter dừng ở đâu: 1 câu.\n"
        f"4) Điều cần nhớ cho chapter sau: đúng 1 câu, bắt đầu bằng "
        f"\"Điều cần nhớ:\" nếu tiếng Việt.\n"
        f"Tổng tối đa 8 câu, tối đa 180 từ, một đoạn văn duy nhất. "
        f"Chỉ viết đoạn diễn biến, không tiêu đề, không gạch đầu dòng, "
        f"không bịa sự kiện, không bình luận.\n\nThoại:\n{sample}"
    )
    meta: dict = {}
    try:
        from app import api_proxy
        from app.ai_providers import auth_headers, reasoning_payload_fields
        from app.secret_store import get_provider_api_key
        from app.translation.helpers import resolve_text_provider
        from app.translation.request_ledger import RequestLedger, active_ledger

        provider = resolve_text_provider(provider_id)
        if not provider.chat_url:
            raise RuntimeError("provider has no chat completions")
        api_key = get_provider_api_key(provider.id, provider_label=provider.label)
        if not api_key:
            raise RuntimeError("no API key configured")
        model_name = model or provider.default_translation_model or provider.default_qc_model
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            **reasoning_payload_fields(model_name, stage="translate", provider_id=provider.id),
        }
        # Ledger: reuse the job ledger only while it can still admit this
        # caller. A closed ledger (job finish closes it before project
        # memory runs) or a configured chapter plan (whose caller allowlist
        # excludes ai_mode:memory_chapter) would deny admission and lose
        # the summary to the extract fallback; use a fresh ledger then so
        # cost/attempts are still accounted (bug14).
        ledger = active_ledger.get()
        if ledger is not None:
            snap = ledger.snapshot()
            if snap.get("closed") or snap.get("limits") is not None:
                ledger = None
        own_ledger = ledger is None
        if own_ledger:
            ledger = RequestLedger()
            token = active_ledger.set(ledger)
        try:
            response, _final_payload, proxy_meta = api_proxy.proxy_post(
                url=provider.chat_url,
                headers={**auth_headers(provider, api_key), "Content-Type": "application/json"},
                payload=payload,
                provider=provider,
                api_key=api_key,
                caller="ai_mode:memory_chapter",
                timeout=(15, 180),
                stream=False,
                is_gemini=False,
                allow_local=provider.builtin,
                cancel_check=cancel_check,
            )
        finally:
            if own_ledger:
                active_ledger.reset(token)
        meta["proxy"] = proxy_meta
        meta["ledger"] = ledger.snapshot()
        try:
            status = int(getattr(response, "status_code", 0) or 0)
            if not api_proxy.is_success_response(response):
                raise RuntimeError(f"HTTP {status}")
            body = response.json()
            content = validate_summary(body["choices"][0]["message"]["content"])
        finally:
            if hasattr(response, "close"):
                response.close()
        if content:
            return content, True, meta
        raise RuntimeError("empty model summary")
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"[:300]
        logger.warning("memory_chapter model summary failed, extract fallback: {}", reason)
        meta["fallback_reason"] = reason
        return fallback_summary(chapter_label, texts), False, meta
