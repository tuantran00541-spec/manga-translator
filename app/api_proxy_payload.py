"""Stateless API proxy payload rescue, image downsizing, JSON repair, and error classification."""
from __future__ import annotations

import base64
import copy
import json
import re
from typing import Any

import cv2
import numpy as np

from app.logging_config import logger

TRANSIENT_STATUS_CODES = frozenset({408, 409, 500, 502, 503, 504})


QUOTA_RE = re.compile(
    r"\b(?:insufficient_quota|quota[_\s-]*exceeded|exceeded your current quota|"
    r"rate[_\s-]*limit(?:ed)?|rate_limit_exceeded|too many requests|"
    r"requests per min(?:ute)?|tokens per min(?:ute)?|"
    r"insufficient\s+(?:balance|credits|funds)|out of credits|billing|payment required)\b",
    re.I,
)
IMAGE_LIMIT_RE = re.compile(
    r"(?:too many images|maximum.*?\bimages?\b|max(?:imum)?[_\s-]*(?:number of\s*)?images?|"
    r"at most\s*\d+\s*images?|up to\s*\d+\s*images?|only supports?\s*(?:up to\s*)?\d+\s*images?|"
    r"exceeds?\s*(?:the\s*)?(?:maximum\s*)?(?:\d+\s*)?images?|image(?:s)?\s+(?:limit|count)|"
    r"vision is not supported|does not support images?|image input.*not supported)",
    re.I,
)
TOOL_LIMIT_RE = re.compile(
    r"(?:too many (?:tools|functions|function declarations)|"
    r"(?:tools|functions|function declarations)\s*(?:array|list)?\s*(?:must have|length|count|limit|max|exceed|too long|too many)|"
    r"(?:max(?:imum)?|at most|up to|no more than|<=)\s*\d+\s*(?:tools|functions|function declarations))",
    re.I,
)
TOOLS_UNSUPPORTED_RE = re.compile(
    r"(?:does not support\s*(?:tools|function)|(?:tools|function calling|tool use)\s*(?:is|are)?\s*(?:not supported|disabled|unsupported|not allowed)|"
    r"unknown field\s*['\"]?tools['\"]?|unsupported parameter[:\s'\"]*tools)",
    re.I,
)
PAYLOAD_LARGE_RE = re.compile(
    r"(?:request entity too large|payload too large|body too large|content too large|"
    r"image(?:s)?\s+(?:is\s+)?too (?:large|big)|size exceeds|maximum.*(?:mb|bytes|size|dimension|width|height|pixels?)|exceeds.*mb|dimensions?\s+(?:exceed|too)|image\s+dimensions?)",
    re.I,
)
CONTEXT_OVERFLOW_RE = re.compile(
    r"(?:context_length_exceeded|maximum context length|prompt is too long|"
    r"input is too long|request too many tokens|token limit exceeded|exceeds the context window|"
    r"too many input tokens|maximum number of tokens)",
    re.I,
)
TOKEN_CAP_RE = re.compile(r"max_(?:completion_|output_)?tokens", re.I)
SYSTEM_ROLE_RE = re.compile(
    r"(?:system\s+(?:role|message|prompt)s?\s*(?:is|are)?\s*(?:not supported|unsupported|not allowed|invalid)|"
    r"developer\s+instruction.*not supported|invalid role[:\s'\"]*system)",
    re.I,
)

OPTIONAL_FIELDS = (
    "response_format",
    "reasoning_effort",
    "stream_options",
    "parallel_tool_calls",
    "temperature",
    "top_p",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "store",
    "modalities",
    "verbosity",
    "reasoning",
)

# Postprocess repair tools outrank generic core tools when trimming: losing
# edit_box/edit_text_layout silently left the model unable to fix anything
# while believing it still could (forensic audit 2026-12-12, step 6).
REPAIR_TOOL_ORDER = (
    "inspect_page_comparison",
    "edit_box",
    "edit_text_layout",
    "clean_region",
    "preserve_region",
    "skip_pages",
    "app_crop_inspect",
    "app_edit_boxes",
    "app_edit_text_object",
    "app_repaint_region",
    "app_restore_region",
    "app_skip_pages",
)

CORE_TOOL_ORDER = (
    "read_file",
    "edit_file",
    "write_file",
    "list_dir",
    "search",
    "glob",
    "run_command",
    "ask_user",
    "todo_write",
    "web_fetch",
    "web_search",
)


def is_quota_or_rate_limit(status_code: int, detail: str) -> bool:
    """Return True for HTTP 429/402 or billing/quota errors that proxy must skip."""
    if status_code in (402, 429):
        return True
    if not detail:
        return False
    if IMAGE_LIMIT_RE.search(detail) or TOOL_LIMIT_RE.search(detail) or CONTEXT_OVERFLOW_RE.search(detail):
        return False
    return bool(QUOTA_RE.search(detail))


def extract_limit_number(detail: str, noun_pattern: str, ceiling: int) -> int | None:
    """Parse numeric cap near a noun (e.g. 'at most 4 images', 'max 64 tools')."""
    if not detail:
        return None
    patterns = (
        rf"(?:max(?:imum)?(?:\s+number\s+of)?|at most|up to|no more than|limit(?:ed)? to|<=|<)\s*[:=]?\s*(\d+)\s*(?:{noun_pattern})",
        rf"(?:{noun_pattern})\s*(?:count\s*)?(?:<=|<|max(?:imum)?|limit(?:ed)?(?:\s+to)?)\s*[:=]?\s*(\d+)",
        rf"\b(\d+)\s*(?:{noun_pattern})\b",
    )
    found: list[int] = []
    for pat in patterns:
        for match in re.finditer(pat, detail, re.I):
            val = int(match.group(1))
            if 0 <= val < ceiling:
                found.append(val)
    return min(found) if found else None


def is_tools_limit_error(detail: str, tool_count: int) -> bool:
    """Return True if an error indicates too many tools rather than zero tool support."""
    if tool_count <= 1 or not detail:
        return False
    if TOOL_LIMIT_RE.search(detail):
        return True
    if "tool" in detail.lower() or "function" in detail.lower():
        cap = extract_limit_number(detail, r"tools?|functions?|declarations?", tool_count)
        return cap is not None and cap >= 1
    return False


def _tool_name(tool: dict) -> str:
    fn = tool.get("function") if isinstance(tool, dict) else None
    if isinstance(fn, dict) and fn.get("name"):
        return str(fn["name"])
    return str((tool or {}).get("name") or "") if isinstance(tool, dict) else ""


def dropped_repair_tools(before: list[dict], after: list[dict]) -> list[str]:
    """Repair tools present before a trim but gone after, in repair order."""
    kept = {_tool_name(t) for t in after}
    present = {_tool_name(t) for t in before}
    return [name for name in REPAIR_TOOL_ORDER if name in present and name not in kept]


def _inject_system_or_folded_note(payload: dict, note: str, *, fold_system: bool = False) -> None:
    """Attach a proxy note without re-introducing role=system when fold_system is active."""
    msgs = payload.get("messages")
    if not isinstance(msgs, list):
        payload["messages"] = [{"role": "user" if fold_system else "system", "content": note}]
        return
    if not fold_system:
        for msg in msgs:
            if isinstance(msg, dict) and msg.get("role") in ("system", "developer") and isinstance(msg.get("content"), str):
                if note not in msg["content"]:
                    msg["content"] = f"{msg['content']}\n\n{note}"
                return
        msgs.insert(0, {"role": "system", "content": note})
        return
    for msg in msgs:
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                if note not in content:
                    msg["content"] = f"{note}\n\n{content}" if content else note
                return
            if isinstance(content, list):
                msg["content"] = [{"type": "text", "text": note}, *content]
                return
    msgs.insert(0, {"role": "user", "content": note})


def _note_dropped_repair_tools(payload: dict, dropped: list[str], *, fold_system: bool = False) -> None:
    """Tell the model which repair tools the provider cap removed.

    Trimming used to drop edit_box/edit_text_layout/skip_pages silently: the
    model kept planning repairs it could no longer perform.
    """
    note = (
        "[Hệ thống: giới hạn provider đã cắt bớt tools; các tool sửa chữa sau "
        f"KHÔNG khả dụng trong request này: {', '.join(dropped)}. Đừng gọi chúng; "
        "nếu việc sửa cần một tool đã bị cắt, hãy báo rõ là không sửa được thay vì giả vờ đã sửa.]"
    )
    _inject_system_or_folded_note(payload, note, fold_system=fold_system)


def trim_openai_tools(tools: list[dict], detail: str) -> tuple[list[dict], int]:
    """Reduce OpenAI tool list to fit provider cap.

    Repair tools (inspect/edit/clean/preserve/skip) rank first, then generic
    core tools, then the rest in original order. Dropping a repair tool is
    logged here and surfaced to the model by callers via
    dropped_repair_tools()/_note_dropped_repair_tools().
    """
    total = len(tools)
    cap = extract_limit_number(detail, r"tools?|functions?|declarations?", total)
    target = max(1, cap) if cap and 1 <= cap < total else max(1, total // 2)
    rank = {name: idx for idx, name in enumerate((*REPAIR_TOOL_ORDER, *CORE_TOOL_ORDER))}
    core = [t for t in tools if _tool_name(t) in rank]
    core.sort(key=lambda t: rank[_tool_name(t)])
    rest = [t for t in tools if _tool_name(t) not in rank]
    trimmed = (core + rest)[:target]
    dropped = dropped_repair_tools(tools, trimmed)
    if dropped:
        logger.warning("API Proxy trim tools {} -> {} dropped repair tools: {}", total, target, ", ".join(dropped))
    return trimmed, target


def count_payload_images(payload: dict, *, is_gemini: bool = False) -> int:
    """Count image attachments across OpenAI messages or Gemini inputs."""
    count = 0
    if is_gemini:
        for item in payload.get("input") or []:
            if isinstance(item, dict) and item.get("type") == "image":
                count += 1
        return count
    for msg in payload.get("messages") or []:
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("image_url", "input_image", "image"):
                    count += 1
    return count


def rescue_payload_images_limit(
    payload: dict,
    detail: str,
    *,
    is_gemini: bool = False,
    allow_strip_all: bool = False,
) -> tuple[dict, str] | None:
    """Keep newest N images (or remove all if vision unsupported when explicitly allowed)."""
    total = count_payload_images(payload, is_gemini=is_gemini)
    if total == 0:
        return None
    vision_unsupported = bool(re.search(r"does not support images?|vision is not supported|no image|not support image", detail, re.I))
    cap = 0 if vision_unsupported else extract_limit_number(detail, r"images?", total)
    target = 0 if cap == 0 else (cap if cap and 1 <= cap < total else max(1, total // 2))
    if target >= total:
        target = max(0, total - 1)
    if target == 0 and not allow_strip_all:
        return None
    updated = copy.deepcopy(payload)
    drop_count = total - target
    note = "[Ảnh đã ẩn: model không hỗ trợ thị giác]" if target == 0 else f"[Ảnh cũ đã rút gọn để khớp giới hạn {target} ảnh/request]"
    dropped = 0
    if is_gemini:
        new_inputs = []
        for item in updated.get("input") or []:
            if isinstance(item, dict) and item.get("type") == "image" and dropped < drop_count:
                dropped += 1
                new_inputs.append({"type": "text", "text": note})
            else:
                new_inputs.append(item)
        updated["input"] = new_inputs
    else:
        for msg in updated.get("messages") or []:
            content = msg.get("content") if isinstance(msg, dict) else None
            if not isinstance(content, list):
                continue
            new_parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("image_url", "input_image", "image") and dropped < drop_count:
                    dropped += 1
                    new_parts.append({"type": "text", "text": note})
                else:
                    new_parts.append(part)
            msg["content"] = new_parts
    desc = f"Rút gọn ảnh trong request: {total} → {target}" if target > 0 else f"Gỡ {total} ảnh do model không hỗ trợ thị giác"
    return updated, desc


def parse_dimension_caps(detail: str) -> dict[str, int | None]:
    """Parse provider size caps from an error detail (S2).

    The old regex took the FIRST ``N px`` in the message, which is often
    the offending image's actual size ("image is 4000px, maximum is
    2048px" -> cap 4000, no shrink). Only numbers anchored to cap words
    (max/at most/limit/exceed/<=) count; WxH, separate width/height caps,
    and byte caps (MB/KB) are recognised too.
    """
    text = str(detail or "")
    caps: dict[str, int | None] = {"max_side": None, "max_w": None, "max_h": None, "max_bytes": None}
    def _set(key: str, val: int) -> None:
        if val > 0 and (caps[key] is None or val < caps[key]):
            caps[key] = val
    for m in re.finditer(
            r"(?:max(?:imum)?|at most|limit(?:ed)?(?:\s+to)?|exceeds?|<=|<)\D{0,24}?(\d{2,5})\s*[x×]\s*(\d{2,5})",
            text, re.I):
        _set("max_w", int(m.group(1))); _set("max_h", int(m.group(2)))
    for axis, key in (("width", "max_w"), ("height", "max_h")):
        for m in re.finditer(
                rf"{axis}\D{{0,24}}?(?:max(?:imum)?|at most|limit(?:ed)?(?:\s+to)?|exceeds?|<=|<)\D{{0,12}}?(\d{{2,5}})",
                text, re.I):
            _set(key, int(m.group(1)))
        for m in re.finditer(
                rf"(?:max(?:imum)?|at most|limit(?:ed)?(?:\s+to)?)\s+{axis}\D{{0,12}}?(\d{{2,5}})",
                text, re.I):
            _set(key, int(m.group(1)))
    for m in re.finditer(
            r"(?:max(?:imum)?|at most|limit(?:ed)?(?:\s+to)?|exceeds?|<=|<)\D{0,24}?(\d{3,5})\s*(?:px|pixels?)",
            text, re.I):
        _set("max_side", int(m.group(1)))
    for m in re.finditer(
            r"(?:max(?:imum)?|at most|limit(?:ed)?(?:\s+to)?|exceeds?|<=|<)\D{0,24}?(\d+(?:\.\d+)?)\s*(mb|kb|bytes?)",
            text, re.I):
        mult = {"mb": 1024 * 1024, "kb": 1024, "byte": 1, "bytes": 1}[m.group(2).lower()]
        _set("max_bytes", int(float(m.group(1)) * mult))
    return caps


def _shrink_b64_image_with_mime(raw_b64: str, max_side: int, quality: int, *,
                                max_w: int | None = None, max_h: int | None = None,
                                max_bytes: int | None = None) -> tuple[str, str] | None:
    try:
        raw_bytes = base64.b64decode(raw_b64, validate=False)
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        h, w = img.shape[:2]
        # S2: the old scale floored at 256/min-side, so a narrow-tall image
        # (200x8000) got scale=1.0 and never shrank under a height cap.
        # Cap the longest side / each axis directly.
        scale = min(1.0, max_side / max(h, w))
        if max_w:
            scale = min(scale, max_w / w)
        if max_h:
            scale = min(scale, max_h / h)
        if scale >= 1.0 and max(h, w) > 512 and not (max_w or max_h or max_bytes):
            # Downsize only runs after a provider size error; an image
            # already under the rung side must still shrink relatively,
            # else re-encode at scale 1 changes nothing and the 413
            # rescue stalls (1600px image vs 2048 rung).
            scale = 0.85
        has_alpha = img.ndim == 3 and img.shape[2] == 4
        cur_quality = quality
        for _ in range(7):
            work = img
            if scale < 1.0:
                work = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                                  interpolation=cv2.INTER_AREA)
            suffix = ".png" if has_alpha else ".jpg"
            options = [cv2.IMWRITE_PNG_COMPRESSION, 9] if has_alpha else [cv2.IMWRITE_JPEG_QUALITY, cur_quality]
            ok, buf = cv2.imencode(suffix, work, options)
            if not ok:
                return None
            shrunk = base64.b64encode(buf.tobytes()).decode("ascii")
            if not max_bytes or len(buf) <= max_bytes:
                # Dimension-capped output counts even if re-encode is not
                # smaller in bytes; otherwise require a real saving.
                if scale < 1.0 or len(shrunk) < len(raw_b64):
                    return shrunk, "image/png" if has_alpha else "image/jpeg"
                return None
            if cur_quality > 45 and not has_alpha:
                cur_quality = max(45, cur_quality - 15)
            else:
                scale *= 0.75
        return None
    except Exception:
        return None


def _image_parts(payload: dict, is_gemini: bool):
    if is_gemini:
        return [part for part in payload.get("input") or []
                if isinstance(part, dict) and part.get("type") == "image" and part.get("data")]
    return [part for msg in payload.get("messages") or [] if isinstance(msg, dict)
            for part in (msg.get("content") if isinstance(msg.get("content"), list) else [])
            if isinstance(part, dict) and part.get("type") == "image_url"]


def downsize_payload_images(payload: dict, attempt: int = 1, *, is_gemini: bool = False,
                            original_payload: dict | None = None,
                            detail: str = "") -> tuple[dict, bool]:
    """Shrink embedded images only after a provider size-limit error.

    Images are sent at original pixels/lossless by default; this runs
    solely on a real provider limit. When the error names a dimension
    or byte cap, shrink to that number; otherwise step down gently
    (2048/q90 -> 1536/q82 -> 1024/q72), never the old 1024/q68 cliff.
    """
    # Bug5: rung ladder extended past the old 1024 floor — attempt 4+ used
    # to re-encode at the same 1024 rung, burning rescue attempts without
    # getting smaller, until the loop gave up without splitting.
    sides = (2048, 1536, 1024, 768, 512)
    qualities = (90, 82, 72, 64, 56)
    idx = min(max(0, attempt - 1), len(sides) - 1)
    max_side, quality = sides[idx], qualities[idx]
    caps = parse_dimension_caps(detail or "")
    if caps["max_side"]:
        max_side = min(max_side, caps["max_side"])
    updated = copy.deepcopy(payload)
    changed = False
    if original_payload is not None:
        original_parts = _image_parts(original_payload, is_gemini)
        current_parts = _image_parts(updated, is_gemini)
        if len(original_parts) == len(current_parts):
            for current, original in zip(current_parts, original_parts):
                if is_gemini:
                    current["data"] = original["data"]
                    current["mime_type"] = original.get("mime_type", "image/jpeg")
                else:
                    current["image_url"] = copy.deepcopy(original["image_url"])

    if is_gemini:
        for item in updated.get("input") or []:
            if isinstance(item, dict) and item.get("type") == "image" and item.get("data"):
                shrunk = _shrink_b64_image_with_mime(str(item["data"]), max_side, quality, max_w=caps["max_w"], max_h=caps["max_h"], max_bytes=caps["max_bytes"])
                if shrunk:
                    item["data"], item["mime_type"] = shrunk
                    changed = True
        return updated, changed

    for msg in updated.get("messages") or []:
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            url = str((part.get("image_url") or {}).get("url") or "")
            if not url.startswith("data:image/") or ";base64," not in url:
                continue
            _, _, b64_part = url.partition(";base64,")
            shrunk = _shrink_b64_image_with_mime(b64_part, max_side, quality, max_w=caps["max_w"], max_h=caps["max_h"], max_bytes=caps["max_bytes"])
            if shrunk:
                data, mime = shrunk
                part["image_url"]["url"] = f"data:{mime};base64,{data}"
                changed = True
    return updated, changed


def compact_payload_context(payload: dict, *, is_gemini: bool = False) -> tuple[dict, bool]:
    """Shorten older middle messages/tool outputs when context length overflows."""
    updated = copy.deepcopy(payload)
    if is_gemini:
        inputs = updated.get("input") or []
        changed = False
        for item in inputs[:-2]:
            if isinstance(item, dict) and item.get("type") == "text" and len(str(item.get("text") or "")) > 800:
                item["text"] = str(item["text"])[:600] + "\n...[đã rút gọn ngữ cảnh cũ]"
                changed = True
        return updated, changed

    msgs = updated.get("messages") or []
    if len(msgs) <= 2:
        changed = False
        for msg in msgs:
            # L3: never truncate system/developer — it carries the output
            # contract; truncating it to fit context silently drops rules.
            if (isinstance(msg, dict) and msg.get("role") not in ("system", "developer")
                    and isinstance(msg.get("content"), str) and len(msg["content"]) > 4000):
                msg["content"] = msg["content"][:3200] + "\n...[đã rút gọn ngữ cảnh]"
                changed = True
        return updated, changed

    # L3: retain ALL leading system/developer messages, not just the first.
    keep_head = 0
    while keep_head < len(msgs) and isinstance(msgs[keep_head], dict) \
            and msgs[keep_head].get("role") in ("system", "developer"):
        keep_head += 1
    keep_tail = min(4, max(1, len(msgs) - keep_head))
    middle_end = len(msgs) - keep_tail
    changed = False
    if middle_end <= keep_head:
        # No disposable middle (e.g. system+developer+one huge user):
        # truncate the non-system tail, retain system verbatim (L3).
        for msg in msgs[keep_head:]:
            if (isinstance(msg, dict) and msg.get("role") not in ("system", "developer")
                    and isinstance(msg.get("content"), str) and len(msg["content"]) > 4000):
                msg["content"] = msg["content"][:3200] + "\n...[đã rút gọn ngữ cảnh]"
                changed = True
        return updated, changed
    if middle_end > keep_head:
        for msg in msgs[keep_head:middle_end]:
            if (isinstance(msg, dict) and msg.get("role") not in ("system", "developer")
                    and isinstance(msg.get("content"), str) and len(msg["content"]) > 300):
                msg["content"] = msg["content"][:220] + "\n...[đã nén lịch sử cũ]"
                changed = True
        if not changed and middle_end - keep_head >= 2:
            cut = keep_head + max(1, (middle_end - keep_head) // 2)
            while cut < middle_end and isinstance(msgs[cut], dict) and msgs[cut].get("role") == "tool":
                cut += 1
            if cut < middle_end:
                updated["messages"] = msgs[:keep_head] + msgs[cut:]
                changed = True
    return updated, changed


def fold_system_messages(payload: dict) -> tuple[dict, bool]:
    """Merge system/developer messages into the first user message."""
    msgs = payload.get("messages") or []
    sys_texts = []
    rest = []
    for msg in msgs:
        if isinstance(msg, dict) and msg.get("role") in ("system", "developer"):
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                sys_texts.append(content.strip())
            continue
        rest.append(copy.deepcopy(msg))
    if not sys_texts:
        return payload, False
    prefix = "\n\n".join(sys_texts)
    updated = copy.deepcopy(payload)
    if rest and isinstance(rest[0], dict) and rest[0].get("role") == "user":
        first_content = rest[0].get("content")
        if isinstance(first_content, str):
            rest[0]["content"] = f"{prefix}\n\n{first_content}"
        elif isinstance(first_content, list):
            rest[0]["content"] = [{"type": "text", "text": prefix}, *first_content]
    else:
        rest.insert(0, {"role": "user", "content": prefix})
    updated["messages"] = rest
    return updated, True


def _append_json_hint(payload: dict, *, is_gemini: bool = False) -> None:
    hint = "\nReturn strictly a valid JSON object without markdown prose."
    if is_gemini:
        inputs = payload.get("input") or []
        if inputs and isinstance(inputs[-1], dict) and inputs[-1].get("type") == "text":
            if "json" not in str(inputs[-1].get("text") or "").lower():
                inputs[-1]["text"] = f"{inputs[-1]['text']}{hint}"
        return
    msgs = payload.get("messages") or []
    for msg in msgs:
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            if "json object" not in msg["content"].lower():
                msg["content"] = f"{msg['content']}{hint}"
            return


def strip_rejected_fields(
    payload: dict,
    detail: str,
    *,
    api_base: str = "",
    model: str = "",
    is_gemini: bool = False,
    persist: bool = True,
    api_key: str = "",
) -> tuple[dict, list[str]]:
    """Remove optional payload parameters refused by the model/gateway."""
    updated = copy.deepcopy(payload)
    removed: list[str] = []
    lower = detail.lower()
    if is_gemini:
        gen = updated.get("generation_config")
        if isinstance(gen, dict):
            for key in ("thinking_level", "thinking_budget"):
                if key in gen and (key in lower or "thinking" in lower):
                    gen.pop(key, None)
                    removed.append(f"generation_config.{key}")
        if "response_format" in updated and ("response_format" in lower or "schema" in lower):
            updated.pop("response_format", None)
            removed.append("response_format")
            _append_json_hint(updated, is_gemini=True)
        return updated, removed

    for key in OPTIONAL_FIELDS:
        if key in updated and (key in lower or key.replace("_", " ") in lower):
            updated.pop(key, None)
            removed.append(key)
            if key == "response_format":
                _append_json_hint(updated, is_gemini=False)
    if not removed and ("extra" in lower or "unknown" in lower or "unsupported" in lower or "not permitted" in lower):
        for key in OPTIONAL_FIELDS:
            if key in updated:
                updated.pop(key, None)
                removed.append(key)
                if key == "response_format":
                    _append_json_hint(updated, is_gemini=False)
    if persist and removed and api_base and model:
        from app.api_proxy import (
            _LOCK,
            _base_key,
            _key_fingerprint,
            _purge_expired_locked,
            _store_refused_locked,
        )
        with _LOCK:
            _purge_expired_locked()
            _store_refused_locked(_base_key(api_base), model, _key_fingerprint(api_key), removed)
    return updated, removed


def adjust_token_limit(payload: dict, detail: str, *, is_gemini: bool = False) -> tuple[dict, str] | None:
    """Adapt max_tokens / max_completion_tokens / max_output_tokens on token limit errors."""
    updated = copy.deepcopy(payload)
    lower = detail.lower()
    if is_gemini:
        gen = updated.get("generation_config")
        if isinstance(gen, dict) and isinstance(gen.get("max_output_tokens"), int):
            asked = gen["max_output_tokens"]
            named = [int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", detail)]
            fallback = min(asked // 2, 16384) if asked > 32768 else asked // 2
            lower_val = max((n for n in named if 128 <= n < asked), default=fallback)
            if lower_val < 256:
                gen.pop("max_output_tokens", None)
                return updated, f"Bỏ giới hạn max_output_tokens ({asked})"
            gen["max_output_tokens"] = lower_val
            return updated, f"Giảm max_output_tokens {asked} -> {lower_val}"
        return None

    if "max_tokens" in updated and "max_completion_tokens" in lower and "use" in lower:
        val = updated.pop("max_tokens")
        updated["max_completion_tokens"] = val
        return updated, "Đổi max_tokens -> max_completion_tokens"

    for key in ("max_tokens", "max_completion_tokens"):
        val = updated.get(key)
        if not isinstance(val, int):
            continue
        named = [int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", detail)]
        fallback = min(val // 2, 16384) if val > 32768 else val // 2
        lower_val = max((n for n in named if 256 <= n < val), default=fallback)
        if lower_val < 1024:
            updated.pop(key, None)
            return updated, f"Bỏ trường {key} ({val})"
        updated[key] = lower_val
        return updated, f"Giảm {key} {val} -> {lower_val}"
    return None


def strip_tools_fallback(payload: dict, *, fold_system: bool = False) -> tuple[dict, bool]:
    """Remove native tools from OpenAI payload and summarize tool specs in system text."""
    tools = payload.get("tools")
    if not tools:
        return payload, False
    updated = copy.deepcopy(payload)
    removed = updated.pop("tools") or []
    updated.pop("tool_choice", None)
    updated.pop("parallel_tool_calls", None)
    names = []
    for item in removed[:30]:
        fn = item.get("function") if isinstance(item, dict) else None
        name = (fn or {}).get("name") or (item or {}).get("name")
        if name:
            names.append(str(name))
    if names:
        note = f"[Lưu ý hệ thống: Model không hỗ trợ native tools; hãy trả lời trực tiếp bằng văn bản/JSON. Công cụ liên quan: {', '.join(names)}]"
        _inject_system_or_folded_note(updated, note, fold_system=fold_system)
    return updated, True


def repair_json_text(raw: str) -> str:
    """Repair common LLM JSON output defects (think blocks, fences, escapes, commas, truncation)."""
    text = str(raw or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if text.startswith("```"):
        text = re.sub(r"^\s*```(?:json)?\s*\n?", "", text)
        text = re.sub(r"\n?\s*```\s*$", "", text).strip()
    text = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", text)
    text = re.sub(r",\s*([}\]])", r"\1", text)
    return text


def repair_json_object(raw: str) -> dict | None:
    """Best-effort repair and parse of a JSON object string; returns None if unrecoverable."""
    text = repair_json_text(raw)
    start = text.find("{")
    if start < 0:
        return None
    candidate = text[start:]
    for attempt_text in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
        try:
            obj, _ = json.JSONDecoder().raw_decode(attempt_text)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    # Attempt to close unbalanced string / brackets when output was truncated cleanly.
    stack: list[str] = []
    in_str = False
    escaped = False
    for ch in candidate:
        if escaped:
            escaped = False
            continue
        if in_str:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in ("{", "["):
            stack.append("}" if ch == "{" else "]")
        elif ch in ("}", "]") and stack and stack[-1] == ch:
            stack.pop()
    if stack:
        closed = candidate.rstrip()
        if in_str:
            closed += '"'
        closed = re.sub(r",\s*$", "", closed)
        closed += "".join(reversed(stack))
        closed = re.sub(r",\s*([}\]])", r"\1", closed)
        try:
            obj = json.loads(closed)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    return None


def classify_http_error(status_code: int, detail: str, payload: dict, *, is_gemini: bool = False) -> str:
    """Classify an HTTP error response into an actionable rescue category."""
    if is_quota_or_rate_limit(status_code, detail):
        return "quota_or_limit"
    if status_code in (401, 403):
        return "auth"
    if status_code == 413 or PAYLOAD_LARGE_RE.search(detail):
        return "payload_too_large"
    if status_code in TRANSIENT_STATUS_CODES:
        return "transient_5xx"
    if status_code in (404, 405):
        if re.search(r"model.*not found|does not exist|no such model", detail, re.I):
            return "model_not_found"
        return "endpoint_404_405"
    if 400 <= status_code < 500:
        tools = payload.get("tools") or []
        if tools and is_tools_limit_error(detail, len(tools)):
            return "too_many_tools"
        if tools and TOOLS_UNSUPPORTED_RE.search(detail):
            return "tools_unsupported"
        if count_payload_images(payload, is_gemini=is_gemini) > 0 and IMAGE_LIMIT_RE.search(detail):
            return "too_many_images"
        if payload.get("stream") and re.search(r"\bstream\b", detail, re.I) and "stream_options" not in detail.lower():
            return "stream_unsupported"
        if SYSTEM_ROLE_RE.search(detail):
            return "system_role_unsupported"
        if CONTEXT_OVERFLOW_RE.search(detail) or TOKEN_CAP_RE.search(detail):
            return "token_or_context_limit"
        if any(k in detail.lower() or k.replace("_", " ") in detail.lower() for k in (*OPTIONAL_FIELDS, "thinking")):
            return "unsupported_field"
        return "other_client_error"
    return "other"

