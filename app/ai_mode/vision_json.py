"""Strict JSON extraction and [code 1] marker parsing for LLM vision/text responses."""
from __future__ import annotations

import json
import re

from app import api_proxy

CODE_1_MARKER = "[code 1]"


def extract_code_1_marker(content: str) -> bool:
    """True when the model appended the [code 1] clean/blur flag."""
    return bool(re.search(r"\[code\s*1\]", str(content or ""), re.I))


def parse_json_object(content: str) -> dict:
    source = str(content or "").strip()
    code_1 = extract_code_1_marker(source)
    if code_1:
        # Marker lives after the JSON object (or, from weaker models,
        # inside a trailing field); strip it so parsing/rendering stay
        # clean and surface it as a flag instead of dialogue text.
        source = re.sub(r"\[code\s*1\]", "", source, flags=re.I).strip()
    if source.startswith("```"):
        source = source.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        data = json.loads(source)
    except (TypeError, ValueError):
        start = source.find("{")
        try:
            data = json.JSONDecoder().raw_decode(source, start)[0] if start >= 0 else None
        except ValueError:
            data = api_proxy.repair_json_object(source)
            if data is not None:
                api_proxy.record_external_rescue(
                    caller="ai_mode",
                    provider="",
                    model="",
                    status="rescued",
                    error_detail="JSON output malformed or truncated",
                    error_category="malformed_json",
                    rescue_action="Tự sửa JSON lỗi / bị cắt từ phản hồi model",
                    rescue_type="json_repair",
                )
        if data is None:
            raise RuntimeError("Vision model returned invalid JSON")
    if not isinstance(data, dict):
        raise RuntimeError("Vision model must return a JSON object")
    if code_1:
        data["_code_1"] = True
    return data
