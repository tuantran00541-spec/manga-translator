from __future__ import annotations

from app.translation.prompts import SCAN_PROMPT

import math
from dataclasses import dataclass

import cv2
import numpy as np

from app.ai_mode.vision_json import request_vision_json
from app.box_format import BOX_KEYS, scaled_box

CREDIT_MIN_CONFIDENCE = 0.75
TEXTLESS_MIN_CONFIDENCE = 0.85
LOGO_MIN_CONFIDENCE = 0.6
LOGO_MAX_AREA_RATIO = 0.5
LOGO_MIN_SIDE_PX = 12
LOGO_MARGIN_PX = 8
SCAN_MAX_SIDE = 2400
MAX_LINES = 40
MAX_WHO = 60
MAX_LINE = 300

SCAN_SCHEMA = {
    "type": "object",
    "properties": {
        "slices": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "slice": {"type": "integer"},
                    "is_credit": {"type": "boolean"},
                    "credit_confidence": {"type": "number"},
                    "no_text": {"type": "boolean"},
                    "no_text_confidence": {"type": "number"},
                    "logos": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                **{key: {"type": "number"} for key in BOX_KEYS},
                                "confidence": {"type": "number"},
                            },
                            "required": [*BOX_KEYS, "confidence"],
                        },
                    },
                    "lines": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"who": {"type": "string"}, "text": {"type": "string"}},
                            "required": ["who", "text"],
                        },
                    },
                    # No "reason": SCAN_PROMPT never asks for it and no
                    # consumer reads SliceScan.reason; don't invite tokens.
                },
                "required": ["slice", "is_credit", "credit_confidence", "logos"],
            },
        }
    },
    "required": ["slices"],
}

@dataclass(frozen=True)
class SliceScan:
    page_index: int
    is_credit: bool
    credit_confidence: float
    logos: tuple[tuple[int, int, int, int], ...]
    reason: str = ""
    no_text: bool = False
    lines: tuple[tuple[str, str], ...] = ()


def _confidence(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, number)) if math.isfinite(number) else 0.0


def _lines(raw) -> tuple[tuple[str, str], ...]:
    lines = []
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, dict) and (text := " ".join(str(item.get("text") or "").split())[:MAX_LINE]):
            lines.append((" ".join(str(item.get("who") or "").split())[:MAX_WHO], text))
    return tuple(lines[:MAX_LINES])


def _logo_box(raw, width: int, height: int) -> tuple[int, int, int, int] | None:
    if not isinstance(raw, dict) or _confidence(raw.get("confidence")) < LOGO_MIN_CONFIDENCE:
        return None
    scaled = scaled_box(raw, width, height)
    if scaled is None:
        return None
    x1, y1, x2, y2 = scaled
    if x2 - x1 < LOGO_MIN_SIDE_PX or y2 - y1 < LOGO_MIN_SIDE_PX:
        return None
    if (x2 - x1) * (y2 - y1) > LOGO_MAX_AREA_RATIO * width * height:
        return None
    return (
        max(0, int(math.floor(x1)) - LOGO_MARGIN_PX),
        max(0, int(math.floor(y1)) - LOGO_MARGIN_PX),
        min(width, int(math.ceil(x2)) + LOGO_MARGIN_PX),
        min(height, int(math.ceil(y2)) + LOGO_MARGIN_PX),
    )


def parse_scan(data: dict, sizes: dict[int, tuple[int, int]], *, errors: list | None = None) -> list[SliceScan]:
    answers: dict[int, dict] = {}
    for entry in (data or {}).get("slices") or []:
        if not isinstance(entry, dict):
            if errors is not None:
                errors.append({"slice": None, "reason": "entry is not an object"})
            continue
        try:
            index = int(entry.get("slice"))
        except (TypeError, ValueError):
            if errors is not None:
                errors.append({"slice": entry.get("slice"), "reason": "slice is not an integer"})
            continue
        if index in answers:
            if errors is not None:
                errors.append({"slice": index, "reason": "duplicate slice entry; first entry kept"})
            continue
        if index in sizes:
            answers[index] = entry

    scans = []
    for index, (width, height) in sizes.items():
        entry = answers.get(index, {})
        confidence = _confidence(entry.get("credit_confidence"))
        is_credit = entry.get("is_credit") is True and confidence >= CREDIT_MIN_CONFIDENCE
        no_text = (not is_credit and entry.get("no_text") is True
                   and _confidence(entry.get("no_text_confidence")) >= TEXTLESS_MIN_CONFIDENCE)
        logos = tuple(
            box for raw in (entry.get("logos") or [])
            if (box := _logo_box(raw, width, height)) is not None
        )
        scans.append(SliceScan(
            page_index=index,
            is_credit=is_credit,
            credit_confidence=confidence,
            logos=() if is_credit else logos,
            reason=str(entry.get("reason") or "")[:200],
            no_text=no_text and not logos,
            lines=_lines(entry.get("lines")),
        ))
    return scans


def _thumbnail(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(1.0, SCAN_MAX_SIDE / max(h, w))
    if scale >= 1.0:
        return image
    return cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def scan_slices(
    provider,
    model: str,
    api_key: str,
    slices: list[tuple[int, np.ndarray]],
) -> tuple[list[SliceScan], float | None, list[dict]]:
    if not slices:
        return [], 0.0, []
    slices = sorted(slices, key=lambda entry: entry[0])
    sizes = {index: (image.shape[1], image.shape[0]) for index, image in slices}
    images = [(f"SLICE {index}", _thumbnail(image)) for index, image in slices]
    result = request_vision_json(
        provider, model, api_key, SCAN_PROMPT, images,
        schema=SCAN_SCHEMA, max_tokens=33000, stage="scan",
    )
    errors: list[dict] = []
    return parse_scan(result.data, sizes, errors=errors), result.estimated_cost_usd, errors
