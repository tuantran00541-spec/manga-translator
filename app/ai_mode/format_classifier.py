from __future__ import annotations

import base64
import io
import json
import re
import time
from pathlib import Path
from typing import Any

from loguru import logger
from PIL import Image, ImageDraw

from app import api_proxy
from app.ai_providers import AIProvider, auth_headers, reasoning_payload_fields
from app.pipelines.spec import COMIC_FORMAT_MANGA, COMIC_FORMAT_MANHWA
from app.visual_qc.gemini_interactions import (
    GEMINI_INTERACTIONS_URL,
    extract_output_text as gemini_output_text,
)

_PROBE_COL_WIDTH = 420
_PROBE_TILE_MAX_H = 620
_PROBE_JPEG_QUALITY = 78
_SEAM_HEIGHT = 18
_PAD = 12
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S | re.I)
_JSON_OBJ_RE = re.compile(r"\{[^{}]*\}", re.S)

_CLASSIFY_PROMPT = (
    "Classify this comic chapter as either 'manhwa' (vertical scrolling webtoon, "
    "including pre-sliced webtoon strips) or 'manga' (discrete complete pages).\n\n"
    "How to read the probe image:\n"
    "- LEFT column shows TWO CONSECUTIVE images (A on top, B on bottom) separated "
    "by a thin red dashed SEAM bar.\n"
    "- If art, a panel border, a speech bubble, or text continues seamlessly across "
    "the red SEAM between A and B — it is definitely 'manhwa' (even if each image "
    "looks like a normal 2:3 portrait page ratio!).\n"
    "- If A and B are each complete self-contained framed pages with independent "
    "outer margins and separate page layouts — it is 'manga'.\n"
    "- RIGHT column (if present) shows a mid-chapter sample for art-style context "
    "(full-color vertical scroll with tall white/black gutters strongly favors "
    "'manhwa'; black-and-white halftone screentone pages strongly favor 'manga').\n\n"
    "Reply with ONLY a JSON object:\n"
    '{"format": "manhwa" or "manga", "reason": "short evidence"}'
)


def _select_probe_indices(total: int) -> tuple[list[int], int | None]:
    """Choose a consecutive pair (for seam continuity) plus an optional mid sample."""
    if total <= 0:
        return [], None
    if total == 1:
        return [0], None
    if total == 2:
        return [0, 1], None
    pair_start = min(max(1, total // 6), total - 2)
    pair = [pair_start, pair_start + 1]
    mid = total // 2
    if mid in pair:
        mid = None
    return pair, mid


def _fit_tile(path: Path, target_w: int, max_h: int) -> Image.Image | None:
    try:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if w <= 0 or h <= 0:
                return None
            scale = min(target_w / float(w), max_h / float(h), 1.0)
            nw = max(1, int(round(w * scale)))
            nh = max(1, int(round(h * scale)))
            if (nw, nh) != (w, h):
                rgb = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
            return rgb
    except OSError:
        return None


def build_format_probe_sheet(raw_paths: list[Path]) -> bytes | None:
    """Build one compact JPEG contact sheet showing consecutive seam + mid sample."""
    if not raw_paths:
        return None
    pair_idxs, mid_idx = _select_probe_indices(len(raw_paths))
    pair_imgs: list[tuple[str, Image.Image]] = []
    for label, idx in zip(("SLICE A", "SLICE B"), pair_idxs):
        tile = _fit_tile(raw_paths[idx], _PROBE_COL_WIDTH, _PROBE_TILE_MAX_H)
        if tile is not None:
            pair_imgs.append((f"{label} (#{idx})", tile))
    if not pair_imgs:
        return None

    mid_img = (
        _fit_tile(raw_paths[mid_idx], _PROBE_COL_WIDTH, _PROBE_TILE_MAX_H * 2)
        if mid_idx is not None
        else None
    )

    label_h = 20
    left_h = sum(label_h + im.height for _, im in pair_imgs) + _PAD * 2
    if len(pair_imgs) == 2:
        left_h += _SEAM_HEIGHT
    left_w = max(im.width for _, im in pair_imgs) + _PAD * 2

    if mid_img is not None:
        right_w = mid_img.width + _PAD * 2
        right_h = label_h + mid_img.height + _PAD * 2
        canvas_w = left_w + right_w + _PAD
        canvas_h = max(left_h, right_h)
    else:
        canvas_w = left_w
        canvas_h = left_h

    canvas = Image.new("RGB", (canvas_w, canvas_h), (28, 28, 32))
    draw = ImageDraw.Draw(canvas)

    y = _PAD
    for i, (label, im) in enumerate(pair_imgs):
        draw.text((_PAD, y + 3), f"{label}  (total={len(raw_paths)})" if i == 0 else label, fill=(240, 220, 120))
        y += label_h
        x = _PAD + (left_w - _PAD * 2 - im.width) // 2
        canvas.paste(im, (x, y))
        y += im.height
        if i == 0 and len(pair_imgs) == 2:
            mid_y = y + _SEAM_HEIGHT // 2
            for sx in range(_PAD, left_w - _PAD, 14):
                draw.line((sx, mid_y, min(sx + 8, left_w - _PAD), mid_y), fill=(245, 70, 70), width=2)
            draw.text((left_w // 2 - 18, y + 2), "SEAM", fill=(255, 130, 130))
            y += _SEAM_HEIGHT

    if mid_img is not None and mid_idx is not None:
        rx = left_w + _PAD
        draw.text((rx, _PAD + 3), f"MID SAMPLE (#{mid_idx})", fill=(150, 220, 255))
        canvas.paste(mid_img, (rx, _PAD + label_h))

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=_PROBE_JPEG_QUALITY)
    return buf.getvalue()


def parse_format_verdict(text: str | None) -> str | None:
    """Parse model output into 'manhwa' or 'manga', or None if invalid."""
    raw = str(text or "").strip()
    if not raw:
        return None
    candidates: list[str] = []
    fenced = _JSON_FENCE_RE.search(raw)
    if fenced:
        candidates.append(fenced.group(1))
    obj_match = _JSON_OBJ_RE.search(raw)
    if obj_match:
        candidates.append(obj_match.group(0))
    candidates.append(raw)
    for cand in candidates:
        try:
            data = json.loads(cand)
        except ValueError:
            continue
        if isinstance(data, dict):
            fmt = str(data.get("format") or data.get("comic_format") or "").strip().lower()
            if fmt in (COMIC_FORMAT_MANHWA, "webtoon", "manhua"):
                return COMIC_FORMAT_MANHWA
            if fmt == COMIC_FORMAT_MANGA:
                return COMIC_FORMAT_MANGA
    return None


def _extract_response_text(provider: AIProvider, data: dict[str, Any]) -> str:
    if provider.protocol == "gemini":
        try:
            return gemini_output_text(data)
        except (TypeError, KeyError, ValueError):
            pass
        for cand in data.get("candidates") or []:
            parts = ((cand.get("content") or {}).get("parts") or []) if isinstance(cand, dict) else []
            chunks = [str(p.get("text") or "") for p in parts if isinstance(p, dict) and p.get("text")]
            if chunks:
                return "".join(chunks)
        return ""
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    content = (choices[0].get("message") or {}).get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("text")
        )
    return ""


def _build_request(
    provider: AIProvider,
    model: str,
    api_key: str,
    b64_jpeg: str,
) -> tuple[str | None, dict[str, str], dict[str, Any]]:
    if provider.protocol == "gemini":
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
            "Api-Revision": "2026-05-20",
        }
        thinking_level = "minimal" if str(model or "").lower().startswith("gemma-") else "low"
        payload: dict[str, Any] = {
            "model": model,
            "store": False,
            "input": [
                {"type": "text", "text": _CLASSIFY_PROMPT},
                {"type": "image", "data": b64_jpeg, "mime_type": "image/jpeg"},
            ],
            "response_format": {"type": "text", "mime_type": "application/json"},
            "generation_config": {
                "thinking_level": thinking_level,
                "max_output_tokens": 4096,
            },
        }
        return GEMINI_INTERACTIONS_URL, headers, payload

    headers = {"Content-Type": "application/json", **auth_headers(provider, api_key)}
    url = provider.chat_url
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 4096,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _CLASSIFY_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64_jpeg}"},
                    },
                ],
            }
        ],
    }
    payload.update(reasoning_payload_fields(model, stage="scan", provider_id=provider.id))
    return url, headers, payload


def classify_comic_format_with_vision(
    raw_paths: list[Path],
    provider: AIProvider | None,
    model: str | None,
    api_key: str | None,
    *,
    timeout_s: float = 25.0,
) -> str | None:
    """Ask the configured vision model once to classify 'auto' chapters."""
    if not raw_paths or provider is None or not model or not api_key:
        return None
    jpeg = build_format_probe_sheet(raw_paths)
    if not jpeg:
        return None
    b64_jpeg = base64.b64encode(jpeg).decode("ascii")
    url, headers, payload = _build_request(provider, model, api_key, b64_jpeg)
    if not url:
        return None

    t0 = time.monotonic()
    resp = None
    try:
        resp, _, _ = api_proxy.proxy_post(
            url=url,
            headers=headers,
            payload=payload,
            provider=provider,
            api_key=api_key,
            caller="ai_mode:format_classifier",
            timeout=(min(10.0, float(timeout_s)), float(timeout_s)),
            stream=False,
            is_gemini=provider.protocol == "gemini",
            raise_on_image_split=False,
            allow_image_strip=False,
            allow_local=provider.builtin,
        )
        status = int(getattr(resp, "status_code", 0) or 0)
        if not api_proxy.is_success_response(resp):
            logger.warning(
                "Auto comic_format vision classify HTTP {} (model={}); falling back to heuristic",
                status,
                model,
            )
            return None
        data = resp.json()
    except Exception as exc:
        logger.warning(
            "Auto comic_format vision classify failed ({}); falling back to heuristic",
            exc,
        )
        return None
    finally:
        if resp is not None and hasattr(resp, "close"):
            resp.close()

    text = _extract_response_text(provider, data if isinstance(data, dict) else {})
    verdict = parse_format_verdict(text)
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    if verdict is None:
        logger.warning(
            "Auto comic_format vision classify returned unparseable output in {}ms: {!r}",
            elapsed_ms,
            text[:160],
        )
        return None
    logger.info(
        "Auto comic_format classified as '{}' by {} in {}ms (raw_images={})",
        verdict,
        model,
        elapsed_ms,
        len(raw_paths),
    )
    return verdict
