from __future__ import annotations

from app.translation.prompts import GENERIC_OVERLAPPING_STRIPS
from app.translation.token_budget import BillableResponseError, ContextOverflow, OutputTruncated

import copy
import json
import re
from dataclasses import dataclass

import numpy as np
import requests
from fastapi import HTTPException

from app import api_proxy
from app.ai_providers import (
    PROVIDERS,
    AIProvider,
    auth_headers,
    is_reasoning_model,
    reasoning_payload_fields,
)
from app.parameters import TRANSLATION_CONNECT_TIMEOUT_SECONDS, TRANSLATION_READ_TIMEOUT_SECONDS
from app.security import validate_url
from app.translation.cost import response_cost_usd
from app.visual_qc.deepseek_region_client import _extract_output_text, _safe_error_detail
from app.visual_qc.gemini import encode_image_strips
from app.visual_qc.gemini_interactions import (
    GEMINI_INTERACTIONS_URL,
    extract_output_text as gemini_output_text,
    safe_error_detail as gemini_safe_error,
)


@dataclass(frozen=True)
class VisionJSONResult:
    data: dict
    usage: dict
    estimated_cost_usd: float | None
    model: str = ""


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


def _merge_json_dicts(parts: list[dict]) -> dict:
    merged: dict = {}
    for part in parts:
        if not isinstance(part, dict):
            continue
        for key, value in part.items():
            if isinstance(value, list):
                copied = copy.deepcopy(value)
                if isinstance(merged.get(key), list):
                    merged[key].extend(copied)
                else:
                    merged[key] = copied
            elif isinstance(value, dict):
                existing = merged.get(key)
                merged[key] = _merge_json_dicts([existing, value]) if isinstance(existing, dict) else copy.deepcopy(value)
            elif key not in merged or merged[key] in (None, "", []):
                merged[key] = copy.deepcopy(value)
    return merged


def sum_usage_dicts(into: dict, src: dict | None) -> None:
    if not isinstance(src, dict):
        return
    for key, value in src.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            existing = into.get(key, 0)
            if isinstance(existing, (int, float)) and not isinstance(existing, bool):
                into[key] = existing + value
        elif isinstance(value, dict):
            sub = into.get(key)
            if not isinstance(sub, dict):
                sub = {}
                into[key] = sub
            sum_usage_dicts(sub, value)


def _merge_vision_results(parts: list[VisionJSONResult]) -> VisionJSONResult:
    usage: dict = {}
    costs: list[float] = []
    for part in parts:
        sum_usage_dicts(usage, part.usage)
        if part.estimated_cost_usd is not None:
            costs.append(part.estimated_cost_usd)
    return VisionJSONResult(
        _merge_json_dicts([part.data for part in parts]),
        usage,
        round(sum(costs), 6) if len(costs) == len(parts) and costs else None,
        next((part.model for part in reversed(parts) if part.model), ""),
    )


def request_vision_json(
    provider: AIProvider,
    model: str,
    api_key: str,
    prompt: str,
    images: list[tuple[str, np.ndarray]],
    *,
    schema: dict | None = None,
    max_tokens: int = 2048,
    reasoning_effort: str | None = None,
    stage: str | None = None,
    lane_router=None,
    lane_probe_fn=None,
    cancel_check=None,
) -> VisionJSONResult:
    if lane_router is not None:
        # D1: the job's vision lane owns routing; the static provider/model
        # arguments only seed key rotation and image-cap chunking.
        from app.translation.lane_routing import VISION as _VISION

        _route0 = lane_router.route_for(_VISION)
        provider, model = _route0.provider, _route0.model
        api_key = _route0.api_key or api_key
    key = str(api_key or "").strip()
    if key:
        try:
            from app.secret_store import get_provider_api_key, get_provider_api_keys

            pool = get_provider_api_keys(provider.id, provider_label=provider.label)
            if len(pool) > 1 and key in pool:
                rotated = get_provider_api_key(provider.id, provider_label=provider.label)
                if rotated:
                    key = rotated.strip()
        except Exception:
            pass
    if not key:
        raise ValueError(f"{provider.label} API key is not configured")
    if cancel_check is not None and cancel_check():
        raise RuntimeError("cancelled")
    wrapped_cap = api_proxy.get_wrapped_image_cap(str(provider.api_base or "").rstrip("/"), model, api_key=key)
    if wrapped_cap and len(images) > wrapped_cap:
        chunks = [images[idx : idx + wrapped_cap] for idx in range(0, len(images), wrapped_cap)]
        api_proxy.record_external_rescue(
            caller=f"ai_mode:{stage}" if stage else "ai_mode",
            provider=provider.label,
            model=model,
            status="rescued",
            error_category="auto_wrapped",
            rescue_action=f"Bọc sẵn — tự chia {len(images)} ảnh thành {len(chunks)} đợt (≤{wrapped_cap} ảnh)",
            rescue_type="too_many_images",
        )
        return _merge_vision_results([
            request_vision_json(
                provider, model, key, prompt, chunk,
                schema=schema, max_tokens=max_tokens, reasoning_effort=reasoning_effort, stage=stage,
                lane_router=lane_router, lane_probe_fn=lane_probe_fn, cancel_check=cancel_check,
            )
            for chunk in chunks
        ])
    try:
        encoded = [part for label, image in images for part in encode_image_strips(image, label)]
        if len(encoded) > len(images):
            prompt += GENERIC_OVERLAPPING_STRIPS

        def _dispatch(call_provider, call_model, call_key):
            if call_provider.protocol == "gemini":
                return _gemini(call_model, call_key, prompt, encoded, schema=schema, max_tokens=max_tokens,
                               cancel_check=cancel_check)
            return _openai(
                call_provider,
                call_model,
                call_key,
                prompt,
                encoded,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                stage=stage,
                cancel_check=cancel_check,
            )

        if lane_router is None:
            return _dispatch(provider, model, key)
        # D1: each physical attempt acquires a fresh vision lease, so the
        # call follows swaps, feeds the breaker, and fails over instead of
        # retrying a dead lane; permanent circuits fail fast (D3).
        from app.translation.lane_routing import (
            VISION as _VISION,
            acquire_with_wait,
            cancel_aware_sleep,
            circuit_wait_budget_s,
            default_lane_probe,
        )
        from app.translation.request_ledger import route_context

        probe = lane_probe_fn or (lambda route: default_lane_probe(route, route.api_key or key))
        for attempt in range(3):
            if cancel_check is not None and cancel_check():
                raise RuntimeError("cancelled")
            lease, _waited = acquire_with_wait(
                lane_router, _VISION,
                budget_s=circuit_wait_budget_s(),
                cancel_check=cancel_check,
                probe_fn=probe,
            )
            try:
                # Ledger provenance: the request row must record the role
                # (vision) and route generation of the lease it served.
                with route_context(_VISION, lease.generation):
                    result = _dispatch(lease.provider, lease.model, lease.api_key or key)
                lane_router.record_success(lease)
                return result
            except api_proxy.ImageLimitExceeded:
                lane_router.record_success(lease)  # payload limit, not lane ill-health
                raise
            except (ContextOverflow, OutputTruncated):
                lane_router.record_success(lease)
                raise
            except BillableResponseError:
                lane_router.record_success(lease)
                raise
            except Exception as exc:
                if cancel_check is not None and cancel_check():
                    raise RuntimeError("cancelled") from exc
                # Every dispatch failure is accounted, not only
                # RuntimeError: unwrapped transport errors
                # (Timeout/RequestException escaping a dispatch path),
                # validate_url HTTPExceptions and ValueErrors must reach
                # the breaker exactly like the RuntimeErrors _openai and
                # _gemini wrap today.
                kind = lane_router.record_failure(lease, exc)
                if kind in ("transient", "quota") and attempt < 2:
                    if kind == "transient" and cancel_aware_sleep(0.8, cancel_check):
                        raise RuntimeError("cancelled") from exc
                    continue
                raise
        raise RuntimeError("vision request failed")  # pragma: no cover - loop always returns/raises
    except api_proxy.ImageLimitExceeded as exc:
        if len(images) <= 1:
            raise RuntimeError(f"{provider.label} rejected image payload: {exc.detail}") from exc
        cap = exc.limit if exc.limit and 1 <= exc.limit < len(images) else max(1, len(images) // 2)
        chunks = [images[idx : idx + cap] for idx in range(0, len(images), cap)]
        results = [
            request_vision_json(
                provider,
                model,
                key,
                prompt,
                chunk,
                schema=schema,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                stage=stage,
                lane_router=lane_router,
                lane_probe_fn=lane_probe_fn,
                cancel_check=cancel_check,
            )
            for chunk in chunks
        ]
        return _merge_vision_results(results)


def _openai(provider, model, api_key, prompt, encoded, *, max_tokens, reasoning_effort=None, stage=None,
            cancel_check=None) -> VisionJSONResult:
    url = str(provider.chat_url or "")
    if not url:
        raise ValueError("Provider does not have chat completions")
    if not provider.builtin:
        validate_url(url)
    content: list[dict] = [{"type": "text", "text": prompt}]
    for label, data in encoded:
        content.append({"type": "text", "text": label})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}})
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "response_format": {"type": "json_object"},
        "max_tokens": max_tokens,
        "stream": False,
    }
    payload.update(provider.chat_completion_extras(model))
    if is_reasoning_model(model):
        if reasoning_effort or stage in {"scan", "review", "glossary", "setting", "polish", "retranslate"}:
            fields = reasoning_payload_fields(model, stage=stage, reasoning_effort=reasoning_effort, provider_id=provider.id)
            if not fields:
                fields = {"reasoning_effort": reasoning_effort or "low"}
            payload.update(fields)
    response = None
    try:
        try:
            response, _, _ = api_proxy.proxy_post(
                url=url,
                headers={**auth_headers(provider, api_key), "Content-Type": "application/json"},
                payload=payload,
                provider=provider,
                api_key=api_key,
                caller=f"ai_mode:{stage}" if stage else "ai_mode",
                timeout=(TRANSLATION_CONNECT_TIMEOUT_SECONDS, TRANSLATION_READ_TIMEOUT_SECONDS),
                stream=False,
                is_gemini=False,
                raise_on_image_split=len(encoded) > 1,
                allow_image_strip=False,
                allow_local=provider.builtin,
                cancel_check=cancel_check,
            )
        except (requests.RequestException, HTTPException) as exc:
            raise RuntimeError(f"{provider.label} vision request failed") from exc
        status = int(getattr(response, "status_code", 0) or 0)
        if 300 <= status < 400:
            raise RuntimeError(f"{provider.label} redirected the image request")
        if not api_proxy.is_success_response(response):
            detail = _safe_error_detail(response, api_key)
            if api_proxy.CONTEXT_OVERFLOW_RE.search(detail):
                raise ContextOverflow(f"{provider.label} context overflow", {}, None)
            raise RuntimeError(f"{provider.label} HTTP {status}: {detail}")
        body = None
        try:
            body = response.json()
            answer = _extract_output_text(body)
        except (TypeError, KeyError, ValueError) as exc:
            choices = body.get("choices") if isinstance(body, dict) else None
            first = choices[0] if isinstance(choices, list) and choices else None
            if isinstance(first, dict) and first.get("finish_reason") == "length":
                usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
                cost = response_cost_usd(usage, provider.id, model, getattr(response, "headers", None)) if provider.tracks_cost else None
                raise OutputTruncated(f"{provider.label} finish_reason=length", usage, cost) from exc
            usage = body.get("usage") if isinstance(body, dict) and isinstance(body.get("usage"), dict) else {}
            cost = response_cost_usd(usage, provider.id, model, getattr(response, "headers", None)) if provider.tracks_cost else None
            raise BillableResponseError(f"{provider.label} returned no text", usage, cost) from exc
        usage = body.get("usage") if isinstance(body, dict) and isinstance(body.get("usage"), dict) else {}
        cost = response_cost_usd(usage, provider.id, model, getattr(response, "headers", None)) if provider.tracks_cost else None
        choices = body.get("choices") or []
        first = choices[0] if isinstance(choices, list) and choices else {}
        if isinstance(first, dict) and first.get("finish_reason") == "length":
            raise OutputTruncated(f"{provider.label} finish_reason=length", usage, cost)
        try:
            data = parse_json_object(answer)
        except (RuntimeError, ValueError) as exc:
            raise BillableResponseError(str(exc), usage, cost) from exc
        return VisionJSONResult(data, usage, cost, model)
    finally:
        if response is not None and hasattr(response, "close"):
            response.close()


def _thinking_level(model: str) -> str:
    return "minimal" if str(model or "").lower().startswith("gemma-") else "low"


def _gemini(model, api_key, prompt, encoded, *, schema, max_tokens, cancel_check=None) -> VisionJSONResult:
    inputs: list[dict] = [{"type": "text", "text": prompt}]
    for label, data in encoded:
        inputs.append({"type": "text", "text": label})
        inputs.append({"type": "image", "data": data, "mime_type": "image/jpeg"})
    response_format = {"type": "text", "mime_type": "application/json"}
    if schema is not None:
        response_format["schema"] = schema
    payload = {
        "model": model,
        "store": False,
        "input": inputs,
        "response_format": response_format,
        "generation_config": {"thinking_level": _thinking_level(model), "max_output_tokens": max_tokens},
    }
    response = None
    try:
        try:
            response, _, _ = api_proxy.proxy_post(
                url=GEMINI_INTERACTIONS_URL,
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key, "Api-Revision": "2026-05-20"},
                payload=payload,
                provider=PROVIDERS["gemini"],
                api_key=api_key,
                caller="ai_mode:gemini",
                timeout=(TRANSLATION_CONNECT_TIMEOUT_SECONDS, TRANSLATION_READ_TIMEOUT_SECONDS),
                stream=False,
                is_gemini=True,
                raise_on_image_split=len(encoded) > 1,
                allow_image_strip=False,
                allow_local=True,
                cancel_check=cancel_check,
            )
        except (requests.RequestException, HTTPException) as exc:
            raise RuntimeError("Gemini vision request failed") from exc
        status = int(getattr(response, "status_code", 0) or 0)
        if 300 <= status < 400:
            raise RuntimeError("Gemini redirected the image request")
        if not api_proxy.is_success_response(response):
            raise RuntimeError(f"Gemini HTTP {status}: {gemini_safe_error(response, api_key)}")
        try:
            body = response.json()
            answer = gemini_output_text(body)
        except (TypeError, KeyError, ValueError) as exc:
            raise RuntimeError("Gemini returned no text") from exc
        usage = body.get("usage") if isinstance(body, dict) and isinstance(body.get("usage"), dict) else {}
        return VisionJSONResult(parse_json_object(answer), usage, None, model)
    finally:
        if response is not None and hasattr(response, "close"):
            response.close()
