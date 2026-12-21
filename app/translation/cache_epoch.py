"""Prompt-cache epoch tracking: prefix hashes, divergence naming, safe key hashes."""
from __future__ import annotations

import hashlib
import json
import threading
from typing import Any

from app.logging_config import logger


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_messages(messages: list[dict[str, Any]] | None) -> str:
    return _sha256_hex(canonical_json(messages if messages is not None else []))


def hash_tools(tools: list[dict[str, Any]] | None) -> str:
    return _sha256_hex(canonical_json(tools if tools is not None else []))


def hash_key(key: str | None) -> str:
    """Short stable key fingerprint; the raw key is never returned or logged."""
    return _sha256_hex(str(key or ""))[:16]


class CacheEpochTracker:
    """Per-session cache epoch and prefix-divergence tracker.

    ``key_hash`` is a truncated sha256 of the API key (never the key itself).
    ``divergence`` names changed components (``model``, ``lane``, ``key``,
    ``reasoning_effort``, ``tools``, ``messages``) with the first differing
    message index and whether the message list stayed append-only.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}

    def record(
        self,
        session_id: str,
        *,
        stage: str,
        model: str,
        lane: str,
        key: str | None,
        reasoning_effort: str | None,
        tools: list[dict[str, Any]] | None,
        messages: list[dict[str, Any]] | None,
        cached_tokens: int,
        prompt_tokens: int,
    ) -> dict[str, Any]:
        key_hash = hash_key(key)
        tools_hash = hash_tools(tools)
        msg_list = list(messages or [])
        msg_canon = [canonical_json(m) for m in msg_list]
        prompt_prefix_hash = hash_messages(msg_list)
        cached = int(cached_tokens or 0)
        prompt = int(prompt_tokens or 0)

        with self._lock:
            prev = self._sessions.get(session_id)
            if prev is None:
                epoch = 1
                divergence = None
            else:
                route_changed = (
                    model != prev["model"]
                    or lane != prev["lane"]
                    or key_hash != prev["key_hash"]
                )
                epoch = int(prev["epoch"]) + (1 if route_changed else 0)
                components: list[str] = []
                if model != prev["model"]:
                    components.append("model")
                if lane != prev["lane"]:
                    components.append("lane")
                if key_hash != prev["key_hash"]:
                    components.append("key")
                if reasoning_effort != prev["reasoning_effort"]:
                    components.append("reasoning_effort")
                if tools_hash != prev["tools_hash"]:
                    components.append("tools")
                if prompt_prefix_hash != prev["prompt_prefix_hash"]:
                    components.append("messages")
                prev_msgs = prev["messages"]
                first_diff_index: int | None = None
                append_only = True
                if "messages" in components:
                    common = min(len(prev_msgs), len(msg_canon))
                    for idx in range(common):
                        if prev_msgs[idx] != msg_canon[idx]:
                            first_diff_index = idx
                            break
                    if first_diff_index is None and len(msg_canon) != len(prev_msgs):
                        first_diff_index = common
                    append_only = len(msg_canon) >= len(prev_msgs) and all(
                        msg_canon[i] == prev_msgs[i] for i in range(len(prev_msgs))
                    )
                    if append_only:
                        first_diff_index = None
                divergence = {
                    "components": components,
                    "first_diff_index": first_diff_index,
                    "append_only": append_only,
                }

            event = {
                "epoch": epoch,
                "stage": stage,
                "model": model,
                "lane": lane,
                "key_hash": key_hash,
                "reasoning_effort": reasoning_effort,
                "tools_hash": tools_hash,
                "prompt_prefix_hash": prompt_prefix_hash,
                "cached_tokens": cached,
                "divergence": divergence,
            }
            had_hit_before = bool(prev and prev.get("had_hit"))
            self._sessions[session_id] = {
                "epoch": epoch,
                "model": model,
                "lane": lane,
                "key_hash": key_hash,
                "reasoning_effort": reasoning_effort,
                "tools_hash": tools_hash,
                "prompt_prefix_hash": prompt_prefix_hash,
                "messages": msg_canon,
                "had_hit": had_hit_before or cached > 0,
            }

        logger.info("cache_epoch {}", json.dumps(event, ensure_ascii=False, separators=(",", ":")))
        if had_hit_before and cached == 0:
            logger.warning(
                "cache_epoch divergence {}",
                json.dumps(
                    {**event, "prompt_tokens": prompt},
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            )
        return event
