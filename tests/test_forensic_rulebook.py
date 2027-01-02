"""Forensic steps 4+5+6 (2026-12-12): shared rulebook, dead fields, proxy rescue.

Step 4: one rulebook source (Hán Việt/register/untrusted/SFX/credits/FOREIGN
WORD) in app/translation/prompts.py; vision v2 prompt stays byte-identical.
Step 5: dead fields cut (term/issue audit already gone at 0887a341; scan
``reason`` removed here).
Step 6: api_proxy learned rescue rules expire (TTL), are scoped per API key,
and tool trimming never silently drops repair tools.
"""
from __future__ import annotations

import hashlib
import time

import pytest

from app import api_proxy
from app.translation import prompts


@pytest.fixture(autouse=True)
def _clean_learned_state():
    api_proxy.reset_learned_state()
    yield
    api_proxy.reset_learned_state()


def _tool(name: str) -> dict:
    return {"type": "function", "function": {"name": name, "parameters": {}}}


def _names(tools: list[dict]) -> list[str]:
    return [t["function"]["name"] for t in tools]


# --- Step 4: shared rulebook -------------------------------------------------

# --- Step 5: dead fields ------------------------------------------------------

# --- Step 6: proxy rescue TTL + per-key scoping ------------------------------

def test_learned_tool_cap_scoped_per_key():
    api_proxy.wrap_target("https://gw.example/v1", "m", api_key="key-a", tool_cap=2)
    payload = {"model": "m", "messages": [], "tools": [_tool(f"t{i}") for i in range(5)]}

    same_key, _, applied, _ = api_proxy.apply_wrapped_rules(
        payload, api_base="https://gw.example/v1", model="m", api_key="key-a")
    assert len(same_key["tools"]) == 2 and applied

    other_key, _, applied_other, _ = api_proxy.apply_wrapped_rules(
        payload, api_base="https://gw.example/v1", model="m", api_key="key-b")
    assert len(other_key["tools"]) == 5 and not applied_other


def test_learned_rules_expire_after_ttl():
    api_proxy.wrap_target("https://gw.example/v1", "m", api_key="key-a",
                          tool_cap=2, refused_fields=["temperature"])
    payload = {"model": "m", "messages": [], "temperature": 0.5,
               "tools": [_tool(f"t{i}") for i in range(5)]}
    trimmed, _, _, _ = api_proxy.apply_wrapped_rules(
        payload, api_base="https://gw.example/v1", model="m", api_key="key-a")
    assert len(trimmed["tools"]) == 2 and "temperature" not in trimmed

    past = time.time() - 1
    for entry in api_proxy._WRAPPED_TARGETS.values():
        entry["expires_at"] = past
    for entry in api_proxy._REFUSED_FIELDS.values():
        entry["expires_at"] = past

    healed, _, applied, _ = api_proxy.apply_wrapped_rules(
        payload, api_base="https://gw.example/v1", model="m", api_key="key-a")
    assert len(healed["tools"]) == 5 and healed["temperature"] == 0.5 and not applied
    assert api_proxy.proxy_snapshot()["wrapped_targets"] == []


def test_raw_key_never_stored_in_learned_state():
    api_proxy.wrap_target("https://gw.example/v1", "m", api_key="sk-secret-value", tool_cap=2)
    assert "sk-secret-value" not in repr(api_proxy._WRAPPED_TARGETS)
    assert "sk-secret-value" not in repr(api_proxy.proxy_snapshot())


# --- Step 6: trim never silently drops repair tools --------------------------

REPAIR = ["inspect_page_comparison", "clean_region", "preserve_region",
          "edit_box", "edit_text_layout", "skip_pages"]


def test_trim_cap2_keeps_inspect_and_edit_box():
    tools = [_tool(name) for name in REPAIR] + [_tool(f"extra_{i}") for i in range(4)]
    trimmed, target = api_proxy.trim_openai_tools(tools, "maximum 2 tools")
    assert target == 2
    assert _names(trimmed) == ["inspect_page_comparison", "edit_box"]


def test_trim_dropped_repair_tools_are_reported_to_model():
    api_proxy.wrap_target("https://gw.example/v1", "m", api_key="key-a", tool_cap=1)
    payload = {
        "model": "m",
        "messages": [{"role": "system", "content": "sys"}],
        "tools": [_tool(name) for name in REPAIR],
    }
    updated, _, applied, _ = api_proxy.apply_wrapped_rules(
        payload, api_base="https://gw.example/v1", model="m", api_key="key-a")
    assert _names(updated["tools"]) == ["inspect_page_comparison"]
    system_text = updated["messages"][0]["content"]
    for dropped in ("edit_box", "edit_text_layout", "skip_pages"):
        assert dropped in system_text
        assert dropped in applied[0]
    assert "KHÔNG khả dụng" in system_text
