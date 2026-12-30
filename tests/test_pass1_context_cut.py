"""Pass1 context-carrying cuts (Grand Duke token trace 2026-12-30).

Pass1 transcript was carried three times: resent every Pass1 turn,
seeded whole into Pass2, then duplicated as Pass2 ``script=`` lines.
These tests pin the cuts: epoch-block Pass1 history with a cast
registry, no transcript seed into Pass2, canonical archived JSON, and
no full re-read when only the vision lane changed on resume.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from app.ai_providers import resolve_provider
from app.translation.reader_first import (
    SESSION_EPOCH_TURNS,
    ReaderFirstClient,
    _cast_registry_line,
    _pass1_history_window,
    checkpoint_discard_reason,
)
from app.translation.waterfall_session import WaterfallItem


def _items(count: int, per_page: int = 1) -> list[WaterfallItem]:
    return [
        WaterfallItem(
            seq=i + 1, page_index=i // per_page, obj_id=f"p{i // per_page}_b{i}",
            region={"x1": 10, "y1": 10, "x2": 110, "y2": 80},
            sig=f"s{i + 1}", char_budget=30,
        )
        for i in range(count)
    ]


def _rows(ids, spk="Hero"):
    return {"items": [
        {"id": i, "src": f"LINE {i}", "kind": "speech", "spk": spk, "to": "Reader"}
        for i in ids
    ]}


def test_pass2_not_seeded_with_pass1_transcript(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    saved: list[dict] = []
    client = ReaderFirstClient(
        provider, "meta/muse-ember", "test-key", target_lang="vi", workers=1,
        checkpoint_save_cb=lambda s: saved.append(dict(s)),
    )
    items = _items(6)  # 6 pages -> 2 Pass1 turns
    img = np.full((120, 120, 3), 240, dtype=np.uint8)
    l4_calls: list[list[dict]] = []

    def capture(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            ids = [1, 2, 3] if not saved or len(saved[-1].get("pass1_by_seq") or {}) < 3 else [4, 5, 6]
            payload = _rows(ids)
            # Raw reply carries prose + [code 1]; archive must canonicalise.
            return (payload, "Here you go:\n" + json.dumps(payload) + "\n[code 1]", {}, 0.0)
        l4_calls.append(messages)
        return ({"translations": [{"id": i, "text": f"V{i}"} for i in range(1, 7)]}, "{}", {}, 0.0)

    monkeypatch.setattr(client, "_call_chat_json", capture)
    res = client.run_chapter(items, image_loader=lambda _pi: img, comic_format="manga")
    assert not res.errors
    assert len(l4_calls) == 1
    # System + one user chunk only: no archived reading turns seeded.
    assert [m["role"] for m in l4_calls[0]] == ["system", "user"]
    assert "archived" not in str(l4_calls[0])
    assert "script =" in l4_calls[0][-1]["content"]
    # Archived assistant turns are canonical JSON, prose/[code 1] stripped.
    turns = saved[-1]["pass1_session_turns"]
    assert len(turns) == 2
    for t in turns:
        assert "[code 1]" not in t["assistant"]
        assert json.loads(t["assistant"])["items"]


def test_pass1_history_window_epoch_blocks() -> None:
    archived = [
        {"user": f"u{t}", "assistant": f"a{t}", "turn": t}
        for t in range(1, SESSION_EPOCH_TURNS + 4)
    ]
    # Inside first epoch: everything so far.
    w = _pass1_history_window(archived[:3], 4)
    assert [r["turn"] for r in w] == [1, 2, 3]
    # First turn of second epoch: only last 2 turns of previous epoch.
    w = _pass1_history_window(archived[:SESSION_EPOCH_TURNS], SESSION_EPOCH_TURNS + 1)
    assert [r["turn"] for r in w] == [SESSION_EPOCH_TURNS - 1, SESSION_EPOCH_TURNS]
    # Mid second epoch: seed pair + this epoch's turns, nothing older.
    w = _pass1_history_window(archived, SESSION_EPOCH_TURNS + 4)
    assert [r["turn"] for r in w] == [
        SESSION_EPOCH_TURNS - 1, SESSION_EPOCH_TURNS,
        SESSION_EPOCH_TURNS + 1, SESSION_EPOCH_TURNS + 2, SESSION_EPOCH_TURNS + 3,
    ]


def test_cast_registry_line_distinct_labels_in_order() -> None:
    rows = {
        2: {"spk": "Adriana", "to": "Galahad"},
        1: {"spk": "Galahad", "to": "Adriana"},
        3: {"spk": "Narrator", "to": "Reader"},
        4: {"spk": "", "to": "?"},
    }
    line = _cast_registry_line(rows)
    assert line.index("Galahad") < line.index("Adriana") < line.index("Narrator")
    assert "Reader" not in line and "?" not in line
    assert _cast_registry_line({}) == ""


def test_lane_swap_with_same_content_keeps_pass1_rows() -> None:
    state = {"pass1_by_seq": {str(i): {"src": "x"} for i in range(39)}}
    # Same content (base_ok), only vision lane changed: no discard.
    assert checkpoint_discard_reason(
        state, state_fresh=True, pass1_ok=False, full_fp_match=False,
        pass2_route_ok=True, base_ok=True, setting_ok=True,
    ) is None
    # Content changed: still discards and reports.
    reason = checkpoint_discard_reason(
        state, state_fresh=False, pass1_ok=False, full_fp_match=False,
        pass2_route_ok=False, base_ok=False, setting_ok=True,
    )
    assert reason is not None and reason["pass1_rows_discarded"] == 39
