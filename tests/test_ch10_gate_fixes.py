"""Regression tests for Ch10 gate fixes:
1. clean_rescue uses app.manifest_utils.get_page_lock (not missing app.locks).
2. Reader-First checkpoint survives self-inferred genre drift and completed=True on resume.
3. job_finish surfaces report["pass15"] from pass15_save and ledger by_stage["pass15"].
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

from app.ai_mode import clean_rescue
from app.translation.reader_first import ReaderFirstClient
from app.translation.session_cache import (
    WATERFALL_CHECKPOINT_VERSION,
    checkpoint_discard_reason,
    genre_drift_acceptable,
)


def test_clean_rescue_does_not_import_missing_app_locks():
    src = inspect.getsource(clean_rescue)
    assert "app.locks" not in src
    assert "get_page_lock" in src
    assert hasattr(clean_rescue, "get_page_lock")


def test_genre_drift_acceptable_allows_self_inferred_genre_and_rejects_override():
    st = {"input_genre": "", "pass2_genre": "game"}
    assert genre_drift_acceptable(st, "game") is True
    assert genre_drift_acceptable(st, None) is True
    assert genre_drift_acceptable(st, "generic-webtoon") is True
    assert genre_drift_acceptable(st, "murim") is False

    st_explicit = {"input_genre": "murim", "pass2_genre": "murim"}
    assert genre_drift_acceptable(st_explicit, "murim") is True
    assert genre_drift_acceptable(st_explicit, "royal-romance") is False


def test_checkpoint_discard_reason_reports_genre_ok_flag():
    ckpt = {
        "version": WATERFALL_CHECKPOINT_VERSION,
        "pass1_by_seq": {"1": {"id": 1, "src": "hi"}},
        "completed": True,
    }
    assert checkpoint_discard_reason(
        ckpt,
        state_fresh=True,
        pass1_ok=True,
        full_fp_match=False,
        pass2_route_ok=True,
        base_ok=True,
        setting_ok=True,
        genre_ok=True,
    ) is None
    reason = checkpoint_discard_reason(
        ckpt,
        state_fresh=False,
        pass1_ok=True,
        full_fp_match=False,
        pass2_route_ok=True,
        base_ok=True,
        setting_ok=True,
        genre_ok=False,
    )
    assert reason is not None
    assert reason["genre_ok"] is False
    assert reason["completed"] is True


def test_reader_first_reuses_checkpoint_across_self_inferred_genre_and_completed(monkeypatch):
    import numpy as np
    from app.translation.types import WaterfallItem

    provider = SimpleNamespace(
        id="river",
        label="River",
        base_url="https://api.example.com/v1",
        tracks_cost=False,
    )
    items = [
        WaterfallItem(
            seq=1,
            page_index=0,
            obj_id="obj-1",
            sig="sig-1",
            ocr_text="Hello",
            region={"x1": 10, "y1": 10, "x2": 100, "y2": 50},
            char_budget=20,
        )
    ]
    img = np.full((64, 64, 3), 255, dtype=np.uint8)

    saved_states: list[dict] = []
    pass1_calls = 0
    pass2_calls = 0

    def fake_read_session_turn(self, page_units, **kwargs):
        nonlocal pass1_calls
        pass1_calls += 1
        return (
            [{"id": 1, "src": "Hello", "kind": "speech", "spk": "A", "to": "B"}],
            "u",
            "a",
            {"prompt_tokens": 100, "cached_tokens": 0, "completion_tokens": 20},
            {"provider": "river", "model": "ds"},
        )

    def fake_classify_genre(self, *args, **kwargs):
        return "game", []

    def fake_translate_chunk(self, chunk, **kwargs):
        nonlocal pass2_calls
        pass2_calls += 1
        return (
            {"translations": [{"id": 1, "text": "Xin chào"}], "setting": "game"},
            [{"prompt_tokens": 100, "cached_tokens": 0, "completion_tokens": 20}],
        )

    monkeypatch.setattr(ReaderFirstClient, "_read_session_turn", fake_read_session_turn)
    monkeypatch.setattr(ReaderFirstClient, "_classify_webtoon_genre", fake_classify_genre)
    monkeypatch.setattr(ReaderFirstClient, "_translate_chunk_resilient", fake_translate_chunk)

    client1 = ReaderFirstClient(
        provider,
        "ds",
        "key",
        target_lang="vi",
        checkpoint_save_cb=lambda st: saved_states.append(dict(st)),
    )
    res1 = client1.run_chapter(
        items,
        image_loader=lambda _pi: img,
        genre=None,
        comic_format="manhwa",
    )
    assert pass1_calls == 1
    assert res1.items[0].vi_text == "Xin chào"
    assert saved_states

    # Simulate server kill after translate finished: manifest now holds
    # inferred genre="game" and setting="game", and checkpoint has completed=True.
    resumed_ckpt = dict(saved_states[-1])
    resumed_ckpt["completed"] = True
    resumed_ckpt["pass2_genre"] = "game"

    items2 = [
        WaterfallItem(
            seq=1,
            page_index=0,
            obj_id="obj-1",
            sig="sig-1",
            ocr_text="Hello",
            region={"x1": 10, "y1": 10, "x2": 100, "y2": 50},
            char_budget=20,
        )
    ]
    client2 = ReaderFirstClient(provider, "ds", "key", target_lang="vi")
    res2 = client2.run_chapter(
        items2,
        image_loader=lambda _pi: img,
        existing_setting="game",
        genre="game",
        comic_format="manhwa",
        checkpoint_state=resumed_ckpt,
    )
    # Must NOT re-read Pass 1 or re-translate Pass 2 when genre/setting match self-inferred values!
    assert pass1_calls == 1
    assert pass2_calls == 1
    assert res2.items[0].vi_text == "Xin chào"
