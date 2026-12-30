from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from app.ai_mode.chapter_flow import ChapterFlowMixin
from app.ai_mode.checkpoint import (
    clear_job_checkpoint,
    load_waterfall_state,
    save_waterfall_state,
)
from app.ai_providers import AIProvider
from app.routers.ai_mode import AIModeStartRequest
from app.translation.request_ledger import RequestLedger
from app.translation.waterfall_session import (
    WaterfallItem,
    WaterfallSessionClient,
    build_l1_crop_grid,
    dedup_chapter_items,
    escape_script_text,
    group_l2_batches,
    sanitize_l1_item,
    should_use_l2_reasoning,
    unescape_ui_text,
)


def _dummy_provider() -> AIProvider:
    return AIProvider(
        id="minirouter",
        label="MiniRouter",
        protocol="openai",
        api_base="https://api.minirouter.sh/v1",
        default_qc_model="deepseek/deepseek-v4.1-flash-1017",
        default_translation_model="deepseek/deepseek-v4.1-flash-1017",
        env_names=("MINI_API_KEY",),
        request_profile="deepseek",
        image_transport="data_url",
        supports_visual_qc=True,
        supports_translation=True,
        tracks_cost=True,
    )


def test_l0_dedup_drops_out_of_core_overlap_and_inpage_iou_and_specks():
    pages = [
        {
            "original": "p0.png",
            "height": 3600,
            "stitch_core": {"core_y1": 768, "core_y2": 2838},
            "text_objects": [
                # Inside core: kept
                {"id": "p0_keep", "region": {"x1": 500, "y1": 2500, "x2": 700, "y2": 2600}, "verified_balloon": True},
                # Overlapping duplicate inside core (IoU >= 0.70): dropped
                {"id": "p0_dup", "region": {"x1": 505, "y1": 2505, "x2": 695, "y2": 2595}, "verified_balloon": False},
                # Below core_y2 (belongs to page 1): dropped by stitch_core!
                {"id": "p0_overlap_bottom", "region": {"x1": 580, "y1": 3200, "x2": 757, "y2": 3350}, "verified_balloon": True},
                # Tiny unverified speck: dropped
                {"id": "p0_speck", "region": {"x1": 10, "y1": 1000, "x2": 18, "y2": 1008}, "verified_balloon": False},
            ],
        },
        {
            "original": "p1.png",
            "height": 4000,
            "stitch_core": {"core_y1": 768, "core_y2": 4000},
            "text_objects": [
                # Above core_y1 (belongs to page 0): dropped by stitch_core!
                {"id": "p1_overlap_top", "region": {"x1": 500, "y1": 430, "x2": 700, "y2": 530}, "verified_balloon": True},
                # Inside core: kept
                {"id": "p1_keep", "region": {"x1": 580, "y1": 1150, "x2": 757, "y2": 1280}, "verified_balloon": True},
            ],
        },
    ]

    items, dropped, stats = dedup_chapter_items(pages, [0, 1])
    assert [it.obj_id for it in items] == ["p0_keep", "p1_keep"]
    assert [it.seq for it in items] == [1, 2]
    assert stats["core_dropped"] == 2
    assert stats["iou_dropped"] == 1
    assert stats["speck_dropped"] == 1
    assert set(dropped[0]) == {"p0_dup", "p0_speck"}


def test_l1_sanitizer_and_script_escaping():
    # Dialogue merges soft line breaks
    t, k = sanitize_l1_item("WHAT DO I\nEXCHANGE FOR\nCASH?", "speech", True)
    assert (t, k) == ("WHAT DO I EXCHANGE FOR CASH?", "speech")

    # UI preserves real newlines and never leaks '/'
    t_ui, k_ui = sanitize_l1_item("SEX OFFENDER - KOKI\nWILL BE ERASED", "ui", False)
    assert t_ui == "SEX OFFENDER - KOKI\nWILL BE ERASED"
    assert k_ui == "ui"
    esc = escape_script_text(t_ui)
    assert esc == "SEX OFFENDER - KOKI\\nWILL BE ERASED"
    assert "/" not in esc
    assert unescape_ui_text("TỘI PHẠM - KOKI\\nSẼ BỊ XÓA", "ui") == "TỘI PHẠM - KOKI\nSẼ BỊ XÓA"

    # Watermarks -> skip; short katakana/hangul SFX outside balloons -> sfx (reader content)
    assert sanitize_l1_item("ASURASCANS.COM", "title", False) == ("", "skip")
    assert sanitize_l1_item("ブルル", "speech", False) == ("ブルル", "sfx")
    assert sanitize_l1_item("휘이잉", "speech", False) == ("휘이잉", "sfx")
    # Inside verified balloon -> kept as speech!
    assert sanitize_l1_item("ハッ?", "speech", True) == ("ハッ?", "speech")


def test_l2_grouping_and_adaptive_reasoning():
    ui_only = [
        WaterfallItem(seq=1, page_index=0, obj_id="o1", region={"x1": 0, "y1": 0, "x2": 50, "y2": 50}, sig="0,0,50,50", kind="ui", raw_text="SYSTEM"),
        WaterfallItem(seq=2, page_index=0, obj_id="o2", region={"x1": 0, "y1": 60, "x2": 50, "y2": 110}, sig="0,60,50,110", kind="narration", raw_text="DAY 1"),
    ]
    single_speech = [
        WaterfallItem(seq=3, page_index=1, obj_id="o3", region={"x1": 0, "y1": 0, "x2": 50, "y2": 50}, sig="0,0,50,50", kind="speech", raw_text="HM?"),
    ]
    multi_dialogue = [
        WaterfallItem(seq=4, page_index=2, obj_id="o4", region={"x1": 0, "y1": 0, "x2": 50, "y2": 50}, sig="0,0,50,50", kind="speech", raw_text="HEY!"),
        WaterfallItem(seq=5, page_index=2, obj_id="o5", region={"x1": 0, "y1": 60, "x2": 50, "y2": 110}, sig="0,60,50,110", kind="speech", raw_text="WHAT?"),
    ]
    assert should_use_l2_reasoning(ui_only) is False
    assert should_use_l2_reasoning(single_speech) is False
    assert should_use_l2_reasoning(multi_dialogue) is True

    by_page = {0: ui_only, 1: single_speech, 2: multi_dialogue}
    assert group_l2_batches(by_page, max_pages=2, max_items=14) == [[0, 1], [2]]


def test_l1_crop_grid_encodes_valid_jpeg():
    img = np.full((300, 300, 3), 220, dtype=np.uint8)
    it = WaterfallItem(
        seq=7, page_index=0, obj_id="o7",
        region={"x1": 40, "y1": 40, "x2": 160, "y2": 100}, sig="40,40,160,100",
        verified_balloon=True,
    )
    jpg = build_l1_crop_grid([it], lambda _pi: img)
    assert jpg[:2] == b"\xff\xd8"
    assert len(jpg) > 500


def test_waterfall_client_e2e_peek_compaction_guardrails_and_checkpoint_resume(monkeypatch):
    provider = _dummy_provider()
    img = np.full((400, 400, 3), 230, dtype=np.uint8)
    items = [
        WaterfallItem(seq=1, page_index=0, obj_id="a", region={"x1": 10, "y1": 10, "x2": 150, "y2": 80}, sig="10,10,150,80", verified_balloon=True),
        WaterfallItem(seq=2, page_index=0, obj_id="b", region={"x1": 10, "y1": 100, "x2": 150, "y2": 180}, sig="10,100,150,180", verified_balloon=True),
        WaterfallItem(seq=3, page_index=1, obj_id="c", region={"x1": 10, "y1": 10, "x2": 200, "y2": 120}, sig="10,10,200,120", verified_balloon=False),
        WaterfallItem(seq=4, page_index=1, obj_id="d", region={"x1": 210, "y1": 10, "x2": 300, "y2": 80}, sig="210,10,300,80", verified_balloon=False),
    ]

    recorded_calls: list[dict] = []
    prefix_hashes: dict[str, str] = {}
    l1_call_count = 0

    def _msgs_hash(msgs):
        import hashlib
        return hashlib.sha256(
            json.dumps(msgs, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

    def fake_call_chat_json(self, messages, *, reasoning_effort="none", max_tokens=2048, read_timeout_s=120, stage_tag="translate", retries=2):
        nonlocal l1_call_count
        # Guardrail: NEVER send trailing assistant prefill!
        assert messages[-1]["role"] != "assistant"
        if stage_tag == "l3_director":
            prefix_hashes["l3"] = _msgs_hash(messages[:2])
        recorded_calls.append({
            "stage": stage_tag,
            "reasoning_effort": reasoning_effort,
            "n_msgs": len(messages),
            "messages": messages,
        })
        usage = {"prompt_tokens": 500, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 256}}

        if stage_tag == "l1_ocr":
            l1_call_count += 1
            if l1_call_count == 1:
                # Deliberately skip verified_balloon #2 to test deterministic retry!
                data = {
                    "1": {"t": "DON'T YOU KNOW?!", "k": "speech"},
                    "2": {"t": "", "k": "skip"},
                    "3": {"t": "KOKI\nWILL BE ERASED", "k": "ui"},
                    "4": {"t": "ブルル", "k": "speech"},
                }
            else:
                # Retry recovers verified_balloon #2!
                data = {"2": {"t": "YES, SIR.", "k": "speech"}}
            return data, json.dumps(data, ensure_ascii=False), usage, 0.0005

        if stage_tag == "l2_grounding":
            data = {
                "1": {"spk": "maid", "to": "butler", "tone": "shocked", "cue": "tail to maid", "conf": "low"},
                "2": {"spk": "butler", "to": "maid", "tone": "calm", "cue": "older man", "conf": "high"},
                "3": {"spk": "System", "to": "Eiyu", "tone": "neutral", "cue": "blue panel", "conf": "high"},
            }
            return data, json.dumps(data, ensure_ascii=False), usage, 0.0006

        if stage_tag == "l3_director":
            data = {
                "setting": "western",
                "characters": {"Maid": "hầu gái trẻ", "Butler": "quản gia nam lớn tuổi", "System": "hệ thống"},
                "address_matrix": {"Maid -> Butler": "tôi - ông", "System -> Eiyu": "(vô nhân xưng)"},
                "glossary": {"ERASED": "XÓA BỎ"},
                "speaker_map": {"1": "Maid -> Butler", "2": "Butler -> Maid", "3": "System -> Eiyu"},
                "inspect_pages": [0],
            }
            return data, json.dumps(data, ensure_ascii=False), usage, 0.0008

        if stage_tag == "peek_page":
            # Verify 768px image was actually attached to the peek_page fork!
            last_content = messages[-1]["content"]
            assert isinstance(last_content, list)
            assert any(isinstance(p, dict) and p.get("type") == "image_url" for p in last_content)
            prefix_hashes["peek"] = _msgs_hash(messages[:-1])
            data = {"speaker_updates": {"1": "Maid -> Butler"}, "address_updates": {"Maid -> Butler": "tôi - ngài"}}
            return data, json.dumps(data, ensure_ascii=False), usage, 0.0003

        if stage_tag == "l4_session":
            # Verify peek fork left main session append-only: text summary only, no image.
            for m in messages:
                assert not (isinstance(m.get("content"), list) and any(p.get("type") == "image_url" for p in m["content"]))
            assert _msgs_hash(messages[:2]) == prefix_hashes["l3"]
            assert _msgs_hash(messages[:3]) == prefix_hashes["peek"]
            assert any(
                isinstance(m.get("content"), str)
                and "TOOL RESULT peek_page" in m["content"] and "closed to save context" in m["content"]
                for m in messages
            )
            data = {
                "1": "Cô không biết sao?!",  # deliberately wrong pronoun so L5 fixes it
                "2": "Vâng, thưa cô.",
                "3": "KOKI\\nSẼ BỊ XÓA BỎ",
                "4": "Rung rẩy",
            }
            return data, json.dumps(data, ensure_ascii=False), usage, 0.0004

        if stage_tag == "l5_qa":
            # Verify few-shot reasoning_content anchor is present on assistant history turn!
            assert any(m.get("role") == "assistant" and m.get("reasoning_content") for m in messages)
            data = {
                "fixes": {
                    "1": {"reason": "Quản gia là nam, phải gọi ngài", "vi": "Ngài không biết sao?!"},
                    "2": {"reason": "", "vi": "Ignored empty reason"},
                    "999": {"reason": "Unknown ID", "vi": "Ignored unknown"},
                }
            }
            return data, json.dumps(data, ensure_ascii=False), usage, 0.0005

        raise AssertionError(f"Unexpected stage {stage_tag}")

    monkeypatch.setattr(WaterfallSessionClient, "_call_chat_json", fake_call_chat_json)

    saved_states: list[dict] = []
    client = WaterfallSessionClient(
        provider,
        provider.default_qc_model,
        "test-key",
        target_lang="vi",
        workers=2,
        checkpoint_save_cb=lambda st: saved_states.append(json.loads(json.dumps(st))),
    )

    res = client.run_chapter(items, image_loader=lambda _pi: img)

    # 1. Verify L1 retry recovered balloon #2 and classified SFX #4 as sfx
    by_id = {it.obj_id: it for it in res.items}
    assert by_id["b"].raw_text == "YES, SIR."
    assert by_id["d"].kind == "sfx"

    # 2. Verify peek_page ran & updated address_matrix
    assert res.peek_pages == [0]
    assert res.director["address_matrix"]["Maid -> Butler"] == "tôi - ngài"

    # 3. Verify L4 UI newline preserved cleanly without '/'
    assert by_id["c"].vi_text == "KOKI\nSẼ BỊ XÓA BỎ"

    # 4. Verify L5 fixed #1 and guardrails blocked empty-reason #2 and unknown #999
    assert by_id["a"].vi_text == "Ngài không biết sao?!"
    assert by_id["b"].vi_text == "Vâng, thưa cô."
    assert list(res.applied_fixes.keys()) == ["1"]

    # 5. Verify reasoning_effort policy per stage
    efforts = {c["stage"]: c["reasoning_effort"] for c in recorded_calls}
    assert efforts["l1_ocr"] == "none"
    assert efforts["l2_grounding"] == "low"
    assert efforts["l3_director"] == "low"
    assert efforts["peek_page"] == "low"
    assert efforts["l4_session"] == "none"
    assert efforts["l5_qa"] == "low"

    # 6. Verify checkpoint resume performs ZERO LLM calls when reusing final checkpoint!
    assert saved_states
    recorded_calls.clear()
    fresh_items = [
        WaterfallItem(seq=i.seq, page_index=i.page_index, obj_id=i.obj_id, region=dict(i.region), sig=i.sig, verified_balloon=i.verified_balloon)
        for i in items
    ]
    res2 = client.run_chapter(fresh_items, image_loader=lambda _pi: img, checkpoint_state=saved_states[-1])
    assert recorded_calls == []
    assert {it.obj_id: it.vi_text for it in res2.items}["a"] == "Ngài không biết sao?!"


def test_router_defaults_to_reader_first_and_coerces_legacy_modes():
    req_default = AIModeStartRequest(url="https://example.com/ch1")
    assert req_default.execution_mode == "reader_first"
    for mode in ("waterfall", "chapter", "contact_sheet", "legacy", "reader_first", "reader-first"):
        req = AIModeStartRequest(url="https://example.com/ch1", execution_mode=mode)
        assert req.execution_mode == "reader_first"


def test_waterfall_checkpoint_helpers(monkeypatch, tmp_path):
    import app.config as config

    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    ch_dir = tmp_path / "ch_wf"
    ch_dir.mkdir()
    assert save_waterfall_state("ch_wf", {"version": 1, "l1": {"a": {"t": "hi"}}}) is not None
    loaded = load_waterfall_state("ch_wf")
    assert isinstance(loaded, dict) and isinstance(loaded.get("saved_at"), (int, float))
    assert {k: v for k, v in loaded.items() if k != "saved_at"} == {"version": 1, "l1": {"a": {"t": "hi"}}}
    clear_job_checkpoint("ch_wf")
    assert load_waterfall_state("ch_wf") is None


def test_chapter_waterfall_translate_commits_manifest(monkeypatch, tmp_path):
    import app.config as config
    import app.manifest_utils as mu
    import app.series_memory as sm

    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    (raw_dir / "ch1").mkdir(parents=True)
    (proc_dir / "ch1").mkdir(parents=True)

    import cv2

    img = np.full((300, 300, 3), 240, dtype=np.uint8)
    orig_path = raw_dir / "ch1" / "000.png"
    clean_path = proc_dir / "ch1" / "000.png"
    cv2.imwrite(str(orig_path), img)
    cv2.imwrite(str(clean_path), img)

    manifest = {
        "chapter_id": "ch1",
        "source_url": "https://example.com/ch1",
        "pages": [
            {
                "original": str(orig_path),
                "clean": str(clean_path),
                "width": 300,
                "height": 300,
                "boxes": [],
                "text_objects": [
                    {
                        "id": "obj1",
                        "region": {"x1": 20, "y1": 20, "x2": 180, "y2": 90},
                        "verified_balloon": True,
                        "container": "bubble",
                        "translation": "",
                    },
                ],
            }
        ],
    }
    state_box = {"manifest": manifest}

    monkeypatch.setattr(config, "RAW_DIR", raw_dir)
    monkeypatch.setattr(config, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(mu, "load_manifest_raw", lambda _cid: json.loads(json.dumps(state_box["manifest"])))
    monkeypatch.setattr(mu, "save_manifest_raw", lambda _cid, data: state_box.__setitem__("manifest", json.loads(json.dumps(data))))
    monkeypatch.setattr(sm, "load", lambda _k: {"notes": "", "characters": [], "names": [], "terms": [], "address": [], "chapters": [], "manual_keys": []})

    def fake_run_chapter(self, items, **kwargs):
        from app.translation.waterfall_session import WaterfallResult

        items[0].raw_text = "HELLO!"
        items[0].kind = "speech"
        items[0].vi_before_qa = "CHÀO!"
        items[0].vi_text = "CHÀO!"
        return WaterfallResult(
            setting="modern",
            director={
                "setting": "modern",
                "characters": {"Hero": "nam chính"},
                "address_matrix": {"Hero -> Friend": "tôi - cậu"},
                "glossary": {"Mana": "Ma lực"},
                "speaker_map": {"1": "Hero -> Friend"},
            },
            peek_pages=[],
            items=items,
            applied_fixes={},
            dropped_by_page={},
            stage_stats={"l1_ocr": {"calls": 1, "usage": {"prompt_tokens": 100, "completion_tokens": 20}, "cost_usd": 0.0001}},
            prompt_cache={"prompt_tokens": 100, "cached_tokens": 0, "hit_pct": 0.0},
            errors=[],
        )

    from app.translation.reader_first import ReaderFirstClient

    monkeypatch.setattr(ReaderFirstClient, "run_chapter", fake_run_chapter)

    class _DummyRunner(ChapterFlowMixin):
        def __init__(self):
            self.provider = _dummy_provider()
            self.api_key = "k"
            self.settings = SimpleNamespace(
                execution_mode="waterfall",
                url="https://example.com/ch1",
                model=self.provider.default_qc_model,
                target_lang="vi",
                budget_usd=0.30,
                workers=2,
                story_notes="",
            )
            self.job = SimpleNamespace(
                chapter_id="ch1",
                cancel_requested=False,
                cost_usd=0.0,
                request_ledger=RequestLedger(),
            )
            self.report = {"translate_errors": []}
            self._series = None
            self._memory = None

        def _manifest(self):
            return json.loads(json.dumps(state_box["manifest"]))

        def _active_pages(self):
            return [0]

        def _prepare_balloons_and_bounds(self, _indices):
            pass

        async def _create_seam_mirrors(self):
            pass

        async def _sync_seams(self):
            pass

        def _progress(self, done, total, detail=None, stage=None):
            pass

    runner = _DummyRunner()
    asyncio.run(runner.chapter_waterfall_translate())

    committed = state_box["manifest"]["pages"][0]["text_objects"][0]
    assert committed["translation"] == "CHÀO!"
    assert committed["source_read"] == "HELLO!"
    assert committed["typography_role"] == "dialogue"
    assert committed["speaker"] == "Hero -> Friend"
    assert state_box["manifest"]["setting"] == "modern"
    assert runner.report["execution_mode"] == "reader_first"
    assert runner.report["translated"] == 1


def test_request_ledger_parallel_admission_enforces_in_flight_budget():
    from app.translation.request_ledger import RequestLimitReached

    ledger = RequestLedger()
    ledger.configure_chapter(
        budget_usd=0.10,
        tracks_cost=True,
        cancel_check=lambda: False,
        provider_id="minirouter",
        # Unpriced DeepSeek-family snapshot: no authoritative price
        # entry, so the conservative family bound (0.05) applies.
        model="deepseek/deepseek-v4.1-flash-9999",
    )
    # Two concurrent in-flight requests (2 * 0.05 = 0.10) succeed; a 3rd in-flight is denied!
    with ledger.admission("ai_mode:translate"):
        with ledger.admission("ai_mode:translate"):
            with pytest.raises(RequestLimitReached, match="budget_exhausted"):
                with ledger.admission("ai_mode:translate"):
                    pass
    # Once released with zero recorded cost, budget is available again!
    assert ledger.can_send()


def test_request_ledger_covers_global_model_families_and_keeps_unknown_zero():
    ledger = RequestLedger()
    samples = [
        ("minirouter", "anthropic/claude-sonnet-5.5", 0.25),
        ("minirouter", "anthropic/claude-opus-5.5", 0.50),
        ("minirouter", "openai/gpt-5.5-pro", 1.00),
        ("minirouter", "openai/gpt-5.4-mini", 0.03),
        ("minirouter", "google/gemini-4-neon", 0.25),
        ("minirouter", "alibaba/qwen3.8-max-prime", 0.20),
        ("minirouter", "zai/glm-5.3", 0.20),
        ("minirouter", "moonshotai/kimi-k3", 0.30),
        ("minirouter", "mistral/mistral-large-4", 0.15),
        ("minirouter", "spacexai/grok-4.6", 0.20),
        ("minirouter", "minimax/minimax-m4", 0.15),
        ("minirouter", "bytedance/seed-2.1-turbo", 0.15),
        ("minirouter", "xiaomi/mimo-v2.6-flash", 0.05),
        ("minirouter", "synthetic/unknown-model-xyz", 0.0),
    ]
    for prov, model, expected in samples:
        assert ledger._attempt_bound(prov, model) == expected, f"{model} expected {expected}"


def test_page_renderer_source_cap_fallback_for_dark_shout_bubble(monkeypatch):
    import cv2
    import numpy as np
    from PIL import Image
    import app.render.page_renderer as pr
    from app.schemas import RenderRequest

    # Synthetic dark bubble with large white uppercase letters ("FOUND / THEM.")
    orig_bgr = np.full((300, 320, 3), 20, dtype=np.uint8)
    cv2.putText(orig_bgr, "FOUND", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (250, 250, 250), 8)
    cv2.putText(orig_bgr, "THEM.", (55, 220), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (250, 250, 250), 8)
    orig_pil = Image.fromarray(cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB))
    clean_pil = Image.new("RGB", (320, 300), (20, 20, 20))

    captured: list[int | None] = []
    real_draw = pr.render_text_in_box

    def _spy_draw(*args, **kwargs):
        captured.append(kwargs.get("source_cap_px"))
        return real_draw(*args, **kwargs)

    monkeypatch.setattr(pr, "render_text_in_box", _spy_draw)

    obj = {
        "id": "text_dark_shout",
        "shape": "rectangle",
        "region": {"x1": 25, "y1": 35, "x2": 295, "y2": 265},
        "letter_bounds": {"x1": 30, "y1": 40, "x2": 290, "y2": 260},
        "translation": "TÌM THẤY RỒI.",
        "auto_translation": "TÌM THẤY RỒI.",
        "auto_generated": True,
        "origin": "detector",
        "auto_geometry": {"x1": 25, "y1": 35, "x2": 295, "y2": 265},
        "style": {"color": "auto", "font": "emphasis.anton", "fontSize": "auto"},
        "ocr_text_color": "#ffffff",
        "typography_role": "shout",
    }
    req = RenderRequest(chapter_id="test", page_index=0, translations={})
    empty = [{} for _ in range(10)]
    pr.render_text_objects(
        clean_pil,
        req,
        [obj],
        *empty,
        source_image_loader=lambda: orig_pil,
        size_bands={"dialogue": (22.0, 52.0)},
    )
    assert captured and captured[0] is not None and captured[0] >= 40


def test_page_renderer_overrides_tiny_mask_cap_with_raw_source_cap(monkeypatch):
    import base64
    import io
    import cv2
    import numpy as np
    from PIL import Image
    import app.render.page_renderer as pr
    from app.schemas import RenderRequest

    # Original image has big display letters ("LOGOUT / DONE")
    orig_bgr = np.full((300, 320, 3), 245, dtype=np.uint8)
    cv2.putText(orig_bgr, "LOGOUT", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (10, 10, 10), 8)
    cv2.putText(orig_bgr, "DONE.", (45, 220), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (10, 10, 10), 8)
    orig_pil = Image.fromarray(cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB))
    clean_pil = Image.new("RGB", (320, 300), (245, 245, 245))

    # Letters mask has 1 huge merged blob (>0.9*h, filtered out by source_cap_from_mask)
    # plus 3 tiny 12px noise specks so source_cap_from_mask returns ~12px!
    mask = np.zeros((230, 270), dtype=np.uint8)
    mask[5:225, 25:250] = 255
    mask[20:32, 5:14] = 255
    mask[60:72, 5:14] = 255
    mask[100:112, 5:14] = 255
    buf = io.BytesIO()
    Image.fromarray(mask, mode="L").save(buf, format="PNG")
    mask_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    captured: list[int | None] = []
    real_draw = pr.render_text_in_box

    def _spy_draw(*args, **kwargs):
        captured.append(kwargs.get("source_cap_px"))
        return real_draw(*args, **kwargs)

    monkeypatch.setattr(pr, "render_text_in_box", _spy_draw)

    obj = {
        "id": "text_d5_blob",
        "shape": "rectangle",
        "region": {"x1": 25, "y1": 35, "x2": 295, "y2": 265},
        "letter_bounds": {"x1": 25, "y1": 35, "x2": 295, "y2": 265},
        "letters_mask": mask_b64,
        "translation": "ĐĂNG XUẤT HOÀN TẤT.",
        "auto_translation": "ĐĂNG XUẤT HOÀN TẤT.",
        "auto_generated": True,
        "origin": "detector",
        "auto_geometry": {"x1": 25, "y1": 35, "x2": 295, "y2": 265},
        "style": {"color": "auto", "font": "emphasis.anton", "fontSize": "auto"},
        "ocr_text_color": "#010101",
        "typography_role": "shout",
    }
    req = RenderRequest(chapter_id="test", page_index=0, translations={})
    empty = [{} for _ in range(10)]
    pr.render_text_objects(
        clean_pil,
        req,
        [obj],
        *empty,
        source_image_loader=lambda: orig_pil,
        size_bands={"dialogue": (22.0, 52.0)},
    )
    assert captured and captured[0] is not None and captured[0] >= 40


def test_waterfall_l4_includes_source_text_and_handles_missing_cleanup(monkeypatch):
    client = WaterfallSessionClient(
        provider=_dummy_provider(),
        api_key="test-key",
        model="deepseek/deepseek-v4.1-flash-1017",
        target_lang="vi",
    )
    items = [
        WaterfallItem(seq=1, page_index=0, obj_id="o1", region={"x1": 0, "y1": 0, "x2": 100, "y2": 50}, sig="0,0,100,50"),
        WaterfallItem(seq=2, page_index=1, obj_id="o2", region={"x1": 0, "y1": 0, "x2": 100, "y2": 50}, sig="0,0,100,50"),
    ]
    seen_l4_prompts: list[str] = []

    def fake_chat(self, messages, *, reasoning_effort="none", max_tokens=33000, read_timeout_s=180, stage_tag="translate", retries=2):
        if stage_tag == "l1_ocr":
            return {"1": {"t": "LOGOUT COMPLETE.", "k": "ui"}, "2": {"t": "UGH...", "k": "speech"}}, "{}", {}, 0.0
        if stage_tag == "l2_grounding":
            return {"1": {"spk": "System", "to": "?", "tone": "", "cue": "", "conf": "high"}, "2": {"spk": "Hero", "to": "?", "tone": "", "cue": "", "conf": "high"}}, "{}", {}, 0.0
        if stage_tag == "l3_director":
            return {"setting": "modern", "characters": {}, "address_matrix": {}, "glossary": {}, "speaker_map": {}, "inspect_pages": []}, "{}", {}, 0.0
        if stage_tag == "l4_session":
            user_txt = str(messages[-1]["content"])
            seen_l4_prompts.append(user_txt)
            if len(seen_l4_prompts) == 1:
                # Deliberately miss #2 to exercise chunked missing_l4 cleanup (previously NameError: L4_CHUNK_SIZE)
                return {"1": "ĐĂNG XUẤT HOÀN TẤT."}, '{"1":"ĐĂNG XUẤT HOÀN TẤT."}', {}, 0.0
            return {"2": "HỰ..."}, '{"2":"HỰ..."}', {}, 0.0
        return {"fixes": []}, '{"fixes":[]}', {}, 0.0

    monkeypatch.setattr(WaterfallSessionClient, "_call_chat_json", fake_chat)
    dummy_img = np.full((200, 200, 3), 255, dtype=np.uint8)
    res = client.run_chapter(items, image_loader=lambda _pi: dummy_img)
    assert len(seen_l4_prompts) == 2
    assert "#1 [ui]: LOGOUT COMPLETE." in seen_l4_prompts[0]
    assert "#2 [speech]: UGH..." in seen_l4_prompts[0]
    assert "#2 [speech]: UGH..." in seen_l4_prompts[1]
    assert res.items[0].vi_text == "ĐĂNG XUẤT HOÀN TẤT."
    assert res.items[1].vi_text == "HỰ..."


def test_waterfall_caches_rejected_none_reasoning_effort_and_raises_timeout(monkeypatch):
    import app.api_proxy as api_proxy
    import app.translation.waterfall_session as ws

    assert ws.PROXY_SAFE_READ_TIMEOUT_S >= 600
    assert ws.PROXY_SAFE_DIRECTOR_TIMEOUT_S >= 600
    ws._REJECTED_NONE_EFFORT_MODELS.clear()

    sent_payloads: list[dict] = []

    class _FakeResp:
        status_code = 200
        headers = {}

        def json(self):
            return {"choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}], "usage": {}}

        def close(self):
            pass

    def fake_proxy_post(**kwargs):
        sent_payloads.append(dict(kwargs["payload"]))
        # Simulate api_proxy stripping reasoning_effort="none" after HTTP 400 on call 1
        final_p = dict(kwargs["payload"])
        final_p.pop("reasoning_effort", None)
        return _FakeResp(), final_p, {}

    monkeypatch.setattr(api_proxy, "proxy_post", fake_proxy_post)

    client = WaterfallSessionClient(
        provider=_dummy_provider(),
        api_key="test-key",
        model="deepseek/deepseek-v4.1-flash-1017",
        target_lang="vi",
    )
    msgs = [{"role": "user", "content": "hi"}]
    client._call_chat_json(msgs, reasoning_effort="none", stage_tag="l1_ocr")
    client._call_chat_json(msgs, reasoning_effort="none", stage_tag="l1_ocr")

    assert sent_payloads[0].get("reasoning_effort") == "none"
    assert "reasoning_effort" not in sent_payloads[1]
    ws._REJECTED_NONE_EFFORT_MODELS.clear()


def test_glossary_names_from_cast_populates_names_and_syncs_series_memory():
    from app import series_memory
    from app.ai_mode.chapter_flow import glossary_names_from_cast

    dir_chars = {
        "Kan": "nhân vật chính nam, chiến binh tóc đen",
        "Raul": "thợ săn rồng đã khuất",
        "Goblin Lord": "trùm quái vật",
    }
    learned_terms = [
        {"source": "Goblin Lord", "target": "Chúa Tể Goblin"},
        {"source": "Labyrinth Tower", "target": "Tháp Mê Cung"},
    ]
    names = glossary_names_from_cast(dir_chars, learned_terms)
    assert len(names) == 3
    by_src = {e["source"]: e for e in names}
    assert by_src["Kan"] == {"source": "Kan", "target": "Kan", "note": "nhân vật chính nam, chiến binh tóc đen"}
    assert by_src["Goblin Lord"]["target"] == "Chúa Tể Goblin"

    # Must survive series_memory.learn() intact
    learned = series_memory.learn(
        series_memory.empty(),
        {"names": names, "terms": learned_terms},
        [{"name": k, "note": v} for k, v in dir_chars.items()],
        [],
        "https://example.com/comic/ch5",
    )
    assert len(learned["names"]) == 3
    assert {e["source"] for e in learned["names"]} == {"Kan", "Raul", "Goblin Lord"}


def test_bubble_mask_rejects_hollow_ui_frame_around_artwork():
    import cv2
    from app.detector.bubble_mask import derive_bubble_mask

    # Simulate p01 forum post card: light-gray header + U-shaped gray frame around a dark character thumbnail.
    img = np.full((700, 600, 3), 30, dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (560, 640), (210, 210, 210), -1)  # gray card background
    cv2.rectangle(img, (80, 220), (520, 600), (45, 70, 120), -1)   # embedded character artwork thumbnail
    cv2.putText(img, "GENERAL DISCUSSION", (70, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 3)
    cv2.putText(img, "RECOMMENDED POST", (70, 165), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 3)

    mask = derive_bubble_mask(img, (60, 65, 500, 195))
    # Must NOT swallow the thumbnail down to y=640; should fall back to tight rect around the header text.
    assert mask["kind"] == "rect"
    assert mask["bbox"][3] <= 210


def test_request_ledger_waits_for_in_flight_reservation_instead_of_false_budget_exhausted():
    import threading
    import time
    from app.translation.request_ledger import RequestLedger

    ledger = RequestLedger()
    ledger.configure_chapter(
        budget_usd=0.06,  # fits 1 in-flight deepseek reservation ($0.05) at a time, not 2 simultaneously
        tracks_cost=True,
        cancel_check=lambda: False,
        provider_id="minirouter",
        model="deepseek/deepseek-v4.1-flash-1017",
        total_requests=10,
    )
    started = threading.Event()
    results = []

    def worker(wid):
        with ledger.admission("ai_mode:translate", provider_id="minirouter", model="deepseek/deepseek-v4.1-flash-1017"):
            if wid == 1:
                started.set()
                time.sleep(0.15)
            results.append(wid)

    t1 = threading.Thread(target=worker, args=(1,))
    t2 = threading.Thread(target=worker, args=(2,))
    t1.start()
    assert started.wait(timeout=2.0)
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert sorted(results) == [1, 2]
    assert ledger.snapshot()["denied_requests"] == {}


def test_accept_l5_fix_blocks_regressions_and_allows_targeted_fixes():
    from app.translation.waterfall_session import accept_l5_fix

    # 1. Valid pronoun/address fix is accepted
    it_pron = WaterfallItem(
        seq=1, page_index=0, obj_id="o1", region={"x1": 0, "y1": 0, "x2": 50, "y2": 50},
        sig="0,0,50,50", kind="speech", raw_text="Don't you know?",
        vi_before_qa="Cô không biết sao?",
    )
    assert accept_l5_fix(it_pron, "Ngài không biết sao?", "Quản gia là nam, đổi cô -> ngài") is True

    # 2. Style-only polish without any real error is rejected
    it_fluent = WaterfallItem(
        seq=2, page_index=0, obj_id="o2", region={"x1": 0, "y1": 0, "x2": 50, "y2": 50},
        sig="0,0,50,50", kind="speech", raw_text="I am very glad to see you again.",
        vi_before_qa="Tôi rất vui khi được gặp lại cậu.",
    )
    assert accept_l5_fix(
        it_fluent,
        "Mình cảm thấy vô cùng phấn khởi lúc tái ngộ bạn.",
        "Lời thoại mượt và tự nhiên hơn",
    ) is False

    # 3. Fake pronoun reason disguising a full sentence rewrite is rejected
    assert accept_l5_fix(
        it_fluent,
        "Đừng hòng tôi chấp nhận yêu cầu này nữa.",
        "Sai đại từ",
    ) is False

    # 4. ALL-CAPS regression on normal dialogue is rejected, while UI keeps ALL-CAPS fix
    assert accept_l5_fix(it_pron, "NGÀI KHÔNG BIẾT SAO?", "Đổi đại từ sang ngài") is False
    it_ui = WaterfallItem(
        seq=3, page_index=0, obj_id="o3", region={"x1": 0, "y1": 0, "x2": 50, "y2": 50},
        sig="0,0,50,50", kind="ui", raw_text="YOU WILL BE DELETED",
        vi_before_qa="TA SẼ BỊ XÓA BỎ",
    )
    assert accept_l5_fix(it_ui, "BẠN SẼ BỊ XÓA BỎ", "System/UI phải vô nhân xưng") is True

    # 5. Dropping confirmed numeric tokens or regressing into untranslated EN leak is rejected
    it_num = WaterfallItem(
        seq=4, page_index=0, obj_id="o4", region={"x1": 0, "y1": 0, "x2": 50, "y2": 50},
        sig="0,0,50,50", kind="speech", raw_text="Level 150 is insane!",
        vi_before_qa="Cấp 150 quá điên rồ!",
    )
    assert accept_l5_fix(it_num, "Quái vật này quá điên rồ!", "Dịch sai so với SRC") is False
    assert accept_l5_fix(it_fluent, "Honestly I am glad to see you", "Fix leak") is False

    # 6. Fixing an actual EN leak or explicit SRC mistranslation is accepted
    it_leak = WaterfallItem(
        seq=5, page_index=0, obj_id="o5", region={"x1": 0, "y1": 0, "x2": 50, "y2": 50},
        sig="0,0,50,50", kind="speech", raw_text="What the hell?!",
        vi_before_qa="What the hell?!",
    )
    assert accept_l5_fix(it_leak, "Cái quái gì thế?!", "Dịch sót tiếng Anh") is True
    assert accept_l5_fix(it_fluent, "Tôi thật sự không muốn gặp lại anh.", "Dịch sai nghĩa so với SRC") is True


def test_prioritize_series_context_retains_active_late_entries():
    from app.translation.retrieval import prioritize_series_context

    chars = {f"OldChar{i}": f"role {i}" for i in range(45)}
    chars["Valkyrie Aria"] = "female knight commander"
    glossary = [{"source": f"OldTerm{i}", "target": f"Thuật{i}"} for i in range(65)]
    glossary.append({"source": "Abyssal Core", "target": "Lõi Vực Thẳm"})
    address = [{"from": f"A{i}", "to": f"B{i}", "self": "tôi", "other": "anh"} for i in range(42)]
    address.append({"from": "Aria", "to": "Jin", "self": "tôi", "other": "ngài"})

    sel_chars, sel_gloss, sel_addr = prioritize_series_context(
        chars, glossary, address,
        ["Aria grabbed the Abyssal Core before falling back.", "Jin nodded quietly."],
    )
    assert len(sel_chars) == 40
    assert any(k == "Valkyrie Aria" for k, _ in sel_chars)
    assert len(sel_gloss) == 60
    assert any(g["source"] == "Abyssal Core" for g in sel_gloss)
    assert len(sel_addr) == 40
    assert any(a["from"] == "Aria" and a["to"] == "Jin" for a in sel_addr)


def test_l4_output_truncated_splits_batch_instead_of_retrying_same_payload(monkeypatch):
    from app.translation.token_budget import OutputTruncated
    import app.translation.waterfall_session as ws

    monkeypatch.setattr(ws, "L4_TURN_SIZE", 4)
    img = np.full((120, 120, 3), 245, dtype=np.uint8)
    client = WaterfallSessionClient(_dummy_provider(), "deepseek/deepseek-v4.1-flash-1017", "key", workers=1)

    items = [
        WaterfallItem(seq=i, page_index=0, obj_id=f"o{i}", region={"x1": 10, "y1": 10, "x2": 90, "y2": 40}, sig="0")
        for i in range(1, 5)
    ]

    l4_prompts: list[str] = []

    def fake_call(messages, **kwargs):
        stage = kwargs.get("stage_tag")
        user_txt = messages[-1]["content"] if isinstance(messages[-1]["content"], str) else messages[-1]["content"][0]["text"]
        if stage == "l1_ocr":
            out = {str(it.seq): {"t": f"Hello line {it.seq}!", "k": "speech"} for it in items}
            return out, json.dumps(out), {}, 0.0
        if stage == "l2_grounding":
            out = {str(it.seq): {"spk": "A", "to": "B", "conf": "high"} for it in items}
            return out, json.dumps(out), {}, 0.0
        if stage == "l3_director":
            out = {"setting": "modern", "characters": {}, "address_matrix": {}, "glossary": {}, "speaker_map": {}, "inspect_pages": []}
            return out, json.dumps(out), {}, 0.0
        if stage == "l4_session":
            l4_prompts.append(user_txt)
            if "Translate ONLY these 4 IDs" in user_txt:
                raise OutputTruncated("length", {}, 0.001)
            if "#1 " in user_txt and "#2 " in user_txt:
                out = {"1": "Chào câu 1!", "2": "Chào câu 2!"}
            else:
                out = {"3": "Chào câu 3!", "4": "Chào câu 4!"}
            return out, json.dumps(out), {}, 0.001
        if stage == "l5_qa":
            return {"fixes": {}}, '{"fixes":{}}', {}, 0.0
        raise AssertionError(f"Unexpected stage {stage}")

    monkeypatch.setattr(client, "_call_chat_json", fake_call)
    res = client.run_chapter(items, image_loader=lambda _pi: img)
    # Exact 3 L4 calls: initial 4-ID call (truncated) -> split into two 2-ID calls (never retried identical 4-ID)
    assert len(l4_prompts) == 3
    assert "Translate ONLY these 4 IDs" in l4_prompts[0]
    assert "Translate ONLY these 2 IDs" in l4_prompts[1]
    assert "Translate ONLY these 2 IDs" in l4_prompts[2]
    assert {str(it.seq): it.vi_text for it in res.items} == {
        "1": "Chào câu 1!",
        "2": "Chào câu 2!",
        "3": "Chào câu 3!",
        "4": "Chào câu 4!",
    }


def test_l5_chunks_include_adjacent_context_and_ignore_out_of_chunk_fixes(monkeypatch):
    import app.translation.waterfall_session as ws

    monkeypatch.setattr(ws, "L5_CHUNK_SIZE", 2)
    img = np.full((120, 120, 3), 245, dtype=np.uint8)
    client = WaterfallSessionClient(_dummy_provider(), "deepseek/deepseek-v4.1-flash-1017", "key", workers=1)

    items = [
        WaterfallItem(seq=i, page_index=0, obj_id=f"o{i}", region={"x1": 10, "y1": 10, "x2": 90, "y2": 40}, sig="0")
        for i in range(1, 5)
    ]

    l5_user_prompts: list[str] = []

    def fake_call(messages, **kwargs):
        stage = kwargs.get("stage_tag")
        user_txt = messages[-1]["content"] if isinstance(messages[-1]["content"], str) else messages[-1]["content"][0]["text"]
        if stage == "l1_ocr":
            out = {str(it.seq): {"t": f"What the hell {it.seq}?", "k": "speech"} for it in items}
            return out, json.dumps(out), {}, 0.0
        if stage == "l2_grounding":
            out = {str(it.seq): {"spk": "A", "to": "B", "conf": "high"} for it in items}
            return out, json.dumps(out), {}, 0.0
        if stage == "l3_director":
            out = {"setting": "modern", "characters": {}, "address_matrix": {}, "glossary": {}, "speaker_map": {}, "inspect_pages": []}
            return out, json.dumps(out), {}, 0.0
        if stage == "l4_session":
            out = {str(it.seq): f"What the hell {it.seq}?" for it in items}
            return out, json.dumps(out), {}, 0.0
        if stage == "l5_qa":
            l5_user_prompts.append(user_txt)
            # Chunk 1 covers #1,#2; chunk 2 covers #3,#4. Emit a rogue fix targeting #2 during chunk 2!
            if "chunk 1" in user_txt:
                out = {"fixes": {}}
            else:
                out = {
                    "fixes": {
                        "2": {"vi": "Cái quái gì thế?", "reason": "Dịch sót tiếng Anh"},
                        "3": {"vi": "Cái quái gì vậy 3?", "reason": "Dịch sót tiếng Anh"},
                    }
                }
            return out, json.dumps(out), {}, 0.0
        raise AssertionError(f"Unexpected stage {stage}")

    monkeypatch.setattr(client, "_call_chat_json", fake_call)
    res = client.run_chapter(items, image_loader=lambda _pi: img)
    assert len(l5_user_prompts) == 2
    assert "CONTEXT_AFTER" in l5_user_prompts[0] and "#3 [" in l5_user_prompts[0]
    assert "CONTEXT_BEFORE" in l5_user_prompts[1] and "#1 [" in l5_user_prompts[1] and "#2 [" in l5_user_prompts[1]
    # Out-of-chunk fix on #2 emitted inside chunk 2 must be filtered out; in-chunk fix on #3 applies
    assert list(res.applied_fixes.keys()) == ["3"]


def test_l1_bubble_ocr_fallback_prevents_fragment_skip():
    from app.translation.waterfall_session import WaterfallItem, _recover_bubble_l1_fallback

    item = WaterfallItem(
        seq=1,
        page_index=0,
        obj_id="b1",
        region={"x1": 0, "y1": 0, "x2": 100, "y2": 80},
        sig="s1",
        verified_balloon=True,
        container_hint="bubble",
        ocr_text="APPARENTLY THEY HEAR EVERYTHING",
    )
    text, kind = _recover_bubble_l1_fallback(item, "", "skip")
    assert text == "APPARENTLY THEY HEAR EVERYTHING"
    assert kind == "speech"


def test_waterfall_checkpoint_stays_fresh_when_run_inferred_setting(monkeypatch):
    """REPORT(6) #1: inferred manifest['setting'] from run 1 must not invalidate its own checkpoint."""
    import numpy as np
    from app.translation.waterfall_session import WaterfallItem, WaterfallSessionClient

    img = np.full((120, 200, 3), 255, dtype=np.uint8)
    items = [
        WaterfallItem(
            seq=1,
            page_index=0,
            obj_id="t1",
            region={"x1": 10, "y1": 10, "x2": 180, "y2": 80},
            sig="sig1",
            verified_balloon=True,
            container_hint="bubble",
            ocr_text="Hello there",
        )
    ]
    client = WaterfallSessionClient(provider=_dummy_provider(), model="test-model", api_key="k", target_lang="vi")
    calls = []

    def fake_call(messages, **kwargs):
        stage = kwargs.get("stage_tag") or ""
        calls.append(stage)
        if stage == "l1_ocr":
            out = {"1": {"t": "Hello there", "k": "speech"}}
            return out, json.dumps(out), {}, 0.0
        if stage == "l2_grounding":
            out = {"1": {"spk": "A", "to": "B", "tone": "casual", "cue": "talk", "conf": "high"}}
            return out, json.dumps(out), {}, 0.0
        if stage == "l3_director":
            out = {"setting": "fantasy", "characters": {}, "address_matrix": {}, "glossary": {}, "speaker_map": {"1": "A"}, "inspect_pages": []}
            return out, json.dumps(out), {}, 0.0
        if stage == "l4_session":
            out = {"1": "Chào đằng đó!"}
            return out, json.dumps(out), {}, 0.0
        if stage == "l5_qa":
            out = {"fixes": {}}
            return out, json.dumps(out), {}, 0.0
        raise AssertionError(stage)

    saved_states = []
    client.checkpoint_save_cb = lambda st: saved_states.append(json.loads(json.dumps(st)))
    monkeypatch.setattr(client, "_call_chat_json", fake_call)

    res1 = client.run_chapter(items, image_loader=lambda _pi: img, existing_setting=None)
    assert res1.setting == "fantasy"
    assert len(calls) >= 4
    ckpt_state = saved_states[-1]
    assert ckpt_state["input_setting"] is None
    assert ckpt_state["emitted_setting"] == "fantasy"

    # Resume with manifest["setting"] == "fantasy" written by run 1 -> 0 LLM calls replayed!
    calls.clear()
    res2 = client.run_chapter(items, image_loader=lambda _pi: img, existing_setting="fantasy", checkpoint_state=ckpt_state)
    assert calls == []
    assert res2.items[0].vi_text == "Chào đằng đó!"

    # Explicit different setting invalidates cleanly
    calls.clear()
    res3 = client.run_chapter(items, image_loader=lambda _pi: img, existing_setting="historical", checkpoint_state=ckpt_state)
    assert len(calls) >= 4
    assert res3.setting == "fantasy"


def test_waterfall_verbatim_fast_path_skips_l4_and_l5_for_numbers_and_urls(monkeypatch):
    import numpy as np
    from app.translation.waterfall_session import (
        WaterfallItem,
        WaterfallSessionClient,
        is_verbatim_non_translatable,
    )

    assert is_verbatim_non_translatable("12") is True
    assert is_verbatim_non_translatable("100%") is True
    assert is_verbatim_non_translatable("https://discord.gg/abc") is True
    assert is_verbatim_non_translatable("discord.gg/xyz") is True
    assert is_verbatim_non_translatable("3 ngày nữa") is False
    assert is_verbatim_non_translatable("...") is False
    assert is_verbatim_non_translatable("Join https://a.com now") is False

    img = np.full((120, 200, 3), 255, dtype=np.uint8)
    items = [
        WaterfallItem(seq=1, page_index=0, obj_id="n1", region={"x1": 10, "y1": 10, "x2": 40, "y2": 40}, sig="s1", verified_balloon=True, container_hint="bubble", ocr_text="12"),
        WaterfallItem(seq=2, page_index=0, obj_id="u1", region={"x1": 10, "y1": 50, "x2": 180, "y2": 80}, sig="s2", verified_balloon=False, container_hint="box", ocr_text="https://discord.gg/abc"),
        WaterfallItem(seq=3, page_index=0, obj_id="d1", region={"x1": 10, "y1": 90, "x2": 180, "y2": 115}, sig="s3", verified_balloon=True, container_hint="bubble", ocr_text="Hello!"),
    ]
    client = WaterfallSessionClient(provider=_dummy_provider(), model="test-model", api_key="k", target_lang="vi")
    l4_prompts = []
    l5_prompts = []

    def fake_call(messages, **kwargs):
        stage = kwargs.get("stage_tag") or ""
        if stage == "l1_ocr":
            out = {
                "1": {"t": "12", "k": "speech"},
                "2": {"t": "https://discord.gg/abc", "k": "narration"},
                "3": {"t": "Hello!", "k": "speech"},
            }
            return out, json.dumps(out), {}, 0.0
        if stage == "l2_grounding":
            out = {
                "1": {"spk": "?", "to": "?", "tone": "", "cue": "", "conf": "high"},
                "2": {"spk": "?", "to": "?", "tone": "", "cue": "", "conf": "high"},
                "3": {"spk": "A", "to": "B", "tone": "casual", "cue": "hi", "conf": "high"},
            }
            return out, json.dumps(out), {}, 0.0
        if stage == "l3_director":
            out = {"setting": "modern", "characters": {}, "address_matrix": {}, "glossary": {}, "speaker_map": {"3": "A"}, "inspect_pages": []}
            return out, json.dumps(out), {}, 0.0
        if stage == "l4_session":
            l4_prompts.append(messages[-1]["content"])
            out = {"3": "Xin chào!"}
            return out, json.dumps(out), {}, 0.0
        if stage == "l5_qa":
            l5_prompts.append(messages[-1]["content"])
            out = {"fixes": {}}
            return out, json.dumps(out), {}, 0.0
        raise AssertionError(stage)

    monkeypatch.setattr(client, "_call_chat_json", fake_call)
    res = client.run_chapter(items, image_loader=lambda _pi: img)
    assert len(l4_prompts) == 1
    assert "#1 " not in l4_prompts[0] and "#2 " not in l4_prompts[0]
    assert "#3 " in l4_prompts[0]
    # Clean single line -> 5a pre-filter skips L5 LLM call cleanly (0 tokens)
    assert l5_prompts == []
    assert [it.vi_text for it in res.items] == ["12", "https://discord.gg/abc", "Xin chào!"]


def test_waterfall_normalized_address_lookup_2a_skip_and_5a_prefilter(monkeypatch):
    import numpy as np
    from app.translation.waterfall_session import (
        WaterfallItem,
        WaterfallSessionClient,
        needs_l5_qa_review,
        normalize_speaker_pair,
    )

    assert normalize_speaker_pair("  Maid  →   Butler ") == "maid -> butler"
    assert normalize_speaker_pair("Hero->Villain") == "hero -> villain"

    clean_it = WaterfallItem(seq=1, page_index=0, obj_id="x1", region={"x1": 0, "y1": 0, "x2": 10, "y2": 10}, sig="s", raw_text="Hello", kind="speech")
    clean_it.vi_before_qa = "Xin chào"
    assert needs_l5_qa_review(clean_it, glossary={"sword": "kiếm"}, address_pair="tôi - ngài") is False

    ui_bad = WaterfallItem(seq=2, page_index=0, obj_id="x2", region={"x1": 0, "y1": 0, "x2": 10, "y2": 10}, sig="s", raw_text="HP FULL", kind="ui")
    ui_bad.vi_before_qa = "Tôi đầy máu"
    assert needs_l5_qa_review(ui_bad) is True

    gloss_bad = WaterfallItem(seq=3, page_index=0, obj_id="x3", region={"x1": 0, "y1": 0, "x2": 10, "y2": 10}, sig="s", raw_text="Draw the Sword!", kind="speech")
    gloss_bad.vi_before_qa = "Rút dao ra!"
    assert needs_l5_qa_review(gloss_bad, glossary={"Sword": "Kiếm"}) is True

    img = np.full((120, 200, 3), 255, dtype=np.uint8)
    # Page 0: narration only (2a skips L2); Page 1: dialogue with normalized address_matrix lookup
    items = [
        WaterfallItem(seq=1, page_index=0, obj_id="n0", region={"x1": 10, "y1": 10, "x2": 150, "y2": 50}, sig="s0", verified_balloon=False, container_hint="box", ocr_text="Chapter 1"),
        WaterfallItem(seq=2, page_index=1, obj_id="d1", region={"x1": 10, "y1": 10, "x2": 150, "y2": 50}, sig="s1", verified_balloon=True, container_hint="bubble", ocr_text="Thank you"),
    ]
    client = WaterfallSessionClient(provider=_dummy_provider(), model="test-model", api_key="k", target_lang="vi")
    l2_prompts = []
    l4_prompts = []

    def fake_call(messages, **kwargs):
        stage = kwargs.get("stage_tag") or ""
        if stage == "l1_ocr":
            out = {"1": {"t": "Chapter 1", "k": "narration"}, "2": {"t": "Thank you", "k": "speech"}}
            return out, json.dumps(out), {}, 0.0
        if stage == "l2_grounding":
            l2_prompts.append(messages[-1]["content"][0]["text"])
            out = {"2": {"spk": "Maid", "to": "Butler", "tone": "polite", "cue": "bow", "conf": "high"}}
            return out, json.dumps(out), {}, 0.0
        if stage == "l3_director":
            out = {
                "setting": "modern",
                "characters": {},
                "address_matrix": {"Maid -> Butler": "tôi - ngài"},
                "glossary": {},
                "speaker_map": {"2": "maid->butler"},
                "inspect_pages": [],
            }
            return out, json.dumps(out), {}, 0.0
        if stage == "l4_session":
            l4_prompts.append(messages[-1]["content"])
            out = {"1": "Chương 1", "2": "Cảm ơn ngài"}
            return out, json.dumps(out), {}, 0.0
        raise AssertionError(stage)

    monkeypatch.setattr(client, "_call_chat_json", fake_call)
    res = client.run_chapter(items, image_loader=lambda _pi: img)
    assert len(l2_prompts) == 1
    assert "#1 " not in l2_prompts[0] and "#2 " in l2_prompts[0]
    assert "|maid->butler|tôi - ngài]" in l4_prompts[0]
    assert [it.vi_text for it in res.items] == ["Chương 1", "Cảm ơn ngài"]


def test_waterfall_p1_speaker_fill_p2_reader_rulebook_and_p3_adaptive_l4_reasoning(monkeypatch):
    import numpy as np
    from app.translation.waterfall_session import (
        WaterfallItem,
        WaterfallSessionClient,
        should_use_l4_reasoning,
    )

    low_items = [
        WaterfallItem(seq=1, page_index=0, obj_id="a1", region={"x1": 0, "y1": 0, "x2": 10, "y2": 10}, sig="s1", kind="speech", conf="low"),
        WaterfallItem(seq=2, page_index=0, obj_id="a2", region={"x1": 0, "y1": 0, "x2": 10, "y2": 10}, sig="s2", kind="speech", conf="low"),
    ]
    assert should_use_l4_reasoning(low_items) is True
    assert should_use_l4_reasoning([low_items[0]]) is False

    img = np.full((120, 200, 3), 255, dtype=np.uint8)
    items = [
        WaterfallItem(seq=1, page_index=0, obj_id="d1", region={"x1": 10, "y1": 10, "x2": 90, "y2": 50}, sig="s1", verified_balloon=True, container_hint="bubble", ocr_text="Hi"),
        WaterfallItem(seq=2, page_index=0, obj_id="d2", region={"x1": 10, "y1": 60, "x2": 90, "y2": 100}, sig="s2", verified_balloon=True, container_hint="bubble", ocr_text="Bye"),
    ]
    client = WaterfallSessionClient(provider=_dummy_provider(), model="test-model", api_key="k", target_lang="vi")
    seen = {}

    def fake_call(messages, **kwargs):
        stage = kwargs.get("stage_tag") or ""
        if stage == "l1_ocr":
            seen["l1_sys"] = messages[0]["content"]
            out = {"1": {"t": "Hi", "k": "speech"}, "2": {"t": "Bye", "k": "speech"}}
            return out, json.dumps(out), {}, 0.0
        if stage == "l2_grounding":
            seen["l2_sys"] = messages[0]["content"]
            out = {
                "1": {"spk": "A", "to": "B", "conf": "low"},
                "2": {"spk": "B", "to": "A", "conf": "low"},
            }
            return out, json.dumps(out), {}, 0.0
        if stage == "l3_director":
            # Partial speaker_map (omits #2) triggers l3_speaker_fill
            out = {"setting": "modern", "characters": {}, "address_matrix": {"B -> A": "em - anh"}, "glossary": {}, "speaker_map": {"1": "A -> B"}, "inspect_pages": []}
            return out, json.dumps(out), {}, 0.0
        if stage == "l3_speaker_fill":
            out = {"speaker_map": {"2": "B -> A"}}
            return out, json.dumps(out), {}, 0.0
        if stage == "l4_session":
            seen["l4_effort"] = kwargs.get("reasoning_effort")
            seen["l4_prompt"] = messages[-1]["content"]
            out = {"1": "Chào", "2": "Tạm biệt"}
            return out, json.dumps(out), {}, 0.0
        raise AssertionError(stage)

    monkeypatch.setattr(client, "_call_chat_json", fake_call)
    res = client.run_chapter(items, image_loader=lambda _pi: img)
    assert "Hán Việt" not in seen["l1_sys"]
    assert "Hán Việt" not in seen["l2_sys"]
    assert seen["l4_effort"] == "low"
    assert "|B -> A|em - anh]" in seen["l4_prompt"]
    assert res.director["speaker_map"]["2"] == "B -> A"


def test_waterfall_preserves_title_without_sending_to_l4_or_l5(monkeypatch):
    import numpy as np
    from app.translation.waterfall_session import WaterfallItem, WaterfallSessionClient

    img = np.full((120, 200, 3), 255, dtype=np.uint8)
    items = [
        WaterfallItem(seq=1, page_index=0, obj_id="t0", region={"x1": 10, "y1": 10, "x2": 180, "y2": 50}, sig="s0", verified_balloon=False, container_hint="box", ocr_text="Chapter 1: Dawn"),
        WaterfallItem(seq=2, page_index=0, obj_id="d1", region={"x1": 10, "y1": 60, "x2": 180, "y2": 100}, sig="s1", verified_balloon=True, container_hint="bubble", ocr_text="Go!"),
    ]
    client = WaterfallSessionClient(provider=_dummy_provider(), model="test-model", api_key="k", target_lang="vi")
    l4_prompts = []

    def fake_call(messages, **kwargs):
        stage = kwargs.get("stage_tag") or ""
        if stage == "l1_ocr":
            out = {"1": {"t": "Chapter 1: Dawn", "k": "title"}, "2": {"t": "Go!", "k": "speech"}}
            return out, json.dumps(out), {}, 0.0
        if stage == "l2_grounding":
            out = {"2": {"spk": "A", "to": "B", "conf": "high"}}
            return out, json.dumps(out), {}, 0.0
        if stage == "l3_director":
            out = {"setting": "modern", "characters": {}, "address_matrix": {}, "glossary": {}, "speaker_map": {"2": "A -> B"}, "inspect_pages": []}
            return out, json.dumps(out), {}, 0.0
        if stage == "l4_session":
            l4_prompts.append(messages[-1]["content"])
            out = {"2": "Đi thôi!"}
            return out, json.dumps(out), {}, 0.0
        raise AssertionError(stage)

    monkeypatch.setattr(client, "_call_chat_json", fake_call)
    res = client.run_chapter(items, image_loader=lambda _pi: img)
    assert "#1 " not in l4_prompts[0] and "#2 " in l4_prompts[0]
    assert res.items[0].kind == "title" and res.items[0].vi_text == ""
    assert res.items[1].vi_text == "Đi thôi!"
    # Title/SFX items are verbatim by design, never "missing" from L4.
    assert not any("L4 missing" in e for e in res.errors)
    assert res.errors == []


def test_direction_a_char_budget_sent_to_l4_and_it3_blocks_fragment_loss(monkeypatch):
    import numpy as np
    from app.manifest_utils import page_finish_blockers
    from app.translation.waterfall_session import (
        WaterfallSessionClient,
        compute_layout_char_budget,
        dedup_chapter_items,
    )

    pages = [
        {
            "original": "p0.png",
            "width": 400,
            "height": 400,
            "text_objects": [
                {
                    "id": "narrow_1",
                    "region": {"x1": 20, "y1": 20, "x2": 100, "y2": 80},
                    "container": "bubble",
                    "verified_balloon": True,
                    "source_cap_px": 18,
                    "ocr_text": "Wait!",
                }
            ],
        }
    ]
    items, _, _ = dedup_chapter_items(pages, [0])
    assert len(items) == 1
    expected_budget = compute_layout_char_budget(
        {"x1": 20, "y1": 20, "x2": 100, "y2": 80},
        source_cap_px=18,
        container_hint="bubble",
    )
    assert expected_budget is not None and 6 <= expected_budget <= 40
    assert items[0].char_budget == expected_budget

    img = np.full((120, 200, 3), 255, dtype=np.uint8)
    client = WaterfallSessionClient(provider=_dummy_provider(), model="test-model", api_key="k", target_lang="vi")
    l4_prompts: list[str] = []

    def fake_call(messages, **kwargs):
        stage = kwargs.get("stage_tag") or ""
        if stage == "l1_ocr":
            out = {"1": {"t": "Wait!", "k": "speech"}}
            return out, json.dumps(out), {}, 0.0
        if stage == "l2_grounding":
            out = {"1": {"spk": "A", "to": "B", "conf": "high"}}
            return out, json.dumps(out), {}, 0.0
        if stage == "l3_director":
            out = {"setting": "modern", "characters": {}, "address_matrix": {}, "glossary": {}, "speaker_map": {"1": "A -> B"}, "inspect_pages": []}
            return out, json.dumps(out), {}, 0.0
        if stage == "l4_session":
            l4_prompts.append(messages[-1]["content"])
            out = {"1": "Chờ chút!"}
            return out, json.dumps(out), {}, 0.0
        raise AssertionError(stage)

    monkeypatch.setattr(client, "_call_chat_json", fake_call)
    client.run_chapter(items, image_loader=lambda _pi: img)
    assert f"max~{expected_budget}]" in l4_prompts[0]

    # I-T3+: misclassified non-bubble fragment/narration with source ink/text & empty translation must block finish.
    blockers = page_finish_blockers(
        {
            "text_objects": [
                {"id": "frag1", "container": "box", "vision_kind": "fragment", "ocr_text": "Hey", "translation": ""},
                {"id": "nar1", "container": "box", "vision_kind": "narration", "source_cap_px": 16, "translation": ""},
                {"id": "sfx1", "container": "free", "vision_kind": "sfx", "editorial_disposition": "preserve", "translation": ""},
            ]
        },
        0,
    )
    blocked_ids = {b["object_id"] for b in blockers if b["kind"] == "dialogue_missing_translation"}
    assert blocked_ids == {"frag1", "nar1"}















def test_waterfall_l1_process_death_resume(monkeypatch):
    """Server death mid-L1: finished batches stay checkpointed and resume skips them."""
    import copy as _copy

    import numpy as np
    from app.translation.waterfall_session import (
        L1_GRID_BATCH_SIZE,
        WaterfallItem,
        WaterfallSessionClient,
    )

    img = np.full((160, 200, 3), 255, dtype=np.uint8)
    total = L1_GRID_BATCH_SIZE + 3  # 2 L1 batches
    items = [
        WaterfallItem(
            seq=i + 1, page_index=0, obj_id=f"t{i + 1}",
            region={"x1": 10, "y1": 10 + i * 12, "x2": 180, "y2": 20 + i * 12},
            sig=f"sig{i + 1}", verified_balloon=True, container_hint="bubble",
            ocr_text=f"Line {i + 1}",
        )
        for i in range(total)
    ]

    def make_fake(die_on_l1_call: int | None, counter: dict):
        def fake_call(messages, **kwargs):
            stage = kwargs.get("stage_tag") or ""
            counter[stage] = counter.get(stage, 0) + 1
            if stage == "l1_ocr":
                if die_on_l1_call is not None and counter[stage] == die_on_l1_call:
                    raise KeyboardInterrupt("simulated VM death")
                text = messages[1]["content"][0]["text"]
                ids = [int(x) for x in text.rsplit(":", 1)[1].replace(",", " ").split()]
                out = {str(i): {"t": f"Line {i}", "k": "speech"} for i in ids}
                return out, json.dumps(out), {}, 0.0
            if stage == "l2_grounding":
                out = {str(i): {"spk": "A", "to": "B", "tone": "casual", "cue": "talk", "conf": "high"} for i in range(1, total + 1)}
                return out, json.dumps(out), {}, 0.0
            if stage == "l3_director":
                out = {"setting": "fantasy", "characters": {}, "address_matrix": {}, "glossary": {}, "speaker_map": {}, "inspect_pages": []}
                return out, json.dumps(out), {}, 0.0
            if stage == "l4_session":
                out = {str(i): f"V{i}" for i in range(1, total + 1)}
                return out, json.dumps(out), {}, 0.0
            if stage == "l5_qa":
                return {"fixes": {}}, "{}", {}, 0.0
            raise AssertionError(stage)
        return fake_call

    saved_states: list[dict] = []
    c1 = WaterfallSessionClient(provider=_dummy_provider(), model="test-model", api_key="k", target_lang="vi", workers=1)
    c1.checkpoint_save_cb = lambda st: saved_states.append(_copy.deepcopy(st))
    counter1: dict = {}
    monkeypatch.setattr(c1, "_call_chat_json", make_fake(die_on_l1_call=2, counter=counter1))
    with pytest.raises(KeyboardInterrupt):
        c1.run_chapter(items, image_loader=lambda _pi: img, existing_setting=None)

    assert saved_states, "no checkpoint saved before death"
    assert len(saved_states[-1]["l1"]) == L1_GRID_BATCH_SIZE

    c2 = WaterfallSessionClient(provider=_dummy_provider(), model="test-model", api_key="k", target_lang="vi", workers=1)
    counter2: dict = {}
    monkeypatch.setattr(c2, "_call_chat_json", make_fake(die_on_l1_call=None, counter=counter2))
    res2 = c2.run_chapter(items, image_loader=lambda _pi: img, existing_setting=None, checkpoint_state=saved_states[-1])
    assert counter2.get("l1_ocr") == 1  # only the unfinished batch is re-read
    assert all(it.vi_text == f"V{it.seq}" for it in res2.items if it.kind == "speech")


def test_dedup_stable_across_source_missing_marking():
    """Dedup output must not drift after run 1 marks duplicates source_missing.

    The kept sibling's verified_balloon flag (donated by the dropped
    duplicate) feeds the checkpoint fingerprint; losing the donation on
    resume would discard the checkpoint.
    """
    import copy as _copy

    from app.translation.waterfall_session import compute_content_fingerprint, dedup_chapter_items

    def obj(oid, x1, y1, x2, y2, vb):
        return {
            "id": oid,
            "region": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "verified_balloon": vb,
            "container": "bubble" if vb else "box",
            "ocr_text": "Hello",
        }

    pages = [{
        "original": "sliced/000_page.png",
        "height": 400,
        "text_objects": [
            obj("keep", 10, 10, 110, 60, False),
            obj("dup", 15, 12, 108, 58, True),  # >=70% covered by keep, donates vb
            obj("solo", 10, 200, 110, 250, True),
        ],
    }]

    items1, dropped1, _ = dedup_chapter_items(_copy.deepcopy(pages), [0])
    assert dropped1[0] == ["dup"]
    assert [it.obj_id for it in items1] == ["keep", "solo"]
    assert items1[0].verified_balloon is True

    # Simulate chapter_flow marking from run 1, then dedup again (resume).
    pages2 = _copy.deepcopy(pages)
    for o in pages2[0]["text_objects"]:
        if o["id"] == "dup":
            o["source_missing"] = True
            o["editorial_disposition"] = "duplicate"
    items2, dropped2, _ = dedup_chapter_items(pages2, [0])
    assert [it.obj_id for it in items2] == ["keep", "solo"]
    assert items2[0].verified_balloon is True
    assert [(it.seq, it.obj_id, it.sig, it.verified_balloon) for it in items2] == [
        (it.seq, it.obj_id, it.sig, it.verified_balloon) for it in items1
    ]
    fp1 = compute_content_fingerprint(items=items1, provider_id="p", model="m", target_lang="vi")
    fp2 = compute_content_fingerprint(items=items2, provider_id="p", model="m", target_lang="vi")
    assert fp1 == fp2


def test_sfx_kind_maps_to_sfx_typography_role():
    # Regression: "sfx" had no entry in KIND_TO_TYPOGRAPHY_ROLE, so the
    # .get(kind, "dialogue") fallback gave sfx objects the dialogue role.
    from app.translation.waterfall_session import KIND_TO_TYPOGRAPHY_ROLE

    assert KIND_TO_TYPOGRAPHY_ROLE["sfx"] == "sfx"
    assert KIND_TO_TYPOGRAPHY_ROLE.get("sfx", "dialogue") == "sfx"


def test_sfx_kind_assignment_sets_sfx_typography_role(monkeypatch, tmp_path):
    import app.config as config
    import app.manifest_utils as mu
    import app.series_memory as sm

    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    (raw_dir / "ch1").mkdir(parents=True)
    (proc_dir / "ch1").mkdir(parents=True)

    import cv2

    img = np.full((300, 300, 3), 240, dtype=np.uint8)
    orig_path = raw_dir / "ch1" / "000.png"
    clean_path = proc_dir / "ch1" / "000.png"
    cv2.imwrite(str(orig_path), img)
    cv2.imwrite(str(clean_path), img)

    state_box = {"manifest": {
        "chapter_id": "ch1",
        "source_url": "https://example.com/ch1",
        "pages": [{
            "original": str(orig_path),
            "clean": str(clean_path),
            "width": 300,
            "height": 300,
            "boxes": [],
            "text_objects": [{
                "id": "sfx1",
                "region": {"x1": 20, "y1": 20, "x2": 180, "y2": 90},
                "verified_balloon": True,
                "container": "bubble",
                "translation": "",
            }],
        }],
    }}

    monkeypatch.setattr(config, "RAW_DIR", raw_dir)
    monkeypatch.setattr(config, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(mu, "load_manifest_raw", lambda _cid: json.loads(json.dumps(state_box["manifest"])))
    monkeypatch.setattr(mu, "save_manifest_raw", lambda _cid, data: state_box.__setitem__("manifest", json.loads(json.dumps(data))))
    monkeypatch.setattr(sm, "load", lambda _k: {"notes": "", "characters": [], "names": [], "terms": [], "address": [], "chapters": [], "manual_keys": []})

    def fake_run_chapter(self, items, **kwargs):
        from app.translation.waterfall_session import WaterfallResult

        items[0].raw_text = "BANG!"
        items[0].kind = "sfx"
        items[0].vi_text = ""
        return WaterfallResult(
            setting="modern",
            director={"setting": "modern", "characters": {}, "address_matrix": {}, "glossary": {}, "speaker_map": {}},
            peek_pages=[],
            items=items,
            applied_fixes={},
            dropped_by_page={},
            stage_stats={},
            prompt_cache={},
            errors=[],
        )

    from app.translation.reader_first import ReaderFirstClient

    monkeypatch.setattr(ReaderFirstClient, "run_chapter", fake_run_chapter)

    class _DummyRunner(ChapterFlowMixin):
        def __init__(self):
            self.provider = _dummy_provider()
            self.api_key = "k"
            self.settings = SimpleNamespace(
                execution_mode="waterfall",
                url="https://example.com/ch1",
                model=self.provider.default_qc_model,
                target_lang="vi",
                budget_usd=0.30,
                workers=2,
                story_notes="",
            )
            self.job = SimpleNamespace(
                chapter_id="ch1",
                cancel_requested=False,
                cost_usd=0.0,
                request_ledger=RequestLedger(),
            )
            self.report = {"translate_errors": []}
            self._series = None
            self._memory = None

        def _manifest(self):
            return json.loads(json.dumps(state_box["manifest"]))

        def _active_pages(self):
            return [0]

        def _prepare_balloons_and_bounds(self, _indices):
            pass

        async def _create_seam_mirrors(self):
            pass

        async def _sync_seams(self):
            pass

        def _progress(self, done, total, detail=None, stage=None):
            pass

    asyncio.run(_DummyRunner().chapter_waterfall_translate())

    committed = state_box["manifest"]["pages"][0]["text_objects"][0]
    assert committed["typography_role"] == "sfx"
    assert committed["vision_kind"] == "sfx"


# ------------------------- cache fixes 2026-12-21 (chunk 2)

def _fake_l1_l2_l3_l4(n, kinds_by_seq, conf_by_seq, l4_calls, *,
                      snapshot_l4=None):
    def fake_call(messages, **kwargs):
        stage = kwargs.get("stage_tag") or ""
        if stage == "l1_ocr":
            out = {
                str(i): {"t": f"Source {i}", "k": kinds_by_seq.get(i, "speech")}
                for i in range(1, n + 1)
            }
            return out, json.dumps(out), {}, 0.0
        if stage == "l2_grounding":
            out = {
                str(i): {
                    "spk": "A", "to": "B", "conf": conf_by_seq.get(i, "high"),
                }
                for i in range(1, n + 1)
            }
            return out, json.dumps(out), {}, 0.0
        if stage == "l3_director":
            out = {
                "setting": "modern", "characters": {}, "address_matrix": {},
                "glossary": {},
                "speaker_map": {str(i): "A -> B" for i in range(1, n + 1)},
                "inspect_pages": [],
            }
            return out, json.dumps(out), {}, 0.0
        if stage == "l4_session":
            prompt = messages[-1]["content"]
            import re
            ids = re.findall(r"#(\d+)", prompt)
            l4_calls.append({
                "effort": kwargs.get("reasoning_effort"),
                "messages": [json.loads(json.dumps(m)) for m in messages] if snapshot_l4 else None,
            })
            out = {i: f"Bản dịch {i}" for i in ids}
            return out, json.dumps(out), {}, 0.0
        if stage == "l5_qa":
            return {"fixes": {}}, json.dumps({"fixes": {}}), {}, 0.0
        raise AssertionError(stage)
    return fake_call


def _l4_test_items(n):
    return [
        WaterfallItem(
            seq=i, page_index=0, obj_id=f"o{i}",
            region={"x1": 10, "y1": 10 + i, "x2": 90, "y2": 50 + i},
            sig=f"s{i}", verified_balloon=True, container_hint="bubble",
            ocr_text=f"Text {i}",
        )
        for i in range(1, n + 1)
    ]


def test_l4_reasoning_effort_fixed_across_mixed_chunks(monkeypatch):
    import app.translation.waterfall_session as ws

    monkeypatch.setattr(ws, "L4_TURN_SIZE", 4)
    kinds = {1: "speech", 2: "speech", 3: "narration", 4: "narration",
             5: "narration", 6: "narration", 7: "narration", 8: "narration"}
    conf = {1: "low", 2: "low", 3: "high", 4: "high",
            5: "high", 6: "high", 7: "high", 8: "high"}
    l4_calls: list[dict] = []
    img = np.full((120, 200, 3), 255, dtype=np.uint8)
    client = WaterfallSessionClient(provider=_dummy_provider(), model="test-model",
                                    api_key="k", target_lang="vi")
    monkeypatch.setattr(
        client, "_call_chat_json",
        _fake_l1_l2_l3_l4(8, kinds, conf, l4_calls),
    )
    res = client.run_chapter(_l4_test_items(8), image_loader=lambda _pi: img)
    assert len(l4_calls) == 2, l4_calls
    assert {c["effort"] for c in l4_calls} == {"low"}, l4_calls
    assert res.errors == []


def test_l4_compaction_threshold_and_cold_start(monkeypatch):
    import app.translation.waterfall_session as ws

    assert ws.L4_COMPACT_AFTER_TURNS == 40
    monkeypatch.setattr(ws, "L4_COMPACT_AFTER_TURNS", 2)
    monkeypatch.setattr(ws, "L4_COMPACT_KEEP_TAIL_TURNS", 1)
    monkeypatch.setattr(ws, "L4_TURN_SIZE", 2)
    l4_calls: list[dict] = []
    img = np.full((120, 200, 3), 255, dtype=np.uint8)
    client = WaterfallSessionClient(provider=_dummy_provider(), model="test-model",
                                    api_key="k", target_lang="vi")
    kinds = {i: "speech" for i in range(1, 7)}
    conf = {i: "high" for i in range(1, 7)}
    monkeypatch.setattr(
        client, "_call_chat_json",
        _fake_l1_l2_l3_l4(6, kinds, conf, l4_calls, snapshot_l4=True),
    )
    res = client.run_chapter(_l4_test_items(6), image_loader=lambda _pi: img)
    assert len(l4_calls) == 3
    lens = [len(c["messages"]) for c in l4_calls]
    assert lens == [4, 6, 6], lens
    anchor = l4_calls[0]["messages"][:3]
    assert l4_calls[2]["messages"][:3] == anchor
    assert res.stage_stats["l4_session"]["cold_starts"] == 1
