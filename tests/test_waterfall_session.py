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

    # Watermarks & short katakana/hangul SFX outside balloons -> skip
    assert sanitize_l1_item("ASURASCANS.COM", "title", False) == ("", "skip")
    assert sanitize_l1_item("ブルル", "speech", False) == ("", "skip")
    assert sanitize_l1_item("휘이잉", "speech", False) == ("", "skip")
    # Inside verified balloon -> kept!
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
    l1_call_count = 0

    def fake_call_chat_json(self, messages, *, reasoning_effort="none", max_tokens=2048, read_timeout_s=120, stage_tag="translate", retries=2):
        nonlocal l1_call_count
        # Guardrail: NEVER send trailing assistant prefill!
        assert messages[-1]["role"] != "assistant"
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
            # Verify 768px image was actually attached to the peek_page call!
            last_content = messages[-1]["content"]
            assert isinstance(last_content, list)
            assert any(isinstance(p, dict) and p.get("type") == "image_url" for p in last_content)
            data = {"speaker_updates": {"1": "Maid -> Butler"}, "address_updates": {"Maid -> Butler": "tôi - ngài"}}
            return data, json.dumps(data, ensure_ascii=False), usage, 0.0003

        if stage_tag == "l4_session":
            # Verify peek_page image was COMPACTED OUT before L4 turns!
            for m in messages:
                assert not (isinstance(m.get("content"), list) and any(p.get("type") == "image_url" for p in m["content"]))
            data = {
                "1": "Cô không biết sao?!",  # deliberately wrong pronoun so L5 fixes it
                "2": "Vâng, thưa cô.",
                "3": "KOKI\\nSẼ BỊ XÓA BỎ",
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

    # 1. Verify L1 retry recovered balloon #2 and skipped SFX #4
    by_id = {it.obj_id: it for it in res.items}
    assert by_id["b"].raw_text == "YES, SIR."
    assert by_id["d"].kind == "skip"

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


def test_router_defaults_to_waterfall_and_preserves_legacy_modes():
    req_default = AIModeStartRequest(url="https://example.com/ch1")
    assert req_default.execution_mode == "waterfall"
    for mode in ("waterfall", "chapter", "contact_sheet", "legacy"):
        req = AIModeStartRequest(url="https://example.com/ch1", execution_mode=mode)
        assert req.execution_mode == mode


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

    monkeypatch.setattr(WaterfallSessionClient, "run_chapter", fake_run_chapter)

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

        def _join_stacked_lines(self, _indices):
            pass

        async def _create_seam_mirrors(self):
            pass

        async def _sync_seams(self):
            pass

        def _progress(self, done, total, detail=None, stage=None):
            pass

    runner = _DummyRunner()
    assert runner.chapter_first is True
    assert runner.waterfall_mode is True
    asyncio.run(runner.chapter_translate())

    committed = state_box["manifest"]["pages"][0]["text_objects"][0]
    assert committed["translation"] == "CHÀO!"
    assert committed["source_read"] == "HELLO!"
    assert committed["typography_role"] == "dialogue"
    assert committed["speaker"] == "Hero -> Friend"
    assert state_box["manifest"]["setting"] == "modern"
    assert runner.report["execution_mode"] == "waterfall"
    assert runner.report["translated"] == 1


def test_bubble_refine_trims_outside_sfx_and_expands_truncated_bubble(monkeypatch):
    import cv2

    import app.detector.bubble_refine as bubble_refine
    from app.detector.boxes import BubbleBox
    from app.detector.bubble_refine import refine_bubble_boxes

    monkeypatch.setattr(bubble_refine, "KIUYHA_F2_REFINE", True)  # F2 default off; test the gate itself

    # Build a synthetic 700x900 page with:
    # 1) Top white bubble (x=50..260, y=40..200) containing black letters + colored red SFX below (y=320..580)
    # 2) Bottom chibi-cut white bubble (x=360..640, y=560..820) with dark outline + colored top cap + 3 rows of black text
    img = np.full((900, 700, 3), (40, 60, 140), dtype=np.uint8)
    # White bubble 1
    cv2.ellipse(img, (155, 120), (105, 80), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (155, 120), (105, 80), 0, 0, 360, (10, 10, 10), 4)
    cv2.putText(img, "AND RAN", (85, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (15, 15, 15), 3)
    cv2.putText(img, "AWAY.", (95, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (15, 15, 15), 3)
    # Red SFX below in adjacent panel
    cv2.putText(img, "SFX!", (180, 460), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (20, 20, 230), 10)

    # White bubble 2 (chibi cap cuts top outline)
    cv2.ellipse(img, (500, 690), (140, 115), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (500, 690), (140, 115), 0, 0, 360, (10, 10, 10), 4)
    cv2.rectangle(img, (440, 565), (560, 610), (140, 110, 160), -1)  # colored chibi hair cutting border
    cv2.putText(img, "YOU ARE", (425, 650), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (15, 15, 15), 3)
    cv2.putText(img, "THE REASON", (405, 695), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (15, 15, 15), 3)
    cv2.putText(img, "THEY LEFT", (415, 740), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (15, 15, 15), 3)

    bloated = BubbleBox(x1=50, y1=40, x2=420, y2=540, confidence=0.8)
    truncated = BubbleBox(x1=440, y1=705, x2=560, y2=755, confidence=0.8)

    r_bloated, r_trunc = refine_bubble_boxes(img, [bloated, truncated])
    assert r_bloated.mask_source == "bubble_trim_sfx"
    assert r_bloated.y2 < 230  # trimmed cleanly above the red SFX!
    assert r_trunc.mask_source == "bubble_expand_ink"
    assert r_trunc.y1 < 640    # expanded upward to capture "YOU ARE / THE REASON"!
    assert r_trunc.x1 < 420


def test_request_ledger_parallel_admission_enforces_in_flight_budget():
    from app.translation.request_ledger import RequestLimitReached

    ledger = RequestLedger()
    ledger.configure_chapter(
        budget_usd=0.10,
        tracks_cost=True,
        cancel_check=lambda: False,
        provider_id="minirouter",
        model="deepseek/deepseek-v4.1-flash-1017",  # family bound = 0.05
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

    assert ws.PROXY_SAFE_READ_TIMEOUT_S >= 180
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


def test_jigsaw_drops_superset_bridge_box_spanning_two_bubbles():
    import cv2
    from app.detector.boxes import BubbleBox
    from app.detector.kiuyha_detector import _jigsaw_16spike_join

    # Dark stairs background with two distinct white bubbles positioned diagonally ("WELL..." + shout)
    img = np.full((600, 500, 3), 85, dtype=np.uint8)
    cv2.ellipse(img, (130, 150), (90, 60), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (130, 150), (90, 60), 0, 0, 360, (15, 15, 15), 4)
    cv2.ellipse(img, (320, 440), (140, 90), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (320, 440), (140, 90), 0, 0, 360, (15, 15, 15), 4)

    def _make_box(x1, y1, x2, y2, conf):
        m = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        m[6:-6, 6:-6] = 255
        b = BubbleBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf, mask=m)
        b.letters = m > 0
        return b

    b_well = _make_box(70, 125, 190, 175, 0.74)
    b_shout = _make_box(210, 385, 430, 495, 0.84)
    b_bridge = _make_box(60, 80, 440, 510, 0.33)

    out = _jigsaw_16spike_join([b_well, b_shout, b_bridge], cores=None, image=img)
    assert len(out) == 2
    rects = sorted((b.x1, b.y1, b.x2, b.y2) for b in out)
    assert rects[0][3] < 220  # "WELL..." stays separate
    assert rects[1][1] > 340  # shout bubble stays separate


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







