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
    dedup_chapter_items,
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


