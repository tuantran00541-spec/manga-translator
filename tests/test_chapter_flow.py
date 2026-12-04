from app.ai_mode.chapter_flow import plan_batches
from app.translation.request_ledger import CHAPTER_REQUEST_LIMIT
from app.translation.request_ledger import RequestLedger, RequestLimitReached, request_lane
import pytest


def test_plan_retains_empty_slices_and_order():
    assert plan_batches([(0, 6), (1, 0), (2, 7), (3, 8), (4, 0)], max_pages=3, max_boxes=16) == [[0,1,2],[3,4]]


@pytest.mark.parametrize("primary", [0, 1, 41, 89, 90])
def test_shared_chapter_pool_rolls_over_without_lane_quota(primary):
    ledger = RequestLedger()
    ledger.configure_chapter(budget_usd=.30, tracks_cost=False, cancel_check=lambda: False)
    with pytest.raises(RequestLimitReached, match="task_not_in_chapter_plan"):
        with ledger.admission("ai_mode:review"):
            pytest.fail("review must not send")
    for _ in range(primary):
        with ledger.admission("translation"):
            pass
    assert ledger.snapshot()["remaining_requests"] == 90 - primary
    with request_lane("recovery"):
        for _ in range(90 - primary):
            with ledger.admission("translation"):
                pass
        with pytest.raises(RequestLimitReached, match="chapter_request_limit"):
            with ledger.admission("translation"):
                pytest.fail("91st physical attempt must never send")
    assert not ledger.can_send("primary")
    assert not ledger.can_send("recovery")
    summary = ledger.snapshot()
    assert summary["lane_requests"] == {"primary": primary, "recovery": 90 - primary}
    assert summary["remaining_requests"] == 0
    assert summary["admitted_requests"] == CHAPTER_REQUEST_LIMIT == 90


def test_missing_attempt_bound_stops_paid_chapter_before_sending(monkeypatch):
    monkeypatch.delenv("MANGA_UNCERTAIN_ATTEMPT_MAX_USD_JSON", raising=False)
    ledger = RequestLedger()
    ledger.configure_chapter(budget_usd=.30,
                             tracks_cost=True, cancel_check=lambda: False,
                             provider_id="minirouter", model="test")
    with pytest.raises(RequestLimitReached, match="missing_attempt_cost_bound"):
        with ledger.admission("translation"):
            pytest.fail("request has no maximum charge")
    assert ledger.snapshot()["admitted_requests"] == 0
    assert not ledger.can_send()
    assert not ledger.can_send("recovery")


def test_unused_requests_are_not_required_to_be_spent():
    ledger = RequestLedger()
    ledger.configure_chapter(budget_usd=.3, tracks_cost=False, cancel_check=lambda: False)
    for _ in range(7):
        with ledger.admission("translation"):
            pass
    assert ledger.snapshot()["remaining_requests"] == 83
    assert ledger.snapshot()["admitted_requests"] == 7



def test_sealed_controller_rejects_early_scan():
    ledger = RequestLedger()
    ledger.seal_until_plan()
    with pytest.raises(RequestLimitReached):
        with ledger.admission("ai_mode:scan"):
            pytest.fail("no AI before the chapter plan")
    ledger.configure_chapter(budget_usd=.3,
                             tracks_cost=False, cancel_check=lambda: False)
    assert ledger.can_send()


def test_missed_region_must_be_covered_by_live_object():
    from app.ai_mode.chapter_flow import covers_region
    assert covers_region((10,10,20,20), {"x1": 9, "y1": 9, "x2": 21, "y2": 21})
    assert not covers_region((10,10,20,20), {"x1": 10, "y1": 10, "x2": 11, "y2": 20})
    assert not covers_region((10,10,20,20), None)


def test_glossary_terms_learn_only_from_accepted_text_and_prior_slices():
    from app.translation.context import ChapterMemory, DeferredChapterMemory
    memory = ChapterMemory(glossary={"names": [{"source": "Merlin", "target": "Mai Lâm"}]})
    deferred = DeferredChapterMemory(memory)
    data = {"translations": [{"id": "1", "source": "Sword Art and Merlin"}, {"id": "2", "source": "Other"}],
            "glossary_updates": [
                {"id": "1", "kind": "terms", "source": "Sword Art", "target": "Kiếm pháp"},
                {"id": "1", "kind": "names", "source": "Merlin", "target": "Merlin"},
                {"id": "2", "kind": "terms", "source": "Other", "target": "Khác"},
            ]}
    deferred.update(4, data, {"1": "Kiếm pháp của Merlin", "2": "Khác"}, ["1", "2"])
    deferred.commit({4: {"1"}})
    assert memory.learned_glossary() == {"names": [], "terms": [{"source":"Sword Art","target":"Kiếm pháp"}]}
    assert "terms" not in memory.snapshot_for(4, [], full=True)[0]["glossary"]
    assert memory.snapshot_for(5, [], full=True)[0]["glossary"]["terms"][0]["target"] == "Kiếm pháp"



def test_proxy_denies_second_physical_attempt_after_budget(monkeypatch):
    from app import api_proxy
    from app.translation.request_ledger import active_ledger

    class Response:
        status_code = 200
        ok = True
        headers = {"x-minirouter-cost-usd": "0.12"}
        def json(self):
            return {"usage": {"prompt_tokens": 100, "completion_tokens": 50}}
        def close(self):
            pass

    monkeypatch.setenv("MANGA_UNCERTAIN_ATTEMPT_MAX_USD_JSON", '{":test":0.12}')
    ledger = RequestLedger()
    ledger.configure_chapter(budget_usd=.30,
                             tracks_cost=True, cancel_check=lambda: False, model="test")
    sent = []
    def sender(*args, **kwargs):
        sent.append(1)
        return Response()

    token = active_ledger.set(ledger)
    try:
        args = dict(url="https://example.org/v1/chat/completions", headers={},
                    payload={"model": "test"}, caller="translation",
                    post_fn=sender, allow_local=True)
        api_proxy.proxy_post(**args)
        api_proxy.proxy_post(**args)
        with pytest.raises(RequestLimitReached, match="budget_exhausted"):
            api_proxy.proxy_post(**args)
        with request_lane("recovery"):
            with pytest.raises(RequestLimitReached):
                api_proxy.proxy_post(**args)
    finally:
        active_ledger.reset(token)
    assert len(sent) == 2
    assert ledger.snapshot()["known_cost_usd"] == .24



def test_concurrent_lanes_share_one_physical_cap():
    from concurrent.futures import ThreadPoolExecutor
    ledger = RequestLedger()
    ledger.configure_chapter(budget_usd=.30, tracks_cost=False, cancel_check=lambda: False)

    def attempt(i):
        with request_lane("primary" if i % 2 else "recovery"):
            try:
                with ledger.admission("translation"):
                    return True
            except RequestLimitReached:
                return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(attempt, range(120))) == 90
    assert ledger.snapshot()["remaining_requests"] == 0


def test_cancellation_still_blocks_unused_request_pool():
    ledger = RequestLedger()
    ledger.configure_chapter(budget_usd=.3, tracks_cost=False, cancel_check=lambda: True)
    assert ledger.stop_reason() == "cancelled"
    assert ledger.snapshot()["remaining_requests"] == 90



def test_closed_chapter_rejects_late_context_without_spending():
    ledger = RequestLedger()
    ledger.seal_until_plan()
    assert ledger.snapshot()["remaining_requests"] == 90
    ledger.configure_chapter(budget_usd=.3, tracks_cost=False, cancel_check=lambda: False)
    with ledger.admission("translation"):
        pass
    ledger.close_chapter()
    with request_lane("recovery"):
        with pytest.raises(RequestLimitReached, match="chapter_closed"):
            with ledger.admission("translation"):
                pytest.fail("late worker must not send")
    assert ledger.snapshot()["remaining_requests"] == 89


def test_recovery_prefers_unattempted_ids_and_bounds_fruitless_work():
    from app.ai_mode.chapter_flow import recovery_targets
    objects = [{"id": str(i)} for i in range(20)]
    counts = {"0": 3, "1": 2, "2": 1}
    result = recovery_targets(objects, counts, max_objects=4)
    assert result == ["3", "4", "5", "6"]
    assert recovery_targets(objects[:3], counts) == ["2", "1"]
    assert recovery_targets(objects[:1], counts) == []


def test_shared_limit_at_actual_proxy_boundary(monkeypatch):
    from app import api_proxy
    from app.translation.request_ledger import active_ledger

    class Response:
        status_code = 200
        ok = True
        headers = {"x-minirouter-cost-usd": "0.001"}
        def json(self):
            return {"usage": {"prompt_tokens": 10, "completion_tokens": 10}}
        def close(self):
            pass

    monkeypatch.setenv("MANGA_UNCERTAIN_ATTEMPT_MAX_USD_JSON", '{":test":0.001}')
    ledger = RequestLedger()
    ledger.configure_chapter(budget_usd=.30, tracks_cost=True, cancel_check=lambda: False, model="test")
    sent = []
    def sender(*args, **kwargs):
        sent.append(1)
        return Response()
    token = active_ledger.set(ledger)
    try:
        args = dict(url="https://example.org/v1/chat/completions", headers={},
                    payload={"model": "test"}, caller="translation", post_fn=sender, allow_local=True)
        for _ in range(41):
            api_proxy.proxy_post(**args)
        with request_lane("recovery"):
            for _ in range(49):
                api_proxy.proxy_post(**args)
            with pytest.raises(RequestLimitReached, match="chapter_request_limit"):
                api_proxy.proxy_post(**args)
    finally:
        active_ledger.reset(token)
    assert len(sent) == 90
    assert ledger.snapshot()["requests"] == 90
    assert ledger.snapshot()["remaining_requests"] == 0



def test_chapter_recovery_batches_later_pages_before_repeating_early_failure(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from app import series_memory, editorial_gate, manifest_utils
    from contextlib import nullcontext
    from app.ai_mode.chapter_flow import ChapterFlowMixin
    from app.routers import translation
    from app.translation.request_ledger import active_lane

    class Runner(ChapterFlowMixin):
        def __init__(self):
            self.settings = SimpleNamespace(execution_mode="chapter", url="", story_notes="",
                                            images_per_request=2, budget_usd=.30,
                                            model="test", target_lang="vi")
            self.provider = SimpleNamespace(id="minirouter", tracks_cost=False)
            self.job = SimpleNamespace(chapter_id="test", request_ledger=RequestLedger(),
                                       cancel_requested=False, cost_usd=0.)
            self.report = {"translated": 0, "unreadable": 0, "review_flags": 0, "translate_errors": []}
            self.pages = [{"text_objects": [{"id": str(i), "region": {"x1": 0, "y1": 0, "x2": 10, "y2": 10},
                                             "translation": ""}]} for i in range(4)]
            self.restored = []
            self.progress_events = []
        def _manifest(self):
            return {"pages": self.pages, "source_lang": "en"}
        def _active_pages(self):
            return list(range(4))
        def _join_stacked_lines(self, indices):
            pass
        async def _create_seam_mirrors(self):
            pass
        def _check_cancel(self):
            pass
        def _progress(self, *args):
            self.progress_events.append(dict(self.report.get("chapter_progress") or {}))
        def _record_translation_stages(self, run):
            pass
        async def _keep_art(self, index, run):
            pass
        def _untranslated(self, index, only, blank):
            return [obj for obj in self.pages[index]["text_objects"] if not obj["translation"]]
        async def _retry_untranslated(self, index, source, only, *, allow_requests):
            assert not allow_requests
            self.restored.append(index)
        async def _sync_seams(self):
            pass
        def _in_core(self, index, boxes):
            return boxes

    runner = Runner()
    monkeypatch.setattr(manifest_utils, "get_manifest_lock", lambda chapter_id: nullcontext())
    monkeypatch.setattr(manifest_utils, "load_manifest_raw", lambda chapter_id: runner._manifest())
    monkeypatch.setattr(manifest_utils, "save_manifest_raw", lambda chapter_id, manifest: None)
    monkeypatch.setattr(series_memory, "load", lambda key: series_memory.empty())
    monkeypatch.setattr(editorial_gate, "editorial_preflight", lambda *a, **kw: {"blockers": []})
    calls = []

    async def batch(reqs, **kwargs):
        lane = active_lane.get()
        calls.append((lane, [r.page_index for r in reqs]))
        with runner.job.request_ledger.admission("translation"):
            results = {}
            for req in reqs:
                index = req.page_index
                obj = runner.pages[index]["text_objects"][0]
                if lane == "recovery":
                    assert req.object_ids == [str(index)]
                    assert kwargs["discover_empty"] is False
                    assert kwargs["render_after"] is False
                    if index:
                        obj["translation"] = "Đã dịch"
                results[index] = {"translation_run": {
                    "coverage_complete": True, "translated": int(bool(obj["translation"])),
                    "missing_ids": [] if obj["translation"] else [obj["id"]],
                }}
            return results

    monkeypatch.setattr(translation, "translate_pages_batch_in_context", batch)
    asyncio.run(runner.chapter_translate())
    assert calls == [("primary", [0, 1]), ("primary", [2, 3]),
                     ("recovery", [0, 1]), ("recovery", [2, 3]),
                     ("recovery", [0]), ("recovery", [0])]
    assert runner.restored == [0]
    assert runner.report["chapter_recovery_pending"] == [1]
    assert runner.report["chapter_requests_after_primary"] == 2
    assert runner.report["chapter_requests_used"] == 6
    assert runner.report["chapter_requests_remaining"] == 84
    phases = [e["phase"] for e in runner.progress_events]
    assert phases[0] == "primary" and phases[-1] == "done"
    for key in ("recovery_coverage", "recovery_discovery", "recovery_register",
                "recovery_plan", "recovery_translate", "restore_raw", "sync_seams", "finalize"):
        assert key in phases
    assert runner.report["chapter_stop_reasons"]["primary"] is None
    assert runner.report["chapter_progress"]["elapsed_by_phase_s"]["recovery_translate"] >= 0
    assert any(e["phase"] == "recovery_translate" and e["done"] == 1 for e in runner.progress_events)



@pytest.mark.parametrize("code,status", [("overloaded",503), ("upstream_capacity_unavailable",503),
                                          ("admission_unconfirmed",502)])
def test_minirouter_confirmed_free_retry_uses_shared_pool(monkeypatch, code, status):
    from app import api_proxy
    from app.ai_providers import resolve_provider
    from app.translation.request_ledger import active_ledger
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    class Response:
        def __init__(self, status, headers, body):
            self.status_code, self.headers, self.body = status, headers, body
            self.ok = status == 200
            self.text = str(body)
        def json(self):
            return self.body
        def close(self):
            pass
    good = Response(200, {"x-minirouter-cost-usd": "0.001"}, {"usage": {"prompt_tokens": 10, "completion_tokens": 10}})
    bad = Response(status, {"Retry-After": "5", "x-minirouter-error-code": code},
                   {"error": {"code": code, "message": "provider temporarily unavailable"}})
    responses = iter([good, bad, good])
    waits = []
    monkeypatch.setattr(api_proxy.time, "sleep", waits.append)
    monkeypatch.setenv("MANGA_UNCERTAIN_ATTEMPT_MAX_USD_JSON", '{"minirouter:test":0.01}')
    ledger = RequestLedger()
    ledger.configure_chapter(budget_usd=.3, tracks_cost=True, cancel_check=lambda: False,
                             provider_id="minirouter", model="test")
    token = active_ledger.set(ledger)
    try:
        args = dict(url=provider.chat_url, headers={}, payload={"model": "test"}, provider=provider,
                    caller="translation", post_fn=lambda *a, **kw: next(responses), allow_local=True)
        api_proxy.proxy_post(**args)
        api_proxy.proxy_post(**args)
    finally:
        active_ledger.reset(token)
    s = ledger.snapshot()
    assert s["requests"] == 3 and s["remaining_requests"] == 87
    assert s["total_cost_usd"] == .002
    assert s["attempts"][1]["billing_state"] == "confirmed_free"
    assert s["attempts"][1]["provider_error_code"] == code
    assert len(waits) == 1 and waits[0] >= 5


def test_unknown_503_reservation_is_not_reported_as_settled(monkeypatch):
    monkeypatch.setenv("MANGA_UNCERTAIN_ATTEMPT_MAX_USD_JSON", '{"minirouter:test":0.08}')
    ledger = RequestLedger()
    ledger.configure_chapter(budget_usd=.1, tracks_cost=True, cancel_check=lambda: False,
                             provider_id="minirouter", model="test")
    class Response:
        status_code = 503
        headers = {}
        def json(self):
            return {"error": {"code": "upstream_response_invalid"}}
    with ledger.admission("translation"):
        ledger.record(caller="translation", provider_id="minirouter", model="test",
                      attempt=1, elapsed_ms=1, response=Response(), trusted_gateway=True)
    assert not ledger.can_send()
    assert ledger.budget_spent() == .08
    assert ledger.known_cost() == 0
    assert ledger.snapshot()["total_cost_usd"] is None
    assert ledger.snapshot()["attempts"][0]["billing_state"] == "pending_settlement"
    with pytest.raises(RequestLimitReached, match="budget_exhausted"):
        with ledger.admission("translation"):
            pytest.fail("second unresolved attempt would exceed the cap")
    assert ledger.stop_reason() == "budget_exhausted"


def test_estimated_bill_does_not_release_admission_reserve(monkeypatch):
    monkeypatch.setenv("MANGA_UNCERTAIN_ATTEMPT_MAX_USD_JSON", '{"minirouter:test":0.08}')
    monkeypatch.setenv("MANGA_MODEL_PRICES_JSON", '{"test":{"input":1,"output":1}}')
    ledger = RequestLedger()
    ledger.configure_chapter(budget_usd=.10, tracks_cost=True, cancel_check=lambda: False,
                             provider_id="minirouter", model="test")

    class Response:
        status_code = 200
        headers = {"x-minirouter-cost-usd": "not a charge"}

        def json(self):
            return {"usage": {"prompt_tokens": 200, "completion_tokens": 100}}

    with ledger.admission("translation"):
        ledger.record(caller="translation", provider_id="minirouter", model="test",
                      attempt=1, elapsed_ms=1, response=Response())
    summary = ledger.snapshot()
    assert summary["attempts"][0]["billing_state"] == "estimated"
    assert summary["known_cost_usd"] == pytest.approx(.0003)
    assert summary["budget_committed_usd"] == pytest.approx(.08)
    assert ledger.stop_reason() == "budget_exhausted"


@pytest.mark.parametrize("trusted,code,status", [(True,"upstream_capacity_exceeded",503),
                          (False,"overloaded",503), (True,"overloaded",504),
                          (True,"request_timeout",504)])
def test_ambiguous_error_is_never_free(monkeypatch, trusted, code, status):
    monkeypatch.delenv("MANGA_UNCERTAIN_ATTEMPT_MAX_USD_JSON", raising=False)
    ledger = RequestLedger()
    class Response:
        status_code = status
        headers = {}
        def json(self):
            return {"error": {"code": code}}
    with ledger.admission("translation"):
        ledger.record(caller="translation", provider_id="minirouter", model="test",
                      attempt=1, elapsed_ms=1, response=Response(), trusted_gateway=trusted)
    assert ledger.snapshot()["attempts"][0]["cost_usd"] is None


def test_deferred_memory_preserves_characters_and_address_when_batch_has_intentional_blanks():
    from app.translation.context import ChapterMemory, DeferredChapterMemory

    memory = ChapterMemory()
    deferred = DeferredChapterMemory(memory)
    # Slice 1 has dialogue + intentionally blanked SFX/watermark + router-blanked duplicate.
    deferred.update(
        1,
        {"speakers": {"d1": "Thiên Ma"}, "translations": [{"id": "d1", "source": "I am here."}]},
        {"d1": "Ta ở đây.", "sfx1": "", "dup1": "ẦM!"},
        ["d1", "sfx1", "dup1"],
    )
    # Slice 2 (last slice in batch) has ONLY an SFX blank, yet carries batch-level characters & address.
    deferred.update(
        2,
        {
            "characters": [{"name": "Thiên Ma", "note": "nam, giáo chủ Ma Giáo"}],
            "address": [{"from": "Thiên Ma", "to": "chính mình", "self": "ta", "other": "-"}],
        },
        {"sfx2": ""},
        ["sfx2"],
    )
    deferred.commit({1: {"d1"}, 2: set()}, settled_blank={1: {"sfx1", "dup1"}, 2: {"sfx2"}})
    snap = memory.snapshot(settled=False)
    assert [l["text"] for l in snap["recent_lines"]] == ["Ta ở đây."]
    assert snap["characters"] == [{"name": "Thiên Ma", "note": "nam, giáo chủ Ma Giáo"}]
    assert snap["address"] == [{"from": "Thiên Ma", "to": "chính mình", "self": "ta", "other": "-"}]


def test_fewshot_and_anchor_demonstrate_speakers_address_and_pronoun_lock():
    import json
    from app.translation.prompts import system_prompt, vision_fewshot_messages, vision_recency_anchor

    for setting in ("murim", "modern"):
        sys_txt = system_prompt("Vietnamese", "vi", setting=setting)
        msgs = vision_fewshot_messages(sys_txt)
        assert len(msgs) == 2
        asst = json.loads(msgs[1]["content"])
        assert asst.get("speakers") and asst.get("characters") and asst.get("address")
        anchor = vision_recency_anchor(sys_txt)
        assert "PRONOUNS:" in anchor


def test_chapter_setting_detection_and_consistency_sweep(monkeypatch, tmp_path):
    import asyncio
    from contextlib import nullcontext
    from types import SimpleNamespace
    from app import manifest_utils
    from app.ai_mode.chapter_flow import ChapterFlowMixin
    from app.translation import contact_sheet, vision
    from app.translation.context import ChapterMemory

    raw_dir = tmp_path / "raw" / "ch_test"
    raw_dir.mkdir(parents=True)
    img0 = raw_dir / "p0.png"
    img0.write_bytes(b"fake")
    monkeypatch.setattr("app.config.RAW_DIR", tmp_path / "raw")

    manifest_state = {
        "chapter_id": "ch_test",
        "source_lang": "en",
        "pages": [
            {
                "original": str(img0),
                "text_objects": [
                    {"id": "a", "speaker": "Berik", "source_read": "Dad would be proud.", "translation": "Cha ta sẽ tự hào."},
                    {"id": "b", "speaker": "Berik", "source_read": "He was a softie.", "translation": "Hắn thật mềm lòng."},
                ],
            }
        ],
    }
    synced = []

    class _Runner(ChapterFlowMixin):
        def __init__(self):
            self.api_key = "test-key"
            self.settings = SimpleNamespace(
                execution_mode="chapter", url="", story_notes="",
                images_per_request=2, budget_usd=0.30, model="deepseek-chat", target_lang="vi",
            )
            self.provider = SimpleNamespace(
                id="deepseek", label="DeepSeek", tracks_cost=False, protocol="openai", supports_visual_qc=True,
            )
            self.job = SimpleNamespace(chapter_id="ch_test", request_ledger=RequestLedger(), cancel_requested=False)
            self.report = {"translate_errors": []}
            self._series = None

        def _manifest(self):
            return manifest_state

        async def _sync_seams(self):
            synced.append(True)

    monkeypatch.setattr(manifest_utils, "get_manifest_lock", lambda cid: nullcontext())
    monkeypatch.setattr(manifest_utils, "load_manifest_raw", lambda cid: manifest_state)
    monkeypatch.setattr(manifest_utils, "save_manifest_raw", lambda cid, m: None)
    monkeypatch.setattr(manifest_utils, "invalidate_page_render", lambda m, pi: None)

    monkeypatch.setattr(
        vision.VisionPageTranslator,
        "detect_setting",
        lambda self, paths, api_key, **kw: "western",
    )

    seen_payload = {}

    def fake_consistency(self, entries, **kw):
        seen_payload["entries"] = entries
        seen_payload["setting"] = kw.get("setting")
        seen_payload["characters"] = kw.get("characters")
        seen_payload["address"] = kw.get("address")
        return contact_sheet.ConsistencyResult(
            setting="western",
            person_names_verbatim=("Berik",),
            glossary=(),
            fixes={"0:b": "Ông ấy thật mềm lòng."},
            pronoun_map=({"character": "Cha Berik", "gender": "nam", "third_person": "ông ấy"},),
        )

    monkeypatch.setattr(contact_sheet.ContactSheetTranslator, "polish_chapter_consistency", fake_consistency)

    runner = _Runner()
    ledger = runner.job.request_ledger
    ledger.configure_chapter(budget_usd=0.30, tracks_cost=False, cancel_check=lambda: False)
    detected = asyncio.run(runner._ensure_chapter_setting([0], manifest_state["pages"], ledger))
    assert detected == "western"
    assert manifest_state["setting"] == "western"

    memory = ChapterMemory()
    memory.characters["Berik"] = "nam, chiến binh trẻ"
    memory.address[("Berik", "Cha")] = {"self": "con", "other": "cha"}
    applied = asyncio.run(runner._run_chapter_consistency_pass([0], memory, ledger, detected))
    assert applied == 1
    assert manifest_state["pages"][0]["text_objects"][1]["translation"] == "Ông ấy thật mềm lòng."
    assert seen_payload["setting"] == "western"
    assert seen_payload["entries"][0]["speaker"] == "Berik"
    assert seen_payload["address"] == [{"from": "Berik", "to": "Cha", "self": "con", "other": "cha"}]
    assert runner.report["consistency_fixes_applied"] == 1
    assert runner.report["pronoun_map"][0]["third_person"] == "ông ấy"
    assert synced == [True]

