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


def test_unknown_charge_stops_paid_chapter():
    ledger = RequestLedger()
    ledger.configure_chapter(budget_usd=.30,
                             tracks_cost=True, cancel_check=lambda: False)
    with ledger.admission("translation"):
        ledger.record(caller="translation", provider_id="minirouter", model="test",
                      attempt=1, elapsed_ms=1)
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
                             tracks_cost=True, cancel_check=lambda: False)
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
        headers = {"x-minirouter-cost-usd": "0.30"}
        def json(self):
            return {"usage": {"prompt_tokens": 100, "completion_tokens": 50}}
        def close(self):
            pass

    ledger = RequestLedger()
    ledger.configure_chapter(budget_usd=.30,
                             tracks_cost=True, cancel_check=lambda: False)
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
        with pytest.raises(RequestLimitReached):
            api_proxy.proxy_post(**args)
        with request_lane("recovery"):
            with pytest.raises(RequestLimitReached):
                api_proxy.proxy_post(**args)
    finally:
        active_ledger.reset(token)
    assert len(sent) == 1
    assert ledger.snapshot()["known_cost_usd"] == .30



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
