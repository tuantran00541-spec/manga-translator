from app.translation.request_ledger import CHAPTER_REQUEST_LIMIT
from app.translation.request_ledger import RequestLedger, RequestLimitReached, request_lane
import pytest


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
    assert ledger.known_cost() + ledger._reserved_unknown + ledger._reserved_estimated == .08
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


def test_recovery_requests_pool_is_isolated_when_configured():
    ledger = RequestLedger()
    ledger.configure_chapter(
        budget_usd=0.30,
        tracks_cost=False,
        cancel_check=lambda: False,
        total_requests=2,
        recovery_requests=3,
    )
    for _ in range(2):
        with ledger.admission("translation"):
            pass
    assert not ledger.can_send("primary")
    assert ledger.can_send("recovery")
    with request_lane("recovery"):
        for _ in range(3):
            with ledger.admission("ai_mode:postprocess"):
                pass
    assert not ledger.can_send("recovery")
    summary = ledger.snapshot()
    assert summary["lane_requests"] == {"primary": 2, "recovery": 3}
    assert summary["remaining_requests"] == 0
    assert summary["remaining_recovery_requests"] == 0


def test_budget_exceeded_warns_without_blocking_when_enforce_budget_false():
    ledger = RequestLedger()
    ledger.configure_chapter(
        budget_usd=0.01,
        tracks_cost=True,
        cancel_check=lambda: False,
        provider_id="minirouter",
        model="deepseek/deepseek-chat",
        total_requests=5,
        enforce_budget=False,
    )
    assert ledger.can_send("primary")
    with ledger.admission("translation"):
        ledger.record(
            caller="translation",
            provider_id="minirouter",
            model="deepseek/deepseek-chat",
            attempt=1,
            elapsed_ms=10,
            response={"usage": {"prompt_tokens": 100, "completion_tokens": 50}, "cost_usd": 0.05},
        )
    assert ledger.can_send("primary")
    summary = ledger.snapshot()
    assert summary["budget_exceeded"] is False
    assert summary["admitted_requests"] == 1







def test_title_art_predicate_readable_titles_are_not_art():
    """B3a (night dig 4B): readable chapter titles must not auto-preserve.

    Only glyph/logo evidence (single CJK glyph, no readable tokens)
    keeps art-preserve; the sfx predicate is unchanged.
    """
    from app.ai_mode.chapter_flow import _looks_like_art_text

    # Readable titles: reader-facing content, never vacuous art.
    assert not _looks_like_art_text("Episode 1", "title")
    assert not _looks_like_art_text("Chapter 12", "title")
    assert not _looks_like_art_text("CHEONMA", "title")
    assert not _looks_like_art_text("RETURN OF THE BLOSSOMING BLADE", "title")
    assert not _looks_like_art_text("천마", "title")  # CJK word, not a glyph
    # Glyph/logo evidence keeps preserve.
    assert _looks_like_art_text("魔", "title")  # single-glyph seal/logo
    assert _looks_like_art_text("", "title")
    assert _looks_like_art_text("✧ 4", "title")  # logo garble, no readable tokens
    # SFX-as-art boundary unchanged.
    assert _looks_like_art_text("SHAAA", "sfx")
    assert _looks_like_art_text("HUFF HUFF", "sfx")
    assert not _looks_like_art_text("We have to leave now", "sfx")


def test_i_t3_title_untranslated_marker_blocks_until_dispositioned():
    """Finish gate sees the B3a marker as title_policy_pending (not
    missing dialogue); a reviewed preserve disposition (human call) or
    an actual translation clears it."""
    from app.manifest_utils import page_finish_blockers

    base = {
        "id": "t1",
        "vision_kind": "title",
        "container": "free",
        "verified_balloon": False,
        "translation": "",
        "source_read": "Episode 1",
        "title_untranslated": True,
        "needs_review": True,
    }
    page = {"text_objects": [dict(base)], "preserve_regions": [], "boxes": []}
    kinds = [b["kind"] for b in page_finish_blockers(page, 0)]
    assert "title_policy_pending" in kinds

    human_preserve = dict(base, editorial_disposition="preserve",
                          editorial_reviewed=True)
    page = {"text_objects": [human_preserve], "preserve_regions": [], "boxes": []}
    kinds = [b["kind"] for b in page_finish_blockers(page, 0)]
    assert "title_policy_pending" not in kinds

    translated = dict(base, translation="Tập 1")
    page = {"text_objects": [translated], "preserve_regions": [], "boxes": []}
    kinds = [b["kind"] for b in page_finish_blockers(page, 0)]
    assert "title_policy_pending" not in kinds


