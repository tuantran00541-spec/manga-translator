import requests

from app import api_proxy
from app.translation.request_ledger import RequestLedger, active_ledger


class Response:
    status_code = 200
    headers = {"x-minirouter-cost-usd": "0.02"}
    ok = True

    def json(self):
        return {"usage": {"prompt_tokens": 100, "completion_tokens": 30,
                          "completion_tokens_details": {"reasoning_tokens": 20},
                          "secret": "do not store"},
                "choices": [{"finish_reason": "length", "message": {"content": "do not store"}}]}

    def close(self):
        pass


def test_physical_retry_and_unknown_cost_are_observed(monkeypatch):
    ledger = RequestLedger()
    calls = []

    def sender(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise requests.Timeout("do not store")
        return Response()

    monkeypatch.setattr(api_proxy.time, "sleep", lambda _: None)
    token = active_ledger.set(ledger)
    try:
        api_proxy.proxy_post(url="https://example.org/v1/chat/completions",
                             headers={}, payload={"model": "test"},
                             caller="ai_mode:glossary", post_fn=sender, allow_local=True)
    finally:
        active_ledger.reset(token)
    snap = ledger.snapshot()
    assert snap["requests"] == 2
    assert snap["unknown_cost_requests"] == 1 and snap["total_cost_usd"] is None
    assert snap["known_cost_usd"] == .02
    assert snap["stages"]["glossary"]["usage"]["completion_tokens_details"]["reasoning_tokens"] == 20
    assert snap["attempts"][1]["finish_reason"] == "length"
    assert "do not store" not in str(snap)


def test_separate_jobs_and_provider_cost_precedence():
    one, two = RequestLedger(), RequestLedger()
    one.record(caller="translation", provider_id="deepseek", model="test", attempt=1,
               elapsed_ms=1, response=Response())
    assert one.snapshot()["known_cost_usd"] == .02
    assert two.snapshot()["requests"] == 0
