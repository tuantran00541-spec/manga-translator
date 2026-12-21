from __future__ import annotations

import asyncio
import socket
import threading
import time

import numpy as np
import pytest
import requests
import uvicorn
from fastapi import FastAPI, HTTPException

import app.routers.ai_mode as ai_mode_router
from app import cloud
from app.ai_mode.job import AIModeJobManager
from app.ai_mode.vision_json import request_vision_json
from gateway.app import Upstream, create_app
from gateway.mailer import Mailer
from gateway.store import Store

ADMIN = "admin-secret"
UPSTREAM_KEY = "upstream-secret"
CALL_COST = (100_000 * 0.28 + 10_000 * 0.42) / 1_000_000


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _serve(app: FastAPI) -> tuple[str, uvicorn.Server]:
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    deadline = time.time() + 10
    while not server.started:
        assert time.time() < deadline, "server did not start"
        time.sleep(0.02)
    return f"http://127.0.0.1:{port}", server


class Stack:
    def __init__(self, tmp_path):
        self.clock = [time.mktime((2026, 9, 10, 12, 0, 0, 0, 0, 0))]
        self.upstream_calls: list[dict] = []
        upstream = FastAPI()

        @upstream.post("/chat/completions")
        def completions(payload: dict):
            self.upstream_calls.append(payload)
            return {
                "model": payload["model"],
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 100_000, "completion_tokens": 10_000},
            }

        self.upstream_url, self._up = _serve(upstream)
        self.store = Store(tmp_path / "gateway.sqlite", clock=lambda: self.clock[0])
        gateway = create_app(
            self.store,
            Upstream(self.upstream_url, UPSTREAM_KEY, "vision-upstream", 0.28, 0.42),
            ADMIN,
            mailer=Mailer(api_key="", sender="", dev_mode=True),
        )
        self.url, self._gw = _serve(gateway)
        self.api = f"{self.url}/v1"

    def signup(self, email="reader@example.com") -> tuple[str, str]:
        body = requests.post(f"{self.api}/admin/accounts", json={"email": email},
                             headers={"X-Admin-Key": ADMIN}, timeout=5).json()
        return body["account_id"], body["token"]

    def credit(self, account_id: str, amount_usd: float) -> None:
        response = requests.post(
            f"{self.api}/admin/accounts/{account_id}/credit", json={"amount_usd": amount_usd, "note": "test"},
            headers={"X-Admin-Key": ADMIN}, timeout=5,
        )
        assert response.status_code == 200

    def chat(self, token: str) -> requests.Response:
        return requests.post(
            f"{self.api}/chat/completions", headers={"Authorization": f"Bearer {token}"},
            json={"model": "anything-expensive", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 999_999},
            timeout=10,
        )

    def close(self) -> None:
        self._gw.should_exit = True
        self._up.should_exit = True


@pytest.fixture
def stack(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    s = Stack(tmp_path)
    monkeypatch.setenv("MANGA_TIERS", "1")
    monkeypatch.setenv("MANGA_CLOUD_URL", s.api)
    cloud.invalidate()
    yield s
    cloud.invalidate()
    s.close()


def _sign_in(stack, monkeypatch, email="reader@example.com", balance=0.0) -> str:
    account_id, token = stack.signup(email)
    if balance:
        stack.credit(account_id, balance)
    monkeypatch.setenv("MANGA_CLOUD_TOKEN", token)
    cloud.invalidate()
    return account_id


def test_an_empty_wallet_is_refused_with_402_until_it_is_topped_up(stack, monkeypatch):
    account_id = _sign_in(stack, monkeypatch)
    assert cloud.entitlements()["balance_usd"] == 0
    with pytest.raises(HTTPException) as refused:
        cloud.reserve_job()
    assert refused.value.status_code == 402 and "Số dư" in refused.value.detail
    stack.credit(account_id, 1.0)
    job = cloud.reserve_job()
    assert job["cost_cap_usd"] == pytest.approx(1.0 / 1.05, abs=1e-6)
    data = cloud.entitlements(fresh=True)
    assert (data["balance_usd"], data["chapters_left"]) == (1.0, 3)


def test_only_a_live_job_token_reaches_the_ai_and_the_gateway_picks_the_model(stack, monkeypatch):
    _sign_in(stack, monkeypatch, balance=1.0)
    account_token = cloud._token()
    assert stack.chat(account_token).status_code == 401, "an account token alone must not buy A.I calls"
    job = cloud.reserve_job()
    ok = stack.chat(job["job_token"])
    assert ok.status_code == 200
    sent = stack.upstream_calls[-1]
    assert sent["model"] == "vision-upstream", "clients cannot pick a pricier model"
    assert sent["max_tokens"] == 8192
    cloud.finish_job(job["job_token"], "completed")
    assert stack.chat(job["job_token"]).status_code == 401, "a finished job cannot be reused"
    assert stack.chat("mcj_forged").status_code == 401


def test_the_cost_guard_stops_a_job_that_spends_far_more_than_a_chapter(stack, monkeypatch):
    monkeypatch.setattr("gateway.store.JOB_COST_GUARD_USD", 0.10)
    _sign_in(stack, monkeypatch, balance=10.0)
    job = cloud.reserve_job()
    assert job["cost_cap_usd"] == 0.10
    statuses = [stack.chat(job["job_token"]).status_code for _ in range(6)]
    allowed = int(0.10 // CALL_COST)
    assert statuses == [200] * allowed + [402] * (6 - allowed)
    assert allowed * CALL_COST <= 0.10


def test_each_call_is_charged_at_cost_plus_the_fee_and_booked_as_one_chapter(stack, monkeypatch):
    _sign_in(stack, monkeypatch, balance=1.0)
    job = cloud.reserve_job()
    for _ in range(3):
        assert stack.chat(job["job_token"]).status_code == 200
    assert cloud.entitlements(fresh=True)["balance_usd"] == pytest.approx(1.0 - 3 * CALL_COST * 1.05)
    assert cloud.finish_job(job["job_token"], "completed")["charged_usd"] == pytest.approx(3 * CALL_COST * 1.05)
    ledger = cloud.ledger()["ledger"]
    assert [line["kind"] for line in ledger] == ["chapter", "adjust"]
    unused = cloud.reserve_job()
    assert cloud.finish_job(unused["job_token"], "failed")["charged_usd"] == 0, "a job that never called the A.I is free"


def test_tiers_off_hides_manga_cloud(monkeypatch):
    monkeypatch.setenv("MANGA_TIERS", "0")
    cloud.invalidate()
    assert cloud.entitlements() == {"tiers": False, "signed_in": False}


def test_offline_gateway_is_reported_and_cannot_start_a_chapter(monkeypatch):
    monkeypatch.setenv("MANGA_TIERS", "1")
    monkeypatch.setenv("MANGA_CLOUD_URL", f"http://127.0.0.1:{_free_port()}/v1")
    monkeypatch.setenv("MANGA_CLOUD_TOKEN", "mc_whatever")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    cloud.invalidate()
    assert cloud.entitlements()["offline"] is True
    with pytest.raises(HTTPException) as down:
        cloud.reserve_job()
    assert down.value.status_code == 503


class CloudCallingRunner:
    def __init__(self, job, provider, api_key):
        self.job, self.provider, self.api_key = job, provider, api_key

    def __getattr__(self, name):
        async def stage():
            if name == "translate":
                from app.translation.helpers import resolve_vision_provider
                from app.routers.visual_qc import _resolve_configured_provider
                from app.secret_store import get_provider_api_key

                self.job.request_ledger.configure_chapter(
                    budget_usd=self.job.settings.budget_usd,
                    tracks_cost=False,
                    cancel_check=lambda: False,
                )
                image = np.full((32, 32, 3), 255, np.uint8)
                result = await asyncio.to_thread(
                    request_vision_json, self.provider, self.job.settings.model, self.api_key,
                    "translate", [("slice 0", image)], stage="translate",
                )
                assert result.data == {"ok": True}
                assert resolve_vision_provider("manga-cloud") is self.provider
                assert _resolve_configured_provider("manga-cloud") is self.provider
                assert await asyncio.to_thread(get_provider_api_key, "manga-cloud") == self.api_key
        return stage


def _start(req):
    async def scenario():
        snapshot = await ai_mode_router.start_ai_mode(req)
        job = ai_mode_router.ai_mode_jobs._jobs[snapshot["job_id"]]
        await job.task
        return ai_mode_router.ai_mode_jobs.snapshot(snapshot["job_id"])
    return asyncio.run(scenario())


def test_ai_mode_runs_through_the_gateway_and_is_charged_for_one_chapter(stack, monkeypatch):
    _sign_in(stack, monkeypatch, balance=1.0)
    monkeypatch.setattr(ai_mode_router, "validate_url", lambda url: url)
    monkeypatch.setattr(ai_mode_router, "ai_mode_jobs", AIModeJobManager(runner_factory=CloudCallingRunner))
    snapshot = _start(ai_mode_router.AIModeStartRequest(url="https://example.com/c/1", provider="manga-cloud",
                                                        images_per_request=6))
    assert snapshot["status"] == "completed"
    assert stack.upstream_calls[-1]["model"] == "vision-upstream"
    settings = ai_mode_router.ai_mode_jobs._jobs[snapshot["job_id"]].settings
    assert settings.images_per_request == 2, "Manga Cloud's free reading model takes two images a request"
    usage = cloud.entitlements(fresh=True)["usage_30d"]
    assert usage == {"chapters": 1, "charged_usd": pytest.approx(CALL_COST * 1.05)}
    with stack.store._connect() as db:
        assert [row["status"] for row in db.execute("SELECT status FROM jobs")] == ["completed"]


def test_manga_cloud_is_unusable_outside_an_ai_mode_job(stack, monkeypatch):
    from app.translation.helpers import resolve_vision_provider
    from app.secret_store import get_provider_api_key

    _sign_in(stack, monkeypatch)
    with pytest.raises(ValueError):
        resolve_vision_provider("manga-cloud")
    assert get_provider_api_key("manga-cloud") is None


def test_an_own_key_needs_no_balance(stack, monkeypatch):
    _sign_in(stack, monkeypatch)
    monkeypatch.setattr(ai_mode_router, "validate_url", lambda url: url)
    monkeypatch.setattr(ai_mode_router, "get_provider_api_key", lambda *_args, **_kwargs: "sk-own")
    seen = {}

    class OwnKeyRunner:
        def __init__(self, job, provider, api_key):
            seen.update(provider=provider.id, key=api_key, images=job.settings.images_per_request)

        def __getattr__(self, _name):
            async def stage():
                return None
            return stage

    monkeypatch.setattr(ai_mode_router, "ai_mode_jobs", AIModeJobManager(runner_factory=OwnKeyRunner))
    # Model preflight (ST-1) is production behavior; this test runs
    # without model files, so report none missing.
    import app.config as app_config
    monkeypatch.setattr(app_config, "check_models", lambda *_a, **_k: [])
    snapshot = _start(ai_mode_router.AIModeStartRequest(url="https://example.com/c/1", provider="deepseek",
                                                        images_per_request=5))
    assert snapshot["status"] == "completed" and seen == {"provider": "deepseek", "key": "sk-own", "images": 5}
    with stack.store._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0, "no Manga Cloud job is opened"


def test_app_login_with_email_code_stores_the_session_and_checkout_reports_missing_billing(stack, monkeypatch):
    import app.routers.account as account_router

    saved = {}

    def save(token):
        saved["token"] = token
        monkeypatch.setenv("MANGA_CLOUD_TOKEN", token)

    monkeypatch.delenv("MANGA_CLOUD_TOKEN", raising=False)
    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "keyring.backends.fail.Keyring")
    monkeypatch.setattr(account_router, "set_cloud_token", save)
    monkeypatch.setattr(account_router, "delete_cloud_token", lambda: monkeypatch.delenv("MANGA_CLOUD_TOKEN"))

    sent = asyncio.run(account_router.start_login(account_router.LoginStartRequest(email="Reader@Example.com")))
    with pytest.raises(HTTPException) as wrong:
        asyncio.run(account_router.verify_login(account_router.LoginVerifyRequest(
            email=sent["email"], code=f"{(int(sent['dev_code']) + 1) % 1_000_000:06d}")))
    assert wrong.value.status_code == 400
    me = asyncio.run(account_router.verify_login(account_router.LoginVerifyRequest(email=sent["email"], code=sent["dev_code"])))
    assert me["signed_in"] and me["email"] == "reader@example.com" and me["balance_usd"] == 0
    assert saved["token"].startswith("mc_")

    with pytest.raises(HTTPException) as unavailable:
        asyncio.run(account_router.checkout(account_router.CheckoutRequest(provider="payos", amount=50000)))
    assert unavailable.value.status_code == 503

    out = asyncio.run(account_router.logout())
    assert out["signed_in"] is False
    assert stack.chat(saved["token"]).status_code == 401


def test_the_app_lists_the_ledger_signs_out_everywhere_and_deletes_the_account(stack, monkeypatch):
    _sign_in(stack, monkeypatch)
    assert cloud.ledger() == {"ledger": []}
    assert [quote["credit"] for quote in cloud.billing_topups()["topups"]["lemonsqueezy"]] == [2, 5, 10, 20]
    cloud.logout_all()
    assert cloud.entitlements(fresh=True)["invalid_token"] is True
    _sign_in(stack, monkeypatch, "other@example.com")
    cloud.delete_account()
    assert cloud.entitlements(fresh=True)["invalid_token"] is True
    with pytest.raises(HTTPException) as gone:
        cloud.ledger()
    assert gone.value.status_code == 401
