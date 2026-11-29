import pytest

from app.ai_mode.job import AIModeJob, AIModeJobManager, AIModeRunner, AIModeSettings, _usage_call_record
from app.ai_providers import PROVIDERS, resolve_provider
from app.translation.cost import response_cost_usd
from scripts.benchmark_run import _percentile, _usage_totals

MODEL = "deepseek/deepseek-v4.1-flash-1017"
PRICES = '{"deepseek/deepseek-v4.1-flash-1017": {"input": 0.1576, "output": 0.63}}'
TOKENROUTER_USAGE = {
    "prompt_tokens": 774,
    "completion_tokens": 5659,
    "completion_tokens_details": {"reasoning_tokens": 5413},
    "prompt_cache_hit_tokens": 768,
    "prompt_cache_miss_tokens": 6,
    "total_tokens": 6433,
}


def test_resolve_minirouter_tracks_cost():
    provider = resolve_provider(
        "minirouter", label="MiniRouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    assert provider.tracks_cost is True
    other = resolve_provider(
        "some-other", label="Other", protocol="openai", api_base="https://api.example.com/v1")
    assert other.tracks_cost is False
    assert PROVIDERS["deepseek"].tracks_cost is True
    assert PROVIDERS["openai"].tracks_cost is False


def test_response_cost_usd_uses_configured_minirouter_prices(monkeypatch):
    monkeypatch.setenv("MANGA_MODEL_PRICES_JSON", PRICES)
    cost = response_cost_usd(
        {"prompt_tokens": 1000, "completion_tokens": 500}, "minirouter", MODEL, None)
    assert cost == pytest.approx((1000 * 0.1576 + 500 * 0.63) / 1_000_000)


def test_response_cost_usd_prefers_minirouter_header_over_prices(monkeypatch):
    monkeypatch.setenv("MANGA_MODEL_PRICES_JSON", PRICES)
    assert response_cost_usd({}, "minirouter", MODEL, {"x-minirouter-cost-usd": "0.00123"}) == pytest.approx(0.00123)
    assert response_cost_usd({"cost": 0.004}, "minirouter", MODEL, None) == pytest.approx(0.004)
    assert response_cost_usd({}, "minirouter", MODEL, None) is None


def test_usage_call_record_normalizes_provider_usage():
    record = _usage_call_record(
        "translate", provider="minirouter", model=MODEL, usage=TOKENROUTER_USAGE,
        cost_usd=0.0004726, elapsed_s=5.6234, slice_index=3)
    assert record["stage"] == "translate"
    assert record["slice"] == 3
    assert record["prompt_tokens"] == 774
    assert record["completion_tokens"] == 5659
    assert record["reasoning_tokens"] == 5413
    assert record["cache_hit_tokens"] == 768
    assert record["cache_miss_tokens"] == 6
    assert record["total_tokens"] == 6433
    assert record["cost_usd"] == pytest.approx(0.0004726)
    assert record["elapsed_s"] == pytest.approx(5.623)
    assert record["attempts"] == 1


def test_usage_call_record_marks_missing_fields_unavailable():
    record = _usage_call_record(
        "translate", provider="minirouter", model=MODEL,
        usage={"prompt_tokens": 100, "completion_tokens": 50},
        cost_usd=None, elapsed_s=1.0, slice_index=1)
    assert record["reasoning_tokens"] is None
    assert record["cache_hit_tokens"] is None
    assert record["cache_miss_tokens"] is None
    assert record["total_tokens"] == 150
    assert record["cost_usd"] is None
    empty = _usage_call_record(
        "translate", provider="minirouter", model=MODEL, usage={},
        cost_usd=None, elapsed_s=1.0)
    assert empty["prompt_tokens"] is None
    assert empty["total_tokens"] is None
    assert empty["slice"] is None


def _runner():
    from app.ai_mode.job import STAGES
    job = AIModeJob(
        job_id="usage-test",
        settings=AIModeSettings(url="https://example.com/c/1", provider="minirouter", model=MODEL))
    job.stages = {key: {"label": label, "status": "pending", "done": 0, "total": 0, "detail": "", "elapsed_s": None}
                  for key, label in STAGES}
    return job, AIModeRunner(job, PROVIDERS["deepseek"], "key")


def test_runner_records_usage_calls_into_snapshot():
    job, runner = _runner()
    runner._record_usage_call(
        "translate", usage=TOKENROUTER_USAGE, cost_usd=0.0004726, elapsed_s=5.6, slice_index=3)
    runner._record_usage_call(
        "translate_retry", usage={"prompt_tokens": 50, "completion_tokens": 60},
        cost_usd=0.0001, elapsed_s=2.0, slice_index=3)
    manager = AIModeJobManager()
    manager._jobs[job.job_id] = job
    snapshot = manager.snapshot(job.job_id)
    assert len(snapshot["usage_calls"]) == 2
    assert snapshot["usage_calls"][0]["reasoning_tokens"] == 5413
    assert snapshot["usage_calls"][1]["stage"] == "translate_retry"
    assert snapshot["usage_calls"][1]["cache_hit_tokens"] is None


def test_runner_settles_cost_when_provider_tracks_cost():
    job, runner = _runner()
    runner._settle_paid_request(0.25, [0.001])
    assert job.cost_usd == pytest.approx(0.001)
    runner._settle_paid_request(0.25, [0.002])
    assert job.cost_usd == pytest.approx(0.003)


def test_runner_settle_with_unknown_cost_keeps_known_total():
    job, runner = _runner()
    runner._settle_paid_request(0.25, [0.001])
    assert job.cost_usd == pytest.approx(0.001)
    runner._settle_paid_request(0.25, [None])
    assert job.cost_usd == pytest.approx(0.001)
    runner._settle_paid_request(0.25, [0.002, None])
    assert job.cost_usd == pytest.approx(0.003)


def test_runner_add_unknown_cost_keeps_known_total():
    job, runner = _runner()
    runner._add_cost(0.001)
    assert job.cost_usd == pytest.approx(0.001)
    runner._add_cost(None)
    assert job.cost_usd == pytest.approx(0.001)
    runner._add_cost(0.002)
    assert job.cost_usd == pytest.approx(0.003)


def test_runner_reserve_budget_proceeds_when_cost_unknown():
    job, runner = _runner()
    job.cost_usd = None
    assert runner._reserve_budget(0.10) == pytest.approx(0.10)
    runner._settle_paid_request(0.10, [None])
    assert job.cost_usd is None
    assert runner._reserved_usd == pytest.approx(0.0)
    assert runner._reserve_budget(0.10) == pytest.approx(0.10)


def test_harness_usage_totals_and_latency():
    calls = [
        {"prompt_tokens": 100, "completion_tokens": 200, "reasoning_tokens": 150,
         "cache_hit_tokens": 80, "cache_miss_tokens": 20, "total_tokens": 300,
         "cost_usd": 0.001, "elapsed_s": 4.0},
        {"prompt_tokens": 300, "completion_tokens": 400, "reasoning_tokens": 250,
         "cache_hit_tokens": 200, "cache_miss_tokens": 100, "total_tokens": 700,
         "cost_usd": 0.002, "elapsed_s": 6.0},
    ]
    totals, latency = _usage_totals(calls)
    assert totals["calls"] == 2
    assert totals["prompt_tokens"] == 400
    assert totals["completion_tokens"] == 600
    assert totals["reasoning_tokens"] == 400
    assert totals["cache_hit_tokens"] == 280
    assert totals["cache_miss_tokens"] == 120
    assert totals["cost_usd"] == pytest.approx(0.003)
    assert latency == [5.0, 5.9]
    assert _usage_totals([]) == (None, None)
    assert _percentile([], 50) is None


def test_harness_usage_totals_marks_missing_cache_unavailable():
    totals, _ = _usage_totals([{"prompt_tokens": 10, "completion_tokens": 20, "elapsed_s": 1.0}])
    assert totals["reasoning_tokens"] is None
    assert totals["cache_hit_tokens"] is None
    assert totals["cost_usd"] is None
