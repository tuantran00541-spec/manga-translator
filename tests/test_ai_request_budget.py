import pytest

from app.ai_mode.request_budget import ACTIVE_LEDGER, RequestLedger, budgeted_send
from app.translation.context import ChapterMemory
from app.translation.cost import response_cost_usd, translation_output_cap


def test_reservation_is_shared_and_releases_unused_estimate():
    ledger = RequestLedger(0.03, enforce=True)
    ledger.reserve("translate", 0.02)
    with pytest.raises(RuntimeError, match="budget"):
        ledger.reserve("review", 0.02)
    ledger.settle("translate", 0.02, 0.005, {"prompt_tokens": 12}, failed=False)
    ledger.reserve("review", 0.02)
    ledger.settle("review", 0.02, 0.01, {"completion_tokens": 3}, failed=False)
    assert ledger.remaining() == pytest.approx(0.015)
    assert ledger.snapshot()["denied"] == 1


def test_send_accounts_for_billed_malformed_response():
    class Response:
        status_code = 200
        headers = {"x-minirouter-cost-usd": "0.002"}

        def json(self):
            raise ValueError("malformed")

    ledger = RequestLedger(0.1, enforce=True)
    token = ACTIVE_LEDGER.set(ledger)
    try:
        budgeted_send(lambda *a, **k: Response(), "unused",
                      {"json": {"max_tokens": 512}}, "deepseek", "m", "ai_mode:setting", False)
    finally:
        ACTIVE_LEDGER.reset(token)
    assert ledger.snapshot()["known_cost_usd"] == pytest.approx(0.002)
    assert ledger.snapshot()["stages"]["ai_mode:setting:m"]["requests"] == 1


def test_cost_header_wins_and_empty_usage_is_unknown():
    assert response_cost_usd({}, "deepseek", "m", {}) is None
    assert response_cost_usd({"prompt_tokens": 1}, "deepseek", "m", {"x-minirouter-cost-usd": "0.03"}) == 0.03


def test_caps_scale_with_content_and_keep_room_for_missing_ocr():
    assert 4096 <= translation_output_cap([{"text": ""}]) < translation_output_cap([{"text": "abc"}] * 20) <= 65536


def test_context_retrieval_keeps_relevant_late_names_and_full_memory_for_missing_ocr():
    glossary = {"names": [{"source": f"Person{i}", "target": f"Nhân vật {i}"} for i in range(100)]}
    memory = ChapterMemory("notes", glossary)
    selected, _ = memory.for_items(["Person99 has arrived."])
    assert len(selected["glossary"]["names"]) < 100
    assert glossary["names"][-1] in selected["glossary"]["names"]
    assert memory.for_items([""])[0]["glossary"] == glossary
    assert len(memory.settled()["glossary"]["names"]) == 100



def test_selective_second_pass_keeps_good_lines_and_retries_uncertain_ones():
    from app.translation.vision import needs_text_retranslation
    assert not needs_text_retranslation("Ta sẽ trở về.", "I will return.", "vi")
    assert needs_text_retranslation("", "I will return.", "vi")
    assert needs_text_retranslation("Ta sẽ trở về.", "I will return.", "vi", True)
