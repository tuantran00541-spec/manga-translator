"""Checkpoint pass1 discard must be observable, never silent.

Live incident 2026-12-29 (Grand Duke ch1): pause kept pass1_by_seq in
waterfall_state.json, resume re-read Pass 1 from turn 1 with no log line
explaining which fingerprint mismatched, so the re-prefill cost was
invisible to the operator.
"""
from app.translation.reader_first import checkpoint_discard_reason


def _state(rows=7):
    return {"pass1_by_seq": {str(i): {"src": "x"} for i in range(rows)}}


def test_no_saved_pass1_no_warning():
    assert checkpoint_discard_reason(
        {}, state_fresh=False, pass1_ok=False, full_fp_match=False,
        pass2_route_ok=False, base_ok=False, setting_ok=False,
    ) is None


def test_kept_pass1_no_warning():
    assert checkpoint_discard_reason(
        _state(), state_fresh=True, pass1_ok=True, full_fp_match=True,
        pass2_route_ok=True, base_ok=True, setting_ok=True,
    ) is None


def test_lane_swap_discard_reports_flags_and_rows():
    reason = checkpoint_discard_reason(
        _state(39), state_fresh=True, pass1_ok=False, full_fp_match=False,
        pass2_route_ok=True, base_ok=True, setting_ok=True,
    )
    assert reason is not None
    assert reason["pass1_rows_discarded"] == 39
    assert reason["state_fresh"] is True
    assert reason["pass1_ok"] is False
    assert reason["base_ok"] is True


def test_stale_state_discard_reports_flags():
    reason = checkpoint_discard_reason(
        _state(7), state_fresh=False, pass1_ok=False, full_fp_match=False,
        pass2_route_ok=False, base_ok=False, setting_ok=True,
    )
    assert reason is not None
    assert reason["pass1_rows_discarded"] == 7
    assert reason["state_fresh"] is False
    assert reason["base_ok"] is False
