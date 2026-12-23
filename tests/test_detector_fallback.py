"""Per-run CPU fallback for CTD and Kiuyha sessions."""

from types import SimpleNamespace

import numpy as np
import pytest

from app.detector import ctd_mask
from app.detector.kiuyha_detector import KiuyhaTextDetector
from app.ort_utils import SessionCpuFallback

CTD_FALLBACK_ENV = "MANGA_ORT_DETECTOR_CPU_FALLBACK"


@pytest.fixture(autouse=True)
def reset_ctd_fallback(monkeypatch):
    if hasattr(ctd_mask, "_run_fallback"):
        ctd_mask._run_fallback.reset()
    monkeypatch.delenv(CTD_FALLBACK_ENV, raising=False)
    yield
    if hasattr(ctd_mask, "_run_fallback"):
        ctd_mask._run_fallback.reset()


class _CtdFailingSession:
    def __init__(self, message):
        self.message = message

    def run(self, _names, _feeds):
        raise RuntimeError(self.message)


class _CtdWorkingSession:
    def __init__(self):
        self.calls = 0

    def run(self, _names, _feeds):
        self.calls += 1
        return [np.zeros((1, 1, 64, 64), np.float32)]


def _ctd_image():
    return np.zeros((64, 64, 3), np.uint8)


def test_ctd_permanent_failure_switches_to_a_pinned_cpu_session(monkeypatch):
    monkeypatch.setattr(
        ctd_mask,
        "_session",
        _CtdFailingSession("Output names mismatch between OpenVINO and ONNX"),
    )
    cpu_session = _CtdWorkingSession()
    rebuilds = []

    def fake_make_session(path, **kwargs):
        rebuilds.append((path, kwargs))
        return cpu_session

    monkeypatch.setattr(ctd_mask, "make_session", fake_make_session)

    out = ctd_mask._prob(_ctd_image(), 1.0)
    out2 = ctd_mask._prob(_ctd_image(), 1.0)

    assert out.shape == (64, 64)
    assert out2.shape == (64, 64)
    assert cpu_session.calls == 2
    assert rebuilds == [
        (ctd_mask.CTD_MODEL, {"providers_override": ["CPUExecutionProvider"]})
    ]
    assert ctd_mask._session is cpu_session
    assert ctd_mask._run_fallback._pinned is True


def test_ctd_transient_failure_uses_cpu_then_restores_preferred_after_cooldown(
    monkeypatch,
):
    monkeypatch.setattr(
        ctd_mask,
        "_session",
        _CtdFailingSession("Failed to allocate memory: bad_alloc"),
    )
    cpu_session = _CtdWorkingSession()
    preferred_session = _CtdWorkingSession()
    rebuilds = []

    def fake_make_session(path, **kwargs):
        override = kwargs.get("providers_override")
        rebuilds.append((path, override))
        return cpu_session if override else preferred_session

    monkeypatch.setattr(ctd_mask, "make_session", fake_make_session)

    ctd_mask._prob(_ctd_image(), 1.0)
    assert ctd_mask._session is cpu_session
    assert ctd_mask._run_fallback._pinned is False
    assert ctd_mask._run_fallback._cooldown_until > 0

    # Cooldown active: CPU session keeps serving without another rebuild.
    ctd_mask._prob(_ctd_image(), 1.0)
    assert cpu_session.calls == 2
    assert len(rebuilds) == 1

    # Cooldown expired: preferred provider is rebuilt and restored.
    ctd_mask._run_fallback._cooldown_until = 1.0
    ctd_mask._prob(_ctd_image(), 1.0)
    assert ctd_mask._session is preferred_session
    assert preferred_session.calls == 1
    assert rebuilds == [
        (ctd_mask.CTD_MODEL, ["CPUExecutionProvider"]),
        (ctd_mask.CTD_MODEL, None),
    ]
    assert ctd_mask._run_fallback._cooldown_until == 0.0


def test_ctd_kill_switch_disables_the_cpu_fallback(monkeypatch):
    monkeypatch.setenv(CTD_FALLBACK_ENV, "0")
    monkeypatch.setattr(
        ctd_mask, "_session", _CtdFailingSession("Failed to allocate memory")
    )
    rebuilds = []
    monkeypatch.setattr(
        ctd_mask,
        "make_session",
        lambda *a, **k: rebuilds.append((a, k)) or _CtdWorkingSession(),
    )

    with pytest.raises(RuntimeError, match="Failed to allocate memory"):
        ctd_mask._prob(_ctd_image(), 1.0)
    assert rebuilds == []


class _KiuyhaFailingSession:
    def __init__(self, message):
        self.message = message

    def get_inputs(self):
        return [SimpleNamespace(name="images", shape=[1, 3, 1280, 1280])]

    def run(self, _names, _feeds):
        raise RuntimeError(self.message)


class _KiuyhaWorkingSession:
    def __init__(self):
        self.calls = 0

    def get_inputs(self):
        return [SimpleNamespace(name="images", shape=[1, 3, 1280, 1280])]

    def run(self, _names, _feeds):
        self.calls += 1
        return [np.zeros((1, 300, 6), np.float32)]


def test_kiuyha_primary_permanent_failure_switches_to_cpu_session(monkeypatch):
    failing = _KiuyhaFailingSession(
        "Output names mismatch between OpenVINO and ONNX"
    )
    detector = KiuyhaTextDetector("models/kiuyha-tuned-nextleg.onnx", session=failing)
    detector._primary_fallback.reset()
    cpu_session = _KiuyhaWorkingSession()
    rebuilds = []

    def fake_make_session(path, **kwargs):
        rebuilds.append((path, kwargs))
        return cpu_session

    monkeypatch.setattr("app.detector.kiuyha_detector.make_session", fake_make_session)

    image = np.zeros((64, 64, 3), np.uint8)
    assert detector.raw_boxes(image) == []
    assert detector.raw_boxes(image) == []

    assert cpu_session.calls == 2
    assert detector.session is cpu_session
    assert rebuilds == [
        (
            "models/kiuyha-tuned-nextleg.onnx",
            {"providers_override": ["CPUExecutionProvider"]},
        )
    ]


def test_kiuyha_aux_transient_failure_uses_cpu_and_keeps_primary(monkeypatch):
    primary = _KiuyhaWorkingSession()
    aux_failing = _KiuyhaFailingSession("out of memory")
    detector = KiuyhaTextDetector(
        "models/kiuyha-tuned-nextleg.onnx",
        session=primary,
        aux_session=aux_failing,
    )
    detector._aux_fallback.reset()
    aux_cpu = _KiuyhaWorkingSession()
    rebuilds = []

    def fake_make_session(path, **kwargs):
        rebuilds.append((path, kwargs))
        return aux_cpu

    monkeypatch.setattr("app.detector.kiuyha_detector.make_session", fake_make_session)

    image = np.full((120, 240, 3), 255, np.uint8)
    assert detector._overview_boxes(image, []) == []

    assert aux_cpu.calls == 1
    assert primary.calls == 0
    assert detector._aux_session is aux_cpu
    assert detector.session is primary
    assert rebuilds == [
        (
            "models/kiuyha-tuned-nextleg.onnx",
            {"providers_override": ["CPUExecutionProvider"]},
        )
    ]
    assert detector._aux_fallback._pinned is False
    assert detector._aux_fallback._cooldown_until > 0


def test_session_cpu_fallback_rebuild_failure_leaves_state_retryable():
    calls = []

    def broken_rebuild():
        calls.append(1)
        raise RuntimeError("rebuild failed")

    state = SessionCpuFallback(
        "model.onnx",
        "Test",
        rebuild_cpu=broken_rebuild,
        rebuild_preferred=lambda: None,
        set_session=lambda _session: None,
    )

    def invoke(_session):
        raise RuntimeError("Output names mismatch")

    class _Session:
        pass

    session = _Session()
    with pytest.raises(RuntimeError, match="rebuild failed"):
        state.run(session, invoke)
    assert state._pinned is False and state._cooldown_until == 0.0
    with pytest.raises(RuntimeError, match="rebuild failed"):
        state.run(session, invoke)
    assert calls == [1, 1]


def test_session_swap_adopts_new_session_and_drops_stale_pin():
    cpu_session = _CtdWorkingSession()
    state = SessionCpuFallback(
        "model.onnx",
        "Test",
        rebuild_cpu=lambda: cpu_session,
        rebuild_preferred=lambda: None,
        set_session=lambda _session: None,
    )
    failing = _CtdFailingSession("Output names mismatch")
    state.run(failing, lambda s: s.run(None, {}))
    assert state._pinned is True

    fresh = _CtdWorkingSession()
    state.run(fresh, lambda s: s.run(None, {}))
    assert fresh.calls == 1
    assert state._pinned is False
