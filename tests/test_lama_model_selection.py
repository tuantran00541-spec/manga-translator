"""LaMa model selection: winner dynamic -> fallback dynamic -> fixed.

The winner export (step4500, alpha 1.25 + B-combo baked in, opset18) is the
preferred dynamic model since 2026-12-14; the previous dynamic model stays
as fallback and the fixed 512 model is the last resort.
"""

from pathlib import Path
from unittest.mock import patch

import pytest

import app.inpaint.lama_inpainter as lama_module
import app.inpaint.lama_session as lama_session_module
from app.inpaint.lama_inpainter import Inpainter, _lama_model_candidates


def _touch(path: Path) -> Path:
    path.write_bytes(b"onnx")
    return path


@pytest.fixture()
def model_paths(tmp_path, monkeypatch):
    winner = _touch(tmp_path / "lama-winner-a125-opset18.onnx")
    fallback = _touch(tmp_path / "lama-manga-dynamic.onnx")
    fixed = _touch(tmp_path / "lama.onnx")
    monkeypatch.setattr(lama_module, "LAMA_DYNAMIC_MODEL", winner)
    monkeypatch.setattr(lama_module, "LAMA_DYNAMIC_FALLBACK_MODEL", fallback)
    monkeypatch.setattr(lama_module, "LAMA_MODEL", fixed)
    return winner, fallback, fixed


def test_candidates_prefer_winner_then_fallback_then_fixed(model_paths):
    winner, fallback, fixed = model_paths
    assert _lama_model_candidates(True) == [winner, fallback, fixed]


def test_candidates_skip_missing_winner(model_paths):
    winner, fallback, fixed = model_paths
    winner.unlink()
    assert _lama_model_candidates(True) == [fallback, fixed]


def test_candidates_fixed_only_when_dynamic_disabled(model_paths):
    _winner, _fallback, fixed = model_paths
    assert _lama_model_candidates(False) == [fixed]


def _configure_fake_session(inpainter):
    def configure(session, model_path, *, expected_dynamic):
        inpainter.session = session
        inpainter.lama_model_path = model_path
        inpainter.dynamic_lama = bool(expected_dynamic)

    return configure


def test_session_falls_back_when_winner_fails_to_load(model_paths):
    winner, fallback, _fixed = model_paths
    inpainter = Inpainter()
    inpainter._prefer_dynamic = True
    session = object()
    tried = []

    def make_fake_session(path, **_kwargs):
        tried.append(path)
        if path == winner:
            raise RuntimeError("winner broken")
        return session

    with patch.object(lama_module, "make_session", side_effect=make_fake_session), patch.object(
        inpainter,
        "_configure_loaded_session",
        side_effect=_configure_fake_session(inpainter),
    ):
        inpainter.preload()

    assert tried == [winner, fallback]
    assert inpainter.session is session
    assert inpainter.lama_model_path == fallback
    assert inpainter.dynamic_lama is True
    assert inpainter.session_load_status()["state"] == "ready"


def test_session_raises_when_every_candidate_fails(model_paths):
    inpainter = Inpainter()
    inpainter._prefer_dynamic = True

    with patch.object(lama_module, "make_session", side_effect=RuntimeError("broken model")):
        with pytest.raises(RuntimeError, match="broken model"):
            inpainter.preload()

    assert inpainter.session_load_status()["state"] == "failed"


class _FailingSession:
    """Session whose run() dies the way OV EP does on a slash-named graph."""

    def run(self, *_args, **_kwargs):
        raise RuntimeError("Output names mismatch between OpenVINO and ONNX")


class _WorkingSession:
    def __init__(self):
        self.calls = 0

    def run(self, *_args, **_kwargs):
        self.calls += 1
        return [object()]


def test_run_falls_back_to_a_cpu_session_when_the_first_run_fails(model_paths):
    import numpy as np

    winner, _fallback, _fixed = model_paths
    inpainter = Inpainter()
    inpainter._prefer_dynamic = True
    inpainter.session = _FailingSession()
    inpainter.lama_model_path = winner
    inpainter.dynamic_lama = True
    inpainter.image_input = "image"
    inpainter.mask_input = "mask"
    inpainter.output_name = "inpainted"
    inpainter.lama_contract = None

    working = _WorkingSession()
    rebuilds = []

    def make_cpu_session(path, **kwargs):
        rebuilds.append((path, kwargs))
        return working

    canvas = np.zeros((16, 16, 3), dtype=np.uint8)
    mask = np.zeros((16, 16), dtype=np.uint8)
    decoded = np.zeros((16, 16, 3), dtype=np.uint8)

    with patch.object(lama_module, "make_session", side_effect=make_cpu_session), patch.object(
        lama_session_module, "make_session", side_effect=make_cpu_session
    ), patch.object(lama_session_module, "decode_lama_output", return_value=decoded):
        out = inpainter._run_lama(canvas, mask)
        # Second run reuses the CPU session; no further rebuild.
        out2 = inpainter._run_lama(canvas, mask)

    assert out.shape == (16, 16, 3)
    assert out2.shape == (16, 16, 3)
    assert working.calls == 2
    assert len(rebuilds) == 1
    assert rebuilds[0][0] == winner
    assert rebuilds[0][1].get("providers_override") == ["CPUExecutionProvider"]


def test_run_raises_when_the_cpu_fallback_also_fails(model_paths):
    import numpy as np

    winner, _fallback, _fixed = model_paths
    inpainter = Inpainter()
    inpainter._prefer_dynamic = True
    inpainter.session = _FailingSession()
    inpainter.lama_model_path = winner
    inpainter.dynamic_lama = True
    inpainter.image_input = "image"
    inpainter.mask_input = "mask"
    inpainter.output_name = "inpainted"
    inpainter.lama_contract = None

    canvas = np.zeros((16, 16, 3), dtype=np.uint8)
    mask = np.zeros((16, 16), dtype=np.uint8)

    with patch.object(
        lama_session_module, "make_session", side_effect=lambda *_a, **_k: _FailingSession()
    ):
        with pytest.raises(RuntimeError, match="Output names mismatch"):
            inpainter._run_lama(canvas, mask)


class _TransientFailingSession:
    """Session whose run() dies once with a transient allocation failure."""

    def run(self, *_args, **_kwargs):
        raise RuntimeError("Failed to allocate memory for output: bad_alloc")


def _ready_inpainter(model_path):
    inpainter = Inpainter()
    inpainter._prefer_dynamic = True
    inpainter.lama_model_path = model_path
    inpainter.dynamic_lama = True
    inpainter.image_input = "image"
    inpainter.mask_input = "mask"
    inpainter.output_name = "inpainted"
    inpainter.lama_contract = None
    return inpainter


def test_transient_run_failure_rebuilds_on_cpu_without_pinning_it(model_paths):
    winner, _fallback, _fixed = model_paths
    inpainter = _ready_inpainter(winner)
    inpainter.session = _TransientFailingSession()

    cpu_session = _WorkingSession()
    rebuilds = []

    def make_session_recording(path, **kwargs):
        rebuilds.append(kwargs.get("providers_override"))
        return cpu_session

    with patch.object(lama_session_module, "make_session", side_effect=make_session_recording):
        out = inpainter._run_session({})

    assert out is not None
    assert rebuilds == [["CPUExecutionProvider"]]
    # A transient failure must not lose the preferred provider for the
    # whole process: no permanent pin, only a bounded cooldown.
    assert inpainter._cpu_session_fallback is False
    assert inpainter._cpu_fallback_until > 0


def test_transient_cpu_cooldown_retries_the_preferred_provider_after_expiry(
    model_paths,
):
    winner, _fallback, _fixed = model_paths
    inpainter = _ready_inpainter(winner)
    inpainter.session = _TransientFailingSession()

    cpu_session = _WorkingSession()
    preferred_session = _WorkingSession()
    overrides = []

    def make_session_recording(path, **kwargs):
        overrides.append(kwargs.get("providers_override"))
        if kwargs.get("providers_override"):
            return cpu_session
        return preferred_session

    with patch.object(lama_session_module, "make_session", side_effect=make_session_recording):
        inpainter._run_session({})
        assert inpainter.session is cpu_session

        # Cooldown still active: the CPU session keeps serving.
        inpainter._run_session({})
        assert inpainter.session is cpu_session
        assert overrides == [["CPUExecutionProvider"]]

        # Cooldown expired: the next run retries the preferred provider.
        inpainter._cpu_fallback_until = 1.0  # monotonic past
        inpainter._run_session({})
        assert inpainter.session is preferred_session
        assert overrides == [["CPUExecutionProvider"], None]
        assert inpainter._cpu_fallback_until == 0
        assert inpainter._cpu_session_fallback is False


def test_permanent_run_failure_still_pins_cpu_for_the_process(model_paths):
    winner, _fallback, _fixed = model_paths
    inpainter = _ready_inpainter(winner)
    inpainter.session = _FailingSession()

    cpu_session = _WorkingSession()
    with patch.object(
        lama_session_module, "make_session", side_effect=lambda *_a, **_k: cpu_session
    ):
        inpainter._run_session({})
        assert inpainter._cpu_session_fallback is True

        # Even with any cooldown long past, a pinned fallback never
        # retries the preferred provider.
        inpainter._cpu_fallback_until = 1.0
        inpainter._run_session({})
        assert inpainter.session is cpu_session


def test_concurrent_run_failures_rebuild_the_cpu_session_once(model_paths):
    import threading

    winner, _fallback, _fixed = model_paths
    inpainter = _ready_inpainter(winner)

    barrier = threading.Barrier(2)

    class _BarrierFailingSession:
        def run(self, *_args, **_kwargs):
            # Hold both threads inside run() so both fail against the
            # same session before either can rebuild it.
            barrier.wait(timeout=10)
            raise RuntimeError("Output names mismatch between OpenVINO and ONNX")

    inpainter.session = _BarrierFailingSession()
    cpu_session = _WorkingSession()
    rebuilds = []
    rebuild_lock = threading.Lock()

    def make_cpu_session(path, **kwargs):
        with rebuild_lock:
            rebuilds.append(path)
        return cpu_session

    results = {}
    errors = {}

    def worker(name):
        try:
            results[name] = inpainter._run_session({})
        except Exception as exc:  # pragma: no cover - failure path
            errors[name] = exc

    with patch.object(lama_session_module, "make_session", side_effect=make_cpu_session):
        threads = [threading.Thread(target=worker, args=(name,)) for name in "ab"]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

    assert not errors
    assert set(results) == {"a", "b"}
    assert len(rebuilds) == 1
    assert inpainter.session is cpu_session
    assert cpu_session.calls == 2


def test_failed_cpu_rebuild_does_not_wedge_the_fallback(model_paths):
    # A permanent run failure whose CPU rebuild throws must not pin the
    # fallback: the next run retries the rebuild instead of re-raising
    # the original failure against the wedged session forever.
    winner, _fallback, _fixed = model_paths
    inpainter = _ready_inpainter(winner)
    inpainter.session = _FailingSession()

    cpu_session = _WorkingSession()
    rebuilds = []

    def flaky_make_session(path, **kwargs):
        rebuilds.append(path)
        if len(rebuilds) == 1:
            raise MemoryError("transient allocation failure during rebuild")
        return cpu_session

    with patch.object(lama_session_module, "make_session", side_effect=flaky_make_session):
        with pytest.raises(MemoryError):
            inpainter._run_session({})
        assert inpainter._cpu_session_fallback is False

        out = inpainter._run_session({})
        assert out is not None
        assert len(rebuilds) == 2
        assert inpainter.session is cpu_session
        assert inpainter._cpu_session_fallback is True

        # Pinned, but the live session is no longer the CPU session
        # (e.g. swapped back): recovery rebuilds instead of wedging.
        inpainter.session = _FailingSession()
        out = inpainter._run_session({})
        assert out is not None
        assert len(rebuilds) == 3
        assert inpainter.session is cpu_session


def test_typed_ort_exception_triggers_cpu_rebuild(model_paths):
    # ORT's typed pybind exceptions inherit Exception, not
    # RuntimeError; they must still enter the recovery path.
    state = pytest.importorskip("onnxruntime.capi.onnxruntime_pybind11_state")
    assert not issubclass(state.RuntimeException, RuntimeError)

    winner, _fallback, _fixed = model_paths
    inpainter = _ready_inpainter(winner)

    class _TypedFailingSession:
        def run(self, *_args, **_kwargs):
            raise state.RuntimeException(
                "Output names mismatch between OpenVINO and ONNX"
            )

    inpainter.session = _TypedFailingSession()
    cpu_session = _WorkingSession()
    with patch.object(
        lama_session_module, "make_session", side_effect=lambda *_a, **_k: cpu_session
    ):
        out = inpainter._run_session({})

    assert out is not None
    assert inpainter.session is cpu_session
    assert inpainter._cpu_session_fallback is True


def test_unknown_ort_fail_uses_cooldown_instead_of_pinning(model_paths):
    state = pytest.importorskip("onnxruntime.capi.onnxruntime_pybind11_state")
    winner, _fallback, _fixed = model_paths
    inpainter = _ready_inpainter(winner)

    class _DeviceResetSession:
        def run(self, *_args, **_kwargs):
            raise state.Fail("device reset")

    inpainter.session = _DeviceResetSession()
    cpu_session = _WorkingSession()
    with patch.object(
        lama_session_module, "make_session", side_effect=lambda *_a, **_k: cpu_session
    ):
        out = inpainter._run_session({})

    assert out is not None
    assert inpainter.session is cpu_session
    assert inpainter._cpu_session_fallback is False
    assert inpainter._cpu_fallback_until > 0
