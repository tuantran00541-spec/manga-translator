"""LaMa model selection: winner dynamic -> fallback dynamic -> fixed.

The winner export (step4500, alpha 1.25 + B-combo baked in, opset18) is the
preferred dynamic model since 2026-12-14; the previous dynamic model stays
as fallback and the fixed 512 model is the last resort.
"""

from pathlib import Path
from unittest.mock import patch

import pytest

import app.inpaint.lama_inpainter as lama_module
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
        lama_module, "decode_lama_output", return_value=decoded
    ):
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
        lama_module, "make_session", side_effect=lambda *_a, **_k: _FailingSession()
    ):
        with pytest.raises(RuntimeError, match="Output names mismatch"):
            inpainter._run_lama(canvas, mask)
