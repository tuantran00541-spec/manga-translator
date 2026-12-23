import threading
import time
from unittest.mock import patch

import pytest

import app.inpaint.lama_inpainter as lama_module
import app.main as main_module
from app.inpaint.lama_inpainter import Inpainter


def _configure_fake_session(inpainter):
    def configure(session, model_path, *, expected_dynamic):
        inpainter.session = session
        inpainter.lama_model_path = model_path
        inpainter.dynamic_lama = bool(expected_dynamic)

    return configure


def test_preload_builds_one_shared_session_for_two_page_workers():
    inpainter = Inpainter()
    inpainter._prefer_dynamic = False
    session = object()
    calls = []
    start = threading.Barrier(3)

    def make_fake_session(*_args, **_kwargs):
        calls.append(1)
        time.sleep(0.05)
        return session

    def worker():
        start.wait()
        inpainter.preload()

    with patch.object(lama_module, "make_session", side_effect=make_fake_session), patch.object(
        inpainter,
        "_configure_loaded_session",
        side_effect=_configure_fake_session(inpainter),
    ):
        threads = [threading.Thread(target=worker) for _ in range(2)]
        for thread in threads:
            thread.start()
        start.wait()
        for thread in threads:
            thread.join(timeout=2)

    assert calls == [1]
    assert inpainter.session is session
    status = inpainter.session_load_status()
    assert status["state"] == "ready"
    assert status["failed"] is False
    assert status["load_ms"] >= 50


def test_load_status_does_not_wait_for_session_construction():
    inpainter = Inpainter()
    inpainter._prefer_dynamic = False
    session = object()
    constructing = threading.Event()
    release = threading.Event()

    def make_fake_session(*_args, **_kwargs):
        constructing.set()
        assert release.wait(timeout=2)
        return session

    with patch.object(lama_module, "make_session", side_effect=make_fake_session), patch.object(
        inpainter,
        "_configure_loaded_session",
        side_effect=_configure_fake_session(inpainter),
    ):
        thread = threading.Thread(target=inpainter.preload)
        thread.start()
        assert constructing.wait(timeout=2)
        started = time.perf_counter()
        status = inpainter.session_load_status()
        elapsed = time.perf_counter() - started
        release.set()
        thread.join(timeout=2)

    assert status["state"] == "loading"
    assert elapsed < 0.1
    assert inpainter.session is session


def test_preload_failure_is_visible_and_can_be_retried():
    inpainter = Inpainter()
    inpainter._prefer_dynamic = False

    with patch.object(lama_module, "make_session", side_effect=RuntimeError("broken model")):
        with pytest.raises(RuntimeError, match="broken model"):
            inpainter.preload()

    failed = inpainter.session_load_status()
    assert failed["state"] == "failed"
    assert failed["failed"] is True
    assert failed["load_ms"] is not None

    session = object()
    with patch.object(lama_module, "make_session", return_value=session), patch.object(
        inpainter,
        "_configure_loaded_session",
        side_effect=_configure_fake_session(inpainter),
    ):
        inpainter.preload()

    ready = inpainter.session_load_status()
    assert ready["state"] == "ready"
    assert ready["failed"] is False
    assert inpainter.session is session


def test_health_is_degraded_when_inpaint_preload_failed():
    runtime = {
        "models": {
            "inpaint": {
                "load_failed": True,
            }
        }
    }
    with patch.object(main_module, "check_models", return_value=[]), patch.object(
        main_module,
        "_runtime_state",
        return_value=runtime,
    ):
        response = main_module.health()

    assert response["status"] == "degraded"
    assert response["models_missing"] == []
    assert response["runtime"] is runtime


def test_index_and_favicon_do_not_depend_on_the_working_directory(tmp_path, monkeypatch):
    import app.main as main

    monkeypatch.chdir(tmp_path)
    assert str(main.index().path) == str(main.BASE_DIR / "app" / "templates" / "index.html")
    assert str(main.favicon().path) == str(main.BASE_DIR / "app" / "static" / "favicon.ico")
    assert set(main._runtime_state()["models"]["detector"]) == {"resident", "session_loaded"}


class _WarmSession:
    def __init__(self, providers=None, run_error=None, block_event=None):
        self.providers = providers or ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
        self.run_error = run_error
        self.block_event = block_event
        self.run_calls = []

    def get_providers(self):
        return list(self.providers)

    def run(self, output_names, feed):
        self.run_calls.append((output_names, sorted(feed)))
        if self.block_event is not None:
            assert self.block_event.wait(timeout=2)
        if self.run_error is not None:
            raise self.run_error
        return [None]


def _configure_warm_session(inpainter, session, dynamic=True):
    def configure(loaded, model_path, *, expected_dynamic):
        inpainter.session = loaded
        inpainter.lama_model_path = model_path
        inpainter.dynamic_lama = bool(dynamic)
        inpainter.image_input = "image"
        inpainter.mask_input = "mask"
        inpainter.output_name = "inpainted"

    return configure


def test_preload_runs_warmup_shapes_and_job_waits(monkeypatch):
    inpainter = Inpainter()
    inpainter._prefer_dynamic = False
    session = _WarmSession()
    monkeypatch.setattr(
        lama_module, "INPAINT_PRELOAD_WARM_SHAPES", ((160, 192), (192, 192))
    )
    with patch.object(lama_module, "make_session", return_value=session), patch.object(
        inpainter,
        "_configure_loaded_session",
        side_effect=_configure_warm_session(inpainter, session),
    ):
        inpainter.begin_preload()
        inpainter.preload()
    assert len(session.run_calls) == 2
    assert session.run_calls[0][0] == ["inpainted"]
    assert session.run_calls[0][1] == ["image", "mask"]


def test_preload_skips_warmup_on_cpu_provider(monkeypatch):
    inpainter = Inpainter()
    inpainter._prefer_dynamic = False
    session = _WarmSession(providers=["CPUExecutionProvider"])
    with patch.object(lama_module, "make_session", return_value=session), patch.object(
        inpainter,
        "_configure_loaded_session",
        side_effect=_configure_warm_session(inpainter, session),
    ):
        inpainter.begin_preload()
        inpainter.preload()
    assert session.run_calls == []


def test_preload_warmup_failure_keeps_session_usable(monkeypatch):
    inpainter = Inpainter()
    inpainter._prefer_dynamic = False
    session = _WarmSession(run_error=RuntimeError("warmup failed"))
    monkeypatch.setattr(
        lama_module, "INPAINT_PRELOAD_WARM_SHAPES", ((160, 192), (192, 192))
    )
    with patch.object(lama_module, "make_session", return_value=session), patch.object(
        inpainter,
        "_configure_loaded_session",
        side_effect=_configure_warm_session(inpainter, session),
    ):
        inpainter.begin_preload()
        inpainter.preload()
        inpainter._ensure_session()
    assert inpainter.session is session
    assert inpainter.session_load_status()["state"] == "ready"
    assert len(session.run_calls) == 2


def test_job_waits_for_preload_without_duplicate_session(monkeypatch):
    inpainter = Inpainter()
    inpainter._prefer_dynamic = False
    release = threading.Event()
    session = _WarmSession(block_event=release)
    calls = []

    def fake_make_session(*_args, **_kwargs):
        calls.append(1)
        return session

    monkeypatch.setattr(
        lama_module, "INPAINT_PRELOAD_WARM_SHAPES", ((160, 192),)
    )
    with patch.object(lama_module, "make_session", side_effect=fake_make_session), patch.object(
        inpainter,
        "_configure_loaded_session",
        side_effect=_configure_warm_session(inpainter, session),
    ):
        inpainter.begin_preload()
        preload_thread = threading.Thread(target=inpainter.preload)
        preload_thread.start()
        job_done = threading.Event()

        def job():
            inpainter._ensure_session()
            job_done.set()

        job_thread = threading.Thread(target=job)
        job_thread.start()
        assert not job_done.wait(timeout=0.2)
        release.set()
        preload_thread.join(timeout=2)
        job_thread.join(timeout=2)

    assert job_done.is_set()
    assert calls == [1]
    assert inpainter.session is session


def test_preload_warmup_can_be_disabled_by_constant(monkeypatch):
    inpainter = Inpainter()
    inpainter._prefer_dynamic = False
    session = _WarmSession()
    monkeypatch.setattr(lama_module, "INPAINT_PRELOAD_WARMUP_ENABLED", False)
    with patch.object(lama_module, "make_session", return_value=session), patch.object(
        inpainter,
        "_configure_loaded_session",
        side_effect=_configure_warm_session(inpainter, session),
    ):
        inpainter.begin_preload()
        inpainter.preload()
    assert session.run_calls == []


def test_preload_skips_warmup_on_low_memory_profile(monkeypatch):
    inpainter = Inpainter()
    inpainter._prefer_dynamic = False
    session = _WarmSession()
    monkeypatch.setattr(
        lama_module, "detect_hardware_profile", lambda: {"low_memory": True}
    )
    with patch.object(lama_module, "make_session", return_value=session), patch.object(
        inpainter,
        "_configure_loaded_session",
        side_effect=_configure_warm_session(inpainter, session),
    ):
        inpainter.begin_preload()
        inpainter.preload()
    assert session.run_calls == []


def test_warm_shape_count_scales_with_ram_tiers():
    from app.parameters import (
        INPAINT_PRELOAD_WARM_SHAPES,
        preload_warm_shape_count,
    )

    total = len(INPAINT_PRELOAD_WARM_SHAPES)
    assert preload_warm_shape_count(4.0) == 2
    assert preload_warm_shape_count(7.8) == 2
    assert preload_warm_shape_count(8.0) == 2
    assert preload_warm_shape_count(12.0) == 3
    assert preload_warm_shape_count(16.0) == total
    assert preload_warm_shape_count(32.0) == total
    assert preload_warm_shape_count(None) == total


def test_preload_warmup_caps_shapes_on_8gb_and_keeps_all_on_16gb(monkeypatch):
    shapes = ((160, 192), (192, 192), (224, 288), (224, 224), (288, 288))
    monkeypatch.setattr(lama_module, "INPAINT_PRELOAD_WARM_SHAPES", shapes)

    def run_for(memory_gb):
        inpainter = Inpainter()
        inpainter._prefer_dynamic = False
        session = _WarmSession()
        monkeypatch.setattr(
            lama_module,
            "detect_hardware_profile",
            lambda: {"low_memory": False, "memory_gb": memory_gb},
        )
        with patch.object(
            lama_module, "make_session", return_value=session
        ), patch.object(
            inpainter,
            "_configure_loaded_session",
            side_effect=_configure_warm_session(inpainter, session),
        ):
            inpainter.begin_preload()
            inpainter.preload()
        return len(session.run_calls)

    assert run_for(7.8) == 2
    assert run_for(16.0) == 5
