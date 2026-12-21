import json

from app import ort_utils
from app.runtime_responsiveness import detect_hardware_profile


def test_openvino_takes_the_production_models_under_default_scope(monkeypatch):
    monkeypatch.setenv("MANGA_ORT_PROVIDER", "openvino")
    monkeypatch.setenv("MANGA_ORT_OPENVINO_SCOPE", "detectors")
    assert ort_utils._openvino_selected("models/kiuyha-tuned-1023.onnx")
    assert ort_utils._openvino_selected("models/ctd_seg.onnx")
    assert ort_utils._openvino_selected("models/lama-winner-a125-opset18.onnx")

    monkeypatch.setenv("MANGA_ORT_OPENVINO_SCOPE", "all")
    assert ort_utils._openvino_selected("models/lama-winner-a125-opset18.onnx")

    monkeypatch.setenv("MANGA_ORT_OPENVINO_SCOPE", "lama")
    assert ort_utils._openvino_selected("models/lama-winner-a125-opset18.onnx")
    assert not ort_utils._openvino_selected("models/kiuyha-tuned-1023.onnx")


def test_openvino_scope_production_is_the_default_and_detectors_stays_an_alias(
    monkeypatch,
):
    monkeypatch.setenv("MANGA_ORT_PROVIDER", "openvino")
    monkeypatch.delenv("MANGA_ORT_OPENVINO_SCOPE", raising=False)
    # Default scope covers the three production OV models (Kiuyha, CTD, LaMa).
    assert ort_utils._openvino_selected("models/kiuyha-tuned-1023.onnx")
    assert ort_utils._openvino_selected("models/ctd_seg.onnx")
    assert ort_utils._openvino_selected("models/lama-winner-a125-opset18.onnx")

    monkeypatch.setenv("MANGA_ORT_OPENVINO_SCOPE", "production")
    assert ort_utils._openvino_selected("models/kiuyha-tuned-1023.onnx")
    assert ort_utils._openvino_selected("models/ctd_seg.onnx")
    assert ort_utils._openvino_selected("models/lama-winner-a125-opset18.onnx")


def test_openvino_never_selects_the_known_old_dynamic_lama_graph(monkeypatch):
    # lama-manga-dynamic.onnx is a pre-F1 graph whose slash-named constants
    # trip the ORT 1.24.1 OV-EP output-names mismatch on the first run; it
    # must go straight to CPU instead of failing once per process.
    monkeypatch.setenv("MANGA_ORT_PROVIDER", "openvino")
    for scope in ("production", "detectors", "all", "lama"):
        monkeypatch.setenv("MANGA_ORT_OPENVINO_SCOPE", scope)
        assert not ort_utils._openvino_selected("models/lama-manga-dynamic.onnx")
    monkeypatch.delenv("MANGA_ORT_OPENVINO_SCOPE", raising=False)
    assert not ort_utils._openvino_selected("models/lama-manga-dynamic.onnx")


def test_lama_openvino_options_use_four_threads_and_a_cache_dir(monkeypatch):
    monkeypatch.delenv("MANGA_ORT_OPENVINO_THREADS", raising=False)
    monkeypatch.delenv("MANGA_ORT_OPENVINO_CACHE_DIR", raising=False)
    monkeypatch.delenv("MANGA_ORT_OPENVINO_PRECISION", raising=False)
    monkeypatch.setattr(ort_utils, "_cpu_supports_bf16", lambda: True)

    lama = json.loads(
        ort_utils._openvino_provider_options("models/lama-winner-a125-opset18.onnx")[
            "load_config"
        ]
    )["CPU"]

    assert lama["INFERENCE_PRECISION_HINT"] == "bf16"
    assert lama["INFERENCE_NUM_THREADS"] == "4"
    assert lama["CACHE_DIR"].endswith(".ov-cache")

    monkeypatch.setenv("MANGA_ORT_OPENVINO_CACHE_DIR", "/tmp/custom-ov-cache")
    lama_env = json.loads(
        ort_utils._openvino_provider_options("models/lama-winner-a125-opset18.onnx")[
            "load_config"
        ]
    )["CPU"]
    assert lama_env["CACHE_DIR"] == "/tmp/custom-ov-cache"


def test_lama_winner_provider_stack_prefers_openvino_over_directml(monkeypatch):
    monkeypatch.setenv("MANGA_ORT_PROVIDER", "auto")
    monkeypatch.delenv("MANGA_ORT_OPENVINO_SCOPE", raising=False)
    monkeypatch.delenv("MANGA_ORT_DIRECTML_SCOPE", raising=False)
    monkeypatch.setattr(
        ort_utils.ort,
        "get_available_providers",
        lambda: [
            "DmlExecutionProvider",
            "OpenVINOExecutionProvider",
            "CPUExecutionProvider",
        ],
    )

    providers, backend = ort_utils._provider_stack(
        "models/lama-winner-a125-opset18.onnx"
    )

    assert backend == "openvino"
    assert providers[0][0] == "OpenVINOExecutionProvider"
    assert providers[1] == "CPUExecutionProvider"
    assert not ort_utils._directml_selected("models/lama-winner-a125-opset18.onnx")

    # An explicit DirectML request is still honored for the winner graph.
    monkeypatch.setenv("MANGA_ORT_PROVIDER", "directml")
    assert ort_utils._directml_selected("models/lama-winner-a125-opset18.onnx")


def test_lama_falls_back_to_cpu_when_openvino_is_unavailable(monkeypatch):
    monkeypatch.setenv("MANGA_ORT_PROVIDER", "openvino")
    monkeypatch.delenv("MANGA_ORT_REQUIRE_PROVIDER", raising=False)
    monkeypatch.setattr(
        ort_utils.ort,
        "get_available_providers",
        lambda: ["CPUExecutionProvider"],
    )

    providers, backend = ort_utils._provider_stack(
        "models/lama-winner-a125-opset18.onnx"
    )

    assert backend == "cpu"
    assert providers == ["CPUExecutionProvider"]


def test_openvino_bf16_options_use_detector_thread_defaults(monkeypatch):
    monkeypatch.delenv("MANGA_ORT_OPENVINO_THREADS", raising=False)
    monkeypatch.delenv("MANGA_ORT_OPENVINO_PRECISION", raising=False)
    monkeypatch.setattr(ort_utils, "_cpu_supports_bf16", lambda: True)

    kiuyha = json.loads(
        ort_utils._openvino_provider_options("models/kiuyha-tuned-nextleg.onnx")[
            "load_config"
        ]
    )["CPU"]
    ctd = json.loads(
        ort_utils._openvino_provider_options("models/ctd_seg.onnx")["load_config"]
    )["CPU"]

    assert kiuyha["INFERENCE_PRECISION_HINT"] == "bf16"
    assert kiuyha["INFERENCE_NUM_THREADS"] == "2"
    assert ctd["INFERENCE_PRECISION_HINT"] == "bf16"
    assert ctd["INFERENCE_NUM_THREADS"] == "4"


def test_ctd_provider_stack_prefers_openvino_and_never_directml(monkeypatch):
    monkeypatch.setenv("MANGA_ORT_PROVIDER", "auto")
    monkeypatch.delenv("MANGA_ORT_OPENVINO_SCOPE", raising=False)
    monkeypatch.delenv("MANGA_ORT_OPENVINO_THREADS", raising=False)
    monkeypatch.delenv("MANGA_ORT_OPENVINO_PRECISION", raising=False)
    monkeypatch.setattr(ort_utils, "_cpu_supports_bf16", lambda: True)
    monkeypatch.setattr(
        ort_utils.ort,
        "get_available_providers",
        lambda: [
            "DmlExecutionProvider",
            "OpenVINOExecutionProvider",
            "CPUExecutionProvider",
        ],
    )

    providers, backend = ort_utils._provider_stack("models/ctd_seg.onnx")

    assert backend == "openvino"
    assert providers[0][0] == "OpenVINOExecutionProvider"
    assert providers[1] == "CPUExecutionProvider"
    config = json.loads(providers[0][1]["load_config"])["CPU"]
    assert config["INFERENCE_PRECISION_HINT"] == "bf16"
    assert config["INFERENCE_NUM_THREADS"] == "4"
    assert not ort_utils._directml_selected("models/ctd_seg.onnx")


def test_hardware_auto_profile_enables_arena_on_desktop_and_protects_low_ram():
    # 12-thread / 16 GiB desktop -> 2 workers x 6 ORT threads, arena + pattern ON
    desktop = detect_hardware_profile(cpu_count=12, mem_bytes=16 * 1024**3)
    assert desktop["low_memory"] is False
    assert desktop["workers"] == 2
    assert desktop["ort_intra_op_threads"] == 6
    assert desktop["enable_cpu_mem_arena"] is True
    assert desktop["enable_mem_pattern"] is True

    # Tight 4 GiB container / low-RAM laptop -> arena + pattern OFF to stay OOM-safe
    tight = detect_hardware_profile(cpu_count=4, mem_bytes=4 * 1024**3)
    assert tight["low_memory"] is True
    assert tight["workers"] == 2
    assert tight["ort_intra_op_threads"] == 2
    assert tight["enable_cpu_mem_arena"] is False
    assert tight["enable_mem_pattern"] is False

    # 16-thread / 32 GiB workstation -> 4 workers x 4 threads
    workstation = detect_hardware_profile(cpu_count=16, mem_bytes=32 * 1024**3)
    assert workstation["workers"] == 4
    assert workstation["ort_intra_op_threads"] == 4
    assert workstation["workers"] * workstation["ort_intra_op_threads"] <= 16


def test_directml_auto_selection_and_scope(monkeypatch):
    monkeypatch.setenv("MANGA_ORT_PROVIDER", "auto")
    monkeypatch.delenv("MANGA_ORT_DIRECTML_SCOPE", raising=False)
    monkeypatch.setattr(
        ort_utils.ort,
        "get_available_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    providers, backend = ort_utils._provider_stack("models/lama-manga-dynamic.onnx")
    assert backend == "directml"
    assert providers == ["DmlExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setenv("MANGA_ORT_DIRECTML_SCOPE", "lama")
    assert ort_utils._directml_selected("models/lama-manga-dynamic.onnx")
    assert not ort_utils._directml_selected("models/kiuyha-tuned-1023.onnx")

    # CPU override disables DirectML cleanly
    monkeypatch.setenv("MANGA_ORT_PROVIDER", "cpu")
    providers_cpu, backend_cpu = ort_utils._provider_stack("models/lama-manga-dynamic.onnx")
    assert backend_cpu == "cpu"
    assert providers_cpu == ["CPUExecutionProvider"]


def test_directml_fallback_when_unavailable(monkeypatch):
    monkeypatch.setenv("MANGA_ORT_PROVIDER", "auto")
    monkeypatch.setattr(
        ort_utils.ort,
        "get_available_providers",
        lambda: ["CPUExecutionProvider"],
    )
    providers, backend = ort_utils._provider_stack("models/lama-manga-dynamic.onnx")
    assert backend == "cpu"
    assert providers == ["CPUExecutionProvider"]



def _ov_precision(monkeypatch, model="models/ctd_seg.onnx"):
    return json.loads(ort_utils._openvino_provider_options(model)["load_config"])[
        "CPU"
    ]["INFERENCE_PRECISION_HINT"]


def test_bf16_hint_is_gated_on_cpu_capability(monkeypatch):
    monkeypatch.delenv("MANGA_ORT_OPENVINO_PRECISION", raising=False)

    monkeypatch.setattr(ort_utils, "_cpu_supports_bf16", lambda: True)
    assert _ov_precision(monkeypatch) == "bf16"

    # A CPU without BF16 (no AVX512-BF16 / AMX-BF16) must not get the bf16
    # hint: OpenVINO stays on the fp32 precision path instead.
    monkeypatch.setattr(ort_utils, "_cpu_supports_bf16", lambda: False)
    assert _ov_precision(monkeypatch) == "f32"
    assert _ov_precision(monkeypatch, "models/kiuyha-tuned-1023.onnx") == "f32"
    assert _ov_precision(monkeypatch, "models/lama-winner-a125-opset18.onnx") == "f32"


def test_bf16_precision_env_override_forces_the_hint(monkeypatch):
    monkeypatch.setattr(ort_utils, "_cpu_supports_bf16", lambda: False)
    monkeypatch.setenv("MANGA_ORT_OPENVINO_PRECISION", "bf16")
    assert _ov_precision(monkeypatch) == "bf16"

    monkeypatch.setattr(ort_utils, "_cpu_supports_bf16", lambda: True)
    monkeypatch.setenv("MANGA_ORT_OPENVINO_PRECISION", "fp32")
    assert _ov_precision(monkeypatch) == "f32"
    monkeypatch.setenv("MANGA_ORT_OPENVINO_PRECISION", "f32")
    assert _ov_precision(monkeypatch) == "f32"

    # Unknown values fall back to capability detection.
    monkeypatch.setenv("MANGA_ORT_OPENVINO_PRECISION", "auto")
    assert _ov_precision(monkeypatch) == "bf16"
    monkeypatch.setenv("MANGA_ORT_OPENVINO_PRECISION", "bogus")
    assert _ov_precision(monkeypatch) == "bf16"


def test_bf16_detection_reads_cpuinfo_flags(monkeypatch, tmp_path):
    incapable = tmp_path / "cpuinfo_no_bf16"
    incapable.write_text(
        "processor\t: 0\nflags\t\t: fpu vme de pse avx avx2 avx512f\n",
        encoding="utf-8",
    )
    capable = tmp_path / "cpuinfo_bf16"
    capable.write_text(
        "processor\t: 0\nflags\t\t: fpu avx512f avx512_bf16 amx_bf16\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(ort_utils, "_numpy_bf16_support", lambda: None)
    monkeypatch.setattr(ort_utils, "_CPUINFO_PATH", incapable)
    assert ort_utils._detect_bf16_support() is False

    monkeypatch.setattr(ort_utils, "_CPUINFO_PATH", capable)
    assert ort_utils._detect_bf16_support() is True

    # No readable cpuinfo and no numpy verdict -> undetectable, not incapable.
    monkeypatch.setattr(ort_utils, "_CPUINFO_PATH", tmp_path / "missing")
    assert ort_utils._detect_bf16_support() is None


def test_bf16_detection_prefers_the_numpy_cpu_feature_verdict(monkeypatch):
    monkeypatch.setattr(ort_utils, "_numpy_bf16_support", lambda: False)
    assert ort_utils._detect_bf16_support() is False
    monkeypatch.setattr(ort_utils, "_numpy_bf16_support", lambda: True)
    assert ort_utils._detect_bf16_support() is True


def test_undetectable_bf16_support_keeps_the_bf16_hint(monkeypatch):
    # When capability cannot be probed at all, keep the historical hint;
    # the OpenVINO CPU plugin itself executes FP32 where BF16 is absent.
    monkeypatch.delenv("MANGA_ORT_OPENVINO_PRECISION", raising=False)
    monkeypatch.setattr(ort_utils, "_cpu_supports_bf16", lambda: None)
    assert _ov_precision(monkeypatch) == "bf16"


def test_permanent_run_failure_classification():
    classify = ort_utils.is_permanent_ort_run_failure

    # The proven OV-EP graph rejection pins CPU permanently.
    assert classify(
        RuntimeError("Output names mismatch between OpenVINO and ONNX")
    )
    assert classify(RuntimeError("kernel not implemented for this EP"))
    assert classify(RuntimeError("unsupported operation type"))

    # Transient pressure must not pin CPU for the whole process.
    assert not classify(MemoryError("out of memory"))
    assert not classify(RuntimeError("std::bad_alloc"))
    assert not classify(RuntimeError("Failed to allocate memory for output"))
    assert not classify(RuntimeError("some unexplained runtime hiccup"))


def test_ort_fail_is_permanent_unless_it_reports_allocation_pressure():
    fail_cls = getattr(ort_utils, "_OrtFail", None)
    if fail_cls is None:
        return
    try:
        graph_fail = fail_cls("graph rejected by EP")
        oom_fail = fail_cls("Failed to allocate memory: bad_alloc")
    except Exception:
        return
    assert ort_utils.is_permanent_ort_run_failure(graph_fail)
    assert not ort_utils.is_permanent_ort_run_failure(oom_fail)


class _CapturedSession:
    def __init__(self, captured):
        self._captured = captured

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def get_provider_options(self):
        return {}


def _capture_make_session(monkeypatch, *, low_memory):
    captured = {}

    def fake_inference_session(model_path, sess_options=None, providers=None):
        captured["model_path"] = str(model_path)
        captured["opts"] = sess_options
        captured["providers"] = providers
        return _CapturedSession(captured)

    monkeypatch.setattr(ort_utils.ort, "InferenceSession", fake_inference_session)
    monkeypatch.setattr(
        ort_utils.ort, "get_available_providers", lambda: ["CPUExecutionProvider"]
    )
    monkeypatch.setattr(ort_utils, "_configured_intra_op_threads", lambda: 3)
    monkeypatch.setattr(
        ort_utils,
        "detect_hardware_profile",
        lambda: {
            "cpu_count": 8,
            "memory_gb": 4.0 if low_memory else 16.0,
            "low_memory": low_memory,
            "workers": 2,
            "enable_cpu_mem_arena": not low_memory,
            "enable_mem_pattern": not low_memory,
        },
    )
    monkeypatch.delenv("MANGA_ORT_CPU_MEM_ARENA", raising=False)
    monkeypatch.delenv("MANGA_ORT_MEM_PATTERN", raising=False)
    monkeypatch.setenv("MANGA_ORT_PROVIDER", "cpu")
    ort_utils.make_session("models/ctd_seg.onnx")
    return captured


def test_ctd_cpu_session_config_matches_the_pre_make_session_values(monkeypatch):
    # Before CTD moved to make_session (7b11565) its raw session pinned:
    # ORT_ENABLE_ALL, arena+mem-pattern True, intra=configured, inter_op=1,
    # CPUExecutionProvider only. The make_session CPU path must keep that
    # config on a normal-memory machine.
    captured = _capture_make_session(monkeypatch, low_memory=False)
    opts = captured["opts"]
    assert captured["providers"] == ["CPUExecutionProvider"]
    assert opts.graph_optimization_level == ort_utils.ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    assert opts.execution_mode == ort_utils.ort.ExecutionMode.ORT_SEQUENTIAL
    assert opts.enable_cpu_mem_arena is True
    assert opts.enable_mem_pattern is True
    assert opts.intra_op_num_threads == 3
    assert opts.inter_op_num_threads == 1


def test_ctd_cpu_session_config_protects_low_memory_machines(monkeypatch):
    # The one deliberate divergence from the old raw CTD session: on a
    # low-memory machine the hardware profile turns arena + mem-pattern
    # off (OOM protection shared by every model), where the old CTD code
    # hardcoded them on.
    captured = _capture_make_session(monkeypatch, low_memory=True)
    opts = captured["opts"]
    assert opts.enable_cpu_mem_arena is False
    assert opts.enable_mem_pattern is False
    assert opts.inter_op_num_threads == 1
    assert opts.intra_op_num_threads == 3
