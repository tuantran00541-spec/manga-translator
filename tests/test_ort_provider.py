import json

from app import ort_utils
from app.runtime_responsiveness import detect_hardware_profile


def test_openvino_takes_the_production_models_under_default_scope(monkeypatch):
    monkeypatch.setenv("MANGA_ORT_PROVIDER", "openvino")
    monkeypatch.setenv("MANGA_ORT_OPENVINO_SCOPE", "detectors")
    assert ort_utils._openvino_selected("models/kiuyha-tuned-1023.onnx")
    assert ort_utils._openvino_selected("models/ctd_seg.onnx")
    assert ort_utils._openvino_selected("models/lama-winner-a125-opset18.onnx")
    assert ort_utils._openvino_selected("models/lama-manga-dynamic.onnx")

    monkeypatch.setenv("MANGA_ORT_OPENVINO_SCOPE", "all")
    assert ort_utils._openvino_selected("models/lama-winner-a125-opset18.onnx")

    monkeypatch.setenv("MANGA_ORT_OPENVINO_SCOPE", "lama")
    assert ort_utils._openvino_selected("models/lama-winner-a125-opset18.onnx")
    assert not ort_utils._openvino_selected("models/kiuyha-tuned-1023.onnx")


def test_lama_openvino_options_use_four_threads_and_a_cache_dir(monkeypatch):
    monkeypatch.delenv("MANGA_ORT_OPENVINO_THREADS", raising=False)
    monkeypatch.delenv("MANGA_ORT_OPENVINO_CACHE_DIR", raising=False)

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

