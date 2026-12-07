from app import ort_utils
from app.runtime_responsiveness import detect_hardware_profile


def test_openvino_takes_the_text_detector_and_leaves_the_varying_inputs(monkeypatch):
    monkeypatch.setenv("MANGA_ORT_PROVIDER", "openvino")
    monkeypatch.setenv("MANGA_ORT_OPENVINO_SCOPE", "detectors")
    assert ort_utils._openvino_selected("models/kiuyha-tuned-1023.onnx")
    assert not ort_utils._openvino_selected("models/ctd_seg.onnx")
    assert not ort_utils._openvino_selected("models/lama-manga-dynamic.onnx")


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

