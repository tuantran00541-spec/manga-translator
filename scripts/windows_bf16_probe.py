"""Windows BF16 detection probe for the OpenVINO precision gate.

Run on a GitHub windows-latest runner by
.github/workflows/windows-bf16-probe.yml. Exercises the real detection
chain in app.ort_utils (numpy table -> /proc/cpuinfo -> OpenVINO
OPTIMIZATION_CAPABILITIES) and creates real OV sessions for the three
production models through make_session, one inference each, timed
against the CPU EP. Writes a JSON report and exits nonzero when a
session/run fails or the detection verdicts contradict each other.

Two variants (workflow matrix):
- openvino: onnxruntime-openvino installed (installer parity).
- no-openvino: plain onnxruntime; detection must degrade to
  "undetectable" (hint bf16) and sessions must fall back to CPU.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import ort_utils  # noqa: E402

MODELS = (
    "kiuyha-tuned-nextleg.onnx",
    "ctd_seg.onnx",
    "lama-winner-a125-opset18.onnx",
)

_TYPE_MAP = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(uint8)": np.uint8,
    "tensor(bool)": bool,
}


def _reset_bf16_cache() -> None:
    ort_utils._bf16_support_cache = ort_utils._BF16_SUPPORT_UNSET


def _openvino_report() -> dict:
    report: dict = {"importable": False}
    try:
        import openvino

        report["importable"] = True
        report["version"] = str(getattr(openvino, "__version__", "unknown"))
        core = openvino.Core()
        report["available_devices"] = list(core.available_devices)
        report["cpu_full_device_name"] = str(
            core.get_property("CPU", "FULL_DEVICE_NAME")
        )
        caps = core.get_property("CPU", "OPTIMIZATION_CAPABILITIES")
        if isinstance(caps, str):
            caps = caps.replace(",", " ").split()
        report["optimization_capabilities"] = [str(c) for c in caps]
    except Exception as exc:  # noqa: BLE001 - probe reports, never hides
        report["error"] = f"{type(exc).__name__}: {exc}"
    return report


def _detection_report() -> dict:
    _reset_bf16_cache()
    features = ort_utils._numpy_cpu_features() or {}
    bf16_keys = {
        name: bool(features[name])
        for name in features
        if str(name).upper().endswith("BF16")
    }
    report = {
        "numpy_version": np.__version__,
        "numpy_bf16_keys": bf16_keys,
        "numpy_bf16_support": ort_utils._numpy_bf16_support(),
        "cpuinfo_bf16_support": ort_utils._cpuinfo_bf16_support(),
        "openvino_bf16_support": ort_utils._openvino_bf16_support(),
        "detect_bf16_support": ort_utils._detect_bf16_support(),
        "cpu_supports_bf16": ort_utils._cpu_supports_bf16(),
        "precision_hint": ort_utils._openvino_precision_hint(),
    }
    env_backup = os.environ.get(ort_utils._OPENVINO_PRECISION_ENV)
    try:
        os.environ[ort_utils._OPENVINO_PRECISION_ENV] = "fp32"
        report["hint_env_fp32"] = ort_utils._openvino_precision_hint()
        os.environ[ort_utils._OPENVINO_PRECISION_ENV] = "bf16"
        report["hint_env_bf16"] = ort_utils._openvino_precision_hint()
    finally:
        if env_backup is None:
            os.environ.pop(ort_utils._OPENVINO_PRECISION_ENV, None)
        else:
            os.environ[ort_utils._OPENVINO_PRECISION_ENV] = env_backup
    return report


def _check_detection_consistency(detection: dict, ov: dict, variant: str) -> list:
    problems = []
    if detection["hint_env_fp32"] != "f32":
        problems.append("env fp32 override did not force f32 hint")
    if detection["hint_env_bf16"] != "bf16":
        problems.append("env bf16 override did not force bf16 hint")
    caps = {c.upper() for c in ov.get("optimization_capabilities", [])}
    if ov.get("importable") and caps:
        expected = "BF16" in caps
        if detection["openvino_bf16_support"] is not expected:
            problems.append(
                f"openvino verdict {detection['openvino_bf16_support']} "
                f"contradicts capabilities {sorted(caps)}"
            )
        if detection["numpy_bf16_support"] is None and (
            detection["detect_bf16_support"] is not expected
        ):
            problems.append("detect chain did not reach the OpenVINO verdict")
    if variant == "no-openvino":
        if ov.get("importable"):
            problems.append("no-openvino variant unexpectedly imports openvino")
        if detection["openvino_bf16_support"] is not None:
            problems.append("no-openvino verdict must be None (undetectable)")
    verdict = detection["cpu_supports_bf16"]
    expected_hint = "f32" if verdict is False else "bf16"
    if detection["precision_hint"] != expected_hint:
        problems.append(
            f"hint {detection['precision_hint']} != expected {expected_hint} "
            f"for verdict {verdict}"
        )
    return problems


def _dynamic_dim(model_name: str, input_name: str, index: int, rank: int) -> int:
    if rank == 4:
        if index == 0:
            return 1
        if index == 1:
            return 1 if "mask" in input_name.lower() else 3
        if "kiuyha" in model_name:
            return 640
        if model_name.startswith("ctd"):
            return 512
        return 256
    return 1


def _build_feeds(session, model_name: str) -> dict:
    rng = np.random.default_rng(20261221)
    feeds = {}
    for inp in session.get_inputs():
        shape = []
        for index, dim in enumerate(inp.shape):
            if isinstance(dim, int) and dim > 0:
                shape.append(dim)
            else:
                shape.append(_dynamic_dim(model_name, inp.name, index, len(inp.shape)))
        dtype = _TYPE_MAP.get(inp.type, np.float32)
        if np.issubdtype(dtype, np.floating):
            feeds[inp.name] = rng.random(shape, dtype=np.float32).astype(dtype)
        elif dtype is bool:
            feeds[inp.name] = np.zeros(shape, dtype=bool)
        else:
            feeds[inp.name] = np.zeros(shape, dtype=dtype)
    return feeds


def _run_timed(session, feeds: dict) -> tuple[list, float]:
    outputs = session.run(None, feeds)  # warmup + correctness
    times = []
    for _ in range(3):
        started = time.perf_counter()
        outputs = session.run(None, feeds)
        times.append(time.perf_counter() - started)
    return outputs, float(statistics.median(times))


def _outputs_finite(outputs: list) -> bool:
    for out in outputs:
        arr = np.asarray(out)
        if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
            return False
    return True


def _mean_abs_diff(left: list, right: list) -> float | None:
    if len(left) != len(right):
        return None
    diffs = []
    for a, b in zip(left, right):
        aa, bb = np.asarray(a), np.asarray(b)
        if aa.shape != bb.shape:
            return None
        if np.issubdtype(aa.dtype, np.floating):
            diffs.append(float(np.mean(np.abs(aa.astype(np.float64) - bb))))
    return float(np.mean(diffs)) if diffs else None


def _probe_model(model_path: Path, variant: str) -> dict:
    entry: dict = {"model": model_path.name, "exists": model_path.is_file()}
    if not entry["exists"]:
        entry["error"] = "model file missing"
        return entry
    started = time.perf_counter()
    session = ort_utils.make_session(model_path)
    entry["session_create_s"] = round(time.perf_counter() - started, 3)
    entry["providers"] = list(session.get_providers())
    try:
        entry["provider_options"] = {
            k: dict(v) for k, v in session.get_provider_options().items()
        }
    except Exception as exc:  # noqa: BLE001
        entry["provider_options_error"] = f"{type(exc).__name__}: {exc}"
    feeds = _build_feeds(session, model_path.name)
    entry["feed_shapes"] = {k: list(v.shape) for k, v in feeds.items()}
    outputs, median_s = _run_timed(session, feeds)
    entry["run_median_s"] = round(median_s, 4)
    entry["output_shapes"] = [list(np.asarray(o).shape) for o in outputs]
    entry["outputs_finite"] = _outputs_finite(outputs)

    cpu_session = ort_utils.make_session(
        model_path, providers_override=["CPUExecutionProvider"]
    )
    cpu_outputs, cpu_median_s = _run_timed(cpu_session, feeds)
    entry["cpu_run_median_s"] = round(cpu_median_s, 4)
    entry["cpu_outputs_finite"] = _outputs_finite(cpu_outputs)
    entry["mean_abs_diff_vs_cpu"] = _mean_abs_diff(outputs, cpu_outputs)
    if cpu_median_s > 0:
        entry["speedup_vs_cpu"] = round(cpu_median_s / median_s, 3)
    if variant == "openvino" and "OpenVINOExecutionProvider" not in entry["providers"]:
        entry["error"] = "OpenVINO EP not active in openvino variant"
    if variant == "no-openvino" and entry["providers"] != ["CPUExecutionProvider"]:
        entry["error"] = f"expected CPU-only fallback, got {entry['providers']}"
    if not entry["outputs_finite"]:
        entry["error"] = "non-finite outputs"
    return entry


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    report: dict = {
        "variant": args.variant,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "ort_version": ort.__version__,
        "ort_available_providers": list(ort.get_available_providers()),
    }
    report["openvino"] = _openvino_report()
    report["detection"] = _detection_report()
    problems = _check_detection_consistency(
        report["detection"], report["openvino"], args.variant
    )
    models_dir = Path(__file__).resolve().parent.parent / "models"
    report["models"] = []
    for name in MODELS:
        try:
            entry = _probe_model(models_dir / name, args.variant)
        except Exception as exc:  # noqa: BLE001 - record and fail loudly
            entry = {"model": name, "error": f"{type(exc).__name__}: {exc}"}
        report["models"].append(entry)
        if entry.get("error"):
            problems.append(f"{name}: {entry['error']}")
    report["problems"] = problems
    report["verdict"] = "FAIL" if problems else "PASS"

    out_path = Path(args.out)
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))
    print(f"RESULT: variant={args.variant} verdict={report['verdict']}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
