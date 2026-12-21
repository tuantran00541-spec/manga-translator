from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time

import onnxruntime as ort

from app.logging_config import logger
from app.parameters import ORT_INTER_OP_THREADS
from app.runtime_responsiveness import detect_hardware_profile, recommended_ort_intra_threads

_PROFILE_LOGGED = False


_THREAD_ENV = "MANGA_ORT_INTRA_OP_THREADS"
_CPU_ARENA_ENV = "MANGA_ORT_CPU_MEM_ARENA"
_MEM_PATTERN_ENV = "MANGA_ORT_MEM_PATTERN"
_SERIALIZE_ENV = "MANGA_ORT_SERIALIZE_INFERENCE"
_PROVIDER_ENV = "MANGA_ORT_PROVIDER"
_REQUIRE_PROVIDER_ENV = "MANGA_ORT_REQUIRE_PROVIDER"
_OPENVINO_SCOPE_ENV = "MANGA_ORT_OPENVINO_SCOPE"
_OPENVINO_THREADS_ENV = "MANGA_ORT_OPENVINO_THREADS"
_OPENVINO_STREAMS_ENV = "MANGA_ORT_OPENVINO_STREAMS"
_OPENVINO_CACHE_ENV = "MANGA_ORT_OPENVINO_CACHE_DIR"
_DIRECTML_SCOPE_ENV = "MANGA_ORT_DIRECTML_SCOPE"
_DIRECTML_DEVICE_ENV = "MANGA_ORT_DIRECTML_DEVICE_ID"
_ORT_INFERENCE_LOCK = threading.RLock()

try:
    from onnxruntime.capi.onnxruntime_pybind11_state import Fail as _OrtFail

    # Exceptions a session.run() raises for EP/runtime failures (as opposed
    # to caller bugs like bad feeds or test control-flow exceptions).
    ORT_RUN_FAILURES: tuple[type[BaseException], ...] = (_OrtFail, RuntimeError)
except Exception:  # pragma: no cover - ORT layout differs
    ORT_RUN_FAILURES = (RuntimeError,)


def _cpu_count() -> int:
    host = max(1, os.cpu_count() or 2)
    try:
        raw = open("/sys/fs/cgroup/cpu.max", "r", encoding="utf-8").read().strip().split()
        if len(raw) >= 2 and raw[0] != "max":
            quota, period = int(raw[0]), int(raw[1])
            if quota > 0 and period > 0:
                host = min(host, max(1, (quota + period - 1) // period))
    except (OSError, ValueError):
        pass
    return host


def _default_intra_op_threads() -> int:
    return recommended_ort_intra_threads(_cpu_count())


def _configured_intra_op_threads() -> int:
    raw = os.environ.get(_THREAD_ENV, "").strip()
    if not raw:
        return _default_intra_op_threads()
    try:
        value = int(raw)
    except ValueError:
        return _default_intra_op_threads()
    return max(1, value)


def _positive_env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        value = int(raw) if raw else int(default)
    except ValueError:
        value = int(default)
    return max(1, value)


def _drop_model_file_cache_hint(model_path) -> None:
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    try:
        with open(model_path, "rb") as model_file:
            os.posix_fadvise(model_file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    except (OSError, TypeError, ValueError):
        pass


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return default


def _is_ctd_model(model_path) -> bool:
    name = Path(model_path).name.lower()
    return name.startswith("ctd") or "_ctd" in name or "ctd_" in name


def _is_detector_model(model_path) -> bool:
    name = Path(model_path).name.lower()
    return "kiuyha" in name or _is_ctd_model(model_path)


def _is_lama_model(model_path) -> bool:
    return "lama" in Path(model_path).name.lower()


def _is_lama_winner_model(model_path) -> bool:
    return "lama-winner" in Path(model_path).name.lower()


def _directml_selected(model_path) -> bool:
    # CTD historically bypassed DirectML and now routes to OpenVINO/CPU only;
    # keep that boundary explicit so Windows DML auto-selection cannot capture it.
    if _is_ctd_model(model_path):
        return False
    # The LaMa winner graph runs on OpenVINO BF16 (renamed F1 graph, CPU
    # bit-identical); auto-selection must not let DirectML capture it first.
    # An explicit MANGA_ORT_PROVIDER=directml request is still honored.
    if _is_lama_winner_model(model_path) and os.environ.get(
        _PROVIDER_ENV, "auto"
    ).strip().lower() not in {"dml", "directml"}:
        return False
    provider = os.environ.get(_PROVIDER_ENV, "auto").strip().lower()
    if provider in {"cpu", "ort", "onnxruntime", "openvino", "ov"}:
        return False
    if provider not in {"auto", "dml", "directml"}:
        return False

    scope = os.environ.get(_DIRECTML_SCOPE_ENV, "all").strip().lower()
    if scope in {"", "all"}:
        return True
    if scope in {"lama", "inpaint", "inpainter"}:
        return _is_lama_model(model_path)
    if scope in {"detector", "detectors"}:
        return _is_detector_model(model_path)
    return False


def _directml_provider_entry():
    raw_dev = os.environ.get(_DIRECTML_DEVICE_ENV, "").strip()
    if raw_dev:
        try:
            dev_id = max(0, int(raw_dev))
            return ("DmlExecutionProvider", {"device_id": dev_id})
        except ValueError:
            pass
    return "DmlExecutionProvider"


def _openvino_selected(model_path) -> bool:
    provider = os.environ.get(_PROVIDER_ENV, "auto").strip().lower()
    if provider in {"cpu", "ort", "onnxruntime"}:
        return False
    if provider not in {"auto", "openvino", "ov"}:
        return False

    scope = os.environ.get(_OPENVINO_SCOPE_ENV, "detectors").strip().lower()
    if scope in {"", "all"}:
        return True
    if scope in {"detector", "detectors"}:
        # Default production scope: the three OV models (Kiuyha, CTD, LaMa).
        # LaMa ships the F1 renamed graph (slash-free tensor names), which
        # removes the ORT 1.24.1 OV-EP constant-output name bug trigger.
        return _is_detector_model(model_path) or _is_lama_model(model_path)
    if scope in {"lama", "inpaint", "inpainter"}:
        return _is_lama_model(model_path)
    return False


def _openvino_provider_options(model_path=None) -> dict[str, str]:
    if model_path is not None and (
        _is_ctd_model(model_path) or _is_lama_model(model_path)
    ):
        # LaMa OV-BF16 only pays at >=4 threads (t2 parity, t4 1.63x measured).
        default_threads = 4
    else:
        default_threads = min(2, _configured_intra_op_threads())
    threads = _positive_env_int(_OPENVINO_THREADS_ENV, default_threads)
    streams = _positive_env_int(_OPENVINO_STREAMS_ENV, 1)
    config: dict[str, dict[str, str]] = {
        "CPU": {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_PRECISION_HINT": "bf16",
            "NUM_STREAMS": str(streams),
            "INFERENCE_NUM_THREADS": str(threads),
        }
    }

    cache_dir = os.environ.get(_OPENVINO_CACHE_ENV, "").strip()
    if not cache_dir and model_path is not None and _is_lama_model(model_path):
        # Per-shape OV compile costs 13-50s; persist blobs beside the model
        # so repeat canvas shapes skip recompilation across sessions.
        cache_path = Path(model_path).resolve().parent / ".ov-cache"
        try:
            cache_path.mkdir(parents=True, exist_ok=True)
            cache_dir = str(cache_path)
        except OSError:
            cache_dir = ""
    if cache_dir:
        config["CPU"]["CACHE_DIR"] = cache_dir
        config["CPU"]["CACHE_MODE"] = "OPTIMIZE_SPEED"

    return {
        "device_type": "CPU",
        "load_config": json.dumps(config, separators=(",", ":")),
    }


def _provider_stack(model_path):
    available = set(ort.get_available_providers())

    if _directml_selected(model_path):
        if "DmlExecutionProvider" in available:
            return [_directml_provider_entry(), "CPUExecutionProvider"], "directml"
        explicit_dml = os.environ.get(_PROVIDER_ENV, "auto").strip().lower() in {
            "dml",
            "directml",
        }
        if explicit_dml and _env_flag(_REQUIRE_PROVIDER_ENV, False):
            raise RuntimeError(
                "MANGA_ORT_PROVIDER=directml requested, but "
                "DmlExecutionProvider is unavailable; "
                f"providers={sorted(available)}"
            )

    use_openvino = _openvino_selected(model_path)
    if not use_openvino:
        return ["CPUExecutionProvider"], "cpu"

    if "OpenVINOExecutionProvider" not in available:
        explicit = os.environ.get(_PROVIDER_ENV, "auto").strip().lower() in {
            "openvino",
            "ov",
        }
        if explicit and _env_flag(_REQUIRE_PROVIDER_ENV, False):
            raise RuntimeError(
                "MANGA_ORT_PROVIDER=openvino requested, but "
                "OpenVINOExecutionProvider is unavailable; "
                f"providers={sorted(available)}"
            )
        return ["CPUExecutionProvider"], "cpu"

    return [
        ("OpenVINOExecutionProvider", _openvino_provider_options(model_path)),
        "CPUExecutionProvider",
    ], "openvino"


class _SerializedSession:
    def __init__(self, session: ort.InferenceSession):
        self._session = session
        self._timing_local = threading.local()

    def run(self, *args, **kwargs):
        wait_started_at = time.perf_counter()
        with _ORT_INFERENCE_LOCK:
            lock_wait_ms = (time.perf_counter() - wait_started_at) * 1000.0
            run_started_at = time.perf_counter()
            try:
                return self._session.run(*args, **kwargs)
            finally:
                self._timing_local.value = {
                    "global_lock_wait_ms": lock_wait_ms,
                    "model_run_ms": (time.perf_counter() - run_started_at) * 1000.0,
                }

    def last_run_timing(self) -> dict[str, float]:
        timing = getattr(self._timing_local, "value", {})
        return {
            "global_lock_wait_ms": float(timing.get("global_lock_wait_ms", 0.0)),
            "model_run_ms": float(timing.get("model_run_ms", 0.0)),
        }

    def __getattr__(self, name):
        return getattr(self._session, name)


def make_session(
    model_path,
    *,
    intra_op_threads: int | None = None,
    enable_cpu_mem_arena: bool | None = None,
    enable_mem_pattern: bool | None = None,
    serialize_inference: bool | None = None,
    providers_override: list | None = None,
):
    global _PROFILE_LOGGED
    if providers_override is not None:
        providers = list(providers_override)
        backend = (
            "openvino"
            if any(
                (p[0] if isinstance(p, tuple) else p) == "OpenVINOExecutionProvider"
                for p in providers
            )
            else "directml"
            if any(
                (p[0] if isinstance(p, tuple) else p) == "DmlExecutionProvider"
                for p in providers
            )
            else "cpu"
        )
    else:
        providers, backend = _provider_stack(model_path)
    use_openvino = backend == "openvino"
    use_directml = backend == "directml"
    hw_profile = detect_hardware_profile()
    default_arena = bool(use_openvino or hw_profile["enable_cpu_mem_arena"])
    default_pattern = (
        False
        if use_directml
        else bool(use_openvino or hw_profile["enable_mem_pattern"])
    )

    opts = ort.SessionOptions()
    opts.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        if use_openvino
        else ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    opts.enable_cpu_mem_arena = (
        _env_flag(_CPU_ARENA_ENV, default_arena)
        if enable_cpu_mem_arena is None
        else bool(enable_cpu_mem_arena)
    )
    # DirectML requires mem_pattern disabled for dynamic shapes (LaMa / CTD).
    opts.enable_mem_pattern = (
        False
        if use_directml
        else (
            _env_flag(_MEM_PATTERN_ENV, default_pattern)
            if enable_mem_pattern is None
            else bool(enable_mem_pattern)
        )
    )

    if intra_op_threads is not None:
        resolved_intra = int(intra_op_threads)
    elif use_openvino and _is_lama_model(model_path) and not os.environ.get(
        _THREAD_ENV, ""
    ).strip():
        # LaMa OV-BF16 measured parity at 2 threads, 1.63x at 4; the CPU
        # fallback path keeps the hardware-profile default.
        resolved_intra = 4
    else:
        resolved_intra = _configured_intra_op_threads()
    opts.intra_op_num_threads = max(1, resolved_intra)
    opts.inter_op_num_threads = ORT_INTER_OP_THREADS

    if not _PROFILE_LOGGED:
        _PROFILE_LOGGED = True
        logger.info(
            "ORT auto hardware profile: backend={} cpu={} ram_gb={} low_mem={} -> "
            "workers={} intra_threads={} cpu_mem_arena={} mem_pattern={}",
            backend,
            hw_profile["cpu_count"],
            hw_profile["memory_gb"],
            hw_profile["low_memory"],
            hw_profile["workers"],
            opts.intra_op_num_threads,
            opts.enable_cpu_mem_arena,
            opts.enable_mem_pattern,
        )

    session = ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=providers,
    )
    try:
        active_providers = session.get_providers()
    except Exception:
        active_providers = []
    ov_config = ""
    if use_openvino:
        try:
            ov_config = str(
                session.get_provider_options()
                .get("OpenVINOExecutionProvider", {})
                .get("load_config", "")
            )
        except Exception:
            ov_config = ""
    logger.info(
        "ORT session model={} backend={} providers={} ov_load_config={}",
        Path(model_path).name,
        backend,
        active_providers,
        ov_config,
    )
    _drop_model_file_cache_hint(model_path)

    # DirectML sessions share one GPU command queue; always serialize runs
    # (ignoring CPU-oriented caller serialize_inference=False) unless explicitly
    # disabled via ORT_SERIALIZE_INFERENCE=0 to prevent native DML device races.
    should_serialize = (
        _env_flag(_SERIALIZE_ENV, True)
        if use_directml
        else (
            _env_flag(_SERIALIZE_ENV, False)
            if serialize_inference is None
            else bool(serialize_inference)
        )
    )
    return _SerializedSession(session) if should_serialize else session
