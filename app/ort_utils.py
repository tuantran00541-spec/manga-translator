from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time

import onnxruntime as ort

from app.logging_config import logger
from app.parameters import ORT_INTER_OP_THREADS
from app.runtime_responsiveness import (
    ORT_THREAD_HEADROOM_ENV,
    detect_hardware_profile,
    recommended_ort_intra_threads,
)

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
_OPENVINO_PRECISION_ENV = "MANGA_ORT_OPENVINO_PRECISION"
_CPU_FALLBACK_ENV = "MANGA_ORT_DETECTOR_CPU_FALLBACK"
_TRANSIENT_CPU_COOLDOWN_SECONDS = 120.0
_DIRECTML_SCOPE_ENV = "MANGA_ORT_DIRECTML_SCOPE"
_DIRECTML_DEVICE_ENV = "MANGA_ORT_DIRECTML_DEVICE_ID"
_ORT_INFERENCE_LOCK = threading.RLock()

try:
    from onnxruntime.capi import onnxruntime_pybind11_state as _ort_state

    _OrtFail = getattr(_ort_state, "Fail", None)
    # ORT's pybind exceptions (Fail, RuntimeException, EPFail,
    # InvalidGraph, ...) inherit Exception directly, not RuntimeError,
    # so the run-failure tuple must gather every exception class the
    # pybind state module registers or typed EP failures escape the
    # recovery path entirely.
    _ORT_EXCEPTION_TYPES = tuple(
        sorted(
            {
                value
                for value in vars(_ort_state).values()
                if isinstance(value, type) and issubclass(value, Exception)
            },
            key=lambda cls: cls.__name__,
        )
    )
    _ORT_PERMANENT_EXCEPTION_TYPES = tuple(
        cls
        for cls in (
            getattr(_ort_state, "InvalidGraph", None),
            getattr(_ort_state, "NotImplemented", None),
        )
        if isinstance(cls, type)
    )

    # Exceptions a session.run() raises for EP/runtime failures (as opposed
    # to caller bugs like bad feeds or test control-flow exceptions).
    ORT_RUN_FAILURES: tuple[type[BaseException], ...] = (
        *_ORT_EXCEPTION_TYPES,
        RuntimeError,
    )
except Exception:  # pragma: no cover - ORT layout differs
    _OrtFail = None
    _ORT_PERMANENT_EXCEPTION_TYPES = ()
    ORT_RUN_FAILURES = (RuntimeError,)

# Message fragments marking a run failure as transient pressure (memory
# exhaustion clears; the graph/EP combination itself is fine).
_TRANSIENT_RUN_FAILURE_MARKERS = (
    "bad_alloc",
    "out of memory",
    "failed to allocate",
    "cannot allocate",
    "allocation failed",
    "memory allocation",
    "not enough memory",
)

# Message fragments marking a run failure as a graph/EP incompatibility
# that will recur on every run with this provider (the proven case is the
# ORT 1.24.1 OV-EP output-names mismatch on slash-named graphs).
_PERMANENT_RUN_FAILURE_MARKERS = (
    "output names mismatch",
    "output-names mismatch",
    "invalid graph",
    "graph rejected",
    "not implemented",
    "unsupported",
    "failed to compile",
    "compilation failed",
)


def is_permanent_ort_run_failure(exc: BaseException) -> bool:
    """True when a session.run() failure will recur on this provider.

    Permanent failures (EP/graph rejection, proven by a typed
    InvalidGraph/NotImplemented or a graph/EP marker in the message)
    justify pinning the CPU provider for the process. Everything else
    — allocation pressure, unexplained RuntimeErrors, and Fails with
    no graph/EP marker (device reset, EP hiccup) — is transient: the
    caller rebuilds on CPU for now but retries the preferred provider
    after a bounded cooldown instead of losing it for the whole
    session.
    """
    if isinstance(exc, MemoryError):
        return False
    message = str(exc).lower()
    if any(marker in message for marker in _TRANSIENT_RUN_FAILURE_MARKERS):
        return False
    if _ORT_PERMANENT_EXCEPTION_TYPES and isinstance(
        exc, _ORT_PERMANENT_EXCEPTION_TYPES
    ):
        return True
    return any(marker in message for marker in _PERMANENT_RUN_FAILURE_MARKERS)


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


def _user_configured_intra_op_threads() -> int | None:
    """Thread count the user set explicitly, or None.

    Startup headroom (configure_local_cpu_headroom) writes the thread
    env before any session exists and records its value in
    ORT_THREAD_HEADROOM_ENV; a env value equal to that marker is a
    headroom default, not a user choice, and must not override
    per-model defaults such as LaMa OV's 4 threads.
    """
    raw = os.environ.get(_THREAD_ENV, "").strip()
    if not raw or raw == os.environ.get(ORT_THREAD_HEADROOM_ENV, "").strip():
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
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


# Pre-F1 LaMa winner graph (md5 f6066a53..., 206,029,393 bytes): its
# slash-named constants (10k+ '/' tensor names, e.g.
# 'generator/Constant') trip the ORT 1.24.1 OV-EP output-names mismatch
# at the first run. The exclusion follows the graph content, not the
# filename: the pinned lama-manga-dynamic.onnx fallback (sha256
# de31ffa5... in scripts/install.py) runs fine on OV, while the bad
# graph stays excluded whatever it is renamed to.
_OV_INCOMPATIBLE_LAMA_MD5S = frozenset({"f6066a53e9907c2a4b2284ac71b69cde"})

# Verdicts keyed by (resolved path, mtime_ns, size) so the ~200 MB
# graph is hashed once per file version, not per session creation.
_ov_lama_hash_cache: dict[tuple[str, int, int], bool] = {}


def _is_ov_incompatible_lama_graph(model_path) -> bool:
    if not _is_lama_model(model_path):
        return False
    path = Path(model_path)
    try:
        stat = path.stat()
    except OSError:
        # Unreadable/missing file: cannot be proven bad. Selection
        # proceeds; the runtime CPU fallback covers a bad graph.
        return False
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    cached = _ov_lama_hash_cache.get(key)
    if cached is not None:
        return cached
    import hashlib

    digest = hashlib.md5(usedforsecurity=False)
    try:
        with path.open("rb") as model_file:
            for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return False
    incompatible = digest.hexdigest() in _OV_INCOMPATIBLE_LAMA_MD5S
    _ov_lama_hash_cache[key] = incompatible
    return incompatible


_CPUINFO_PATH = Path("/proc/cpuinfo")
_BF16_CPUINFO_FLAGS = frozenset({"avx512_bf16", "amx_bf16", "bf16"})
_BF16_SUPPORT_UNSET = object()
_bf16_support_cache = _BF16_SUPPORT_UNSET


def _numpy_cpu_features() -> dict | None:
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as features
    except Exception:
        try:
            from numpy.core._multiarray_umath import __cpu_features__ as features
        except Exception:
            return None
    return features if isinstance(features, dict) and features else None


def _numpy_bf16_support() -> bool | None:
    """BF16 verdict from numpy's CPUID feature table, or None if unknown.

    A present BF16 key (AVX512BF16 / AMX_BF16 on x86, BF16 on ARM) is
    conclusive either way. A table with no BF16 key at all — numpy
    builds whose fixed x86 feature list has no BF16 enum — is
    inconclusive, not incapable: returning False there would pin every
    such machine to the f32 hint and never reach the cpuinfo/OpenVINO
    probes below.
    """
    features = _numpy_cpu_features()
    if features is None:
        return None
    bf16_keys = [
        name for name in features if str(name).upper().endswith("BF16")
    ]
    if not bf16_keys:
        return None
    return any(bool(features[name]) for name in bf16_keys)


def _openvino_bf16_support() -> bool | None:
    """BF16 verdict from the OpenVINO CPU plugin, or None if unavailable.

    OPTIMIZATION_CAPABILITIES reflects the actual hardware (BF16 only
    with AVX512-BF16/AMX), which makes this the real CPUID-grade probe
    on Windows, where /proc/cpuinfo does not exist.
    """
    try:
        import openvino

        capabilities = openvino.Core().get_property(
            "CPU", "OPTIMIZATION_CAPABILITIES"
        )
    except Exception:
        return None
    if isinstance(capabilities, str):
        capabilities = capabilities.replace(",", " ").split()
    try:
        return "BF16" in {str(cap).upper() for cap in capabilities}
    except TypeError:
        return None


def _cpuinfo_bf16_support() -> bool | None:
    """BF16 verdict from /proc/cpuinfo flags (Linux), or None if unreadable."""
    try:
        text = _CPUINFO_PATH.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip().lower() in {"flags", "features"}:
            return bool(_BF16_CPUINFO_FLAGS & set(value.lower().split()))
    return None


def _detect_bf16_support() -> bool | None:
    verdict = _numpy_bf16_support()
    if verdict is not None:
        return verdict
    verdict = _cpuinfo_bf16_support()
    if verdict is not None:
        return verdict
    return _openvino_bf16_support()


def _cpu_supports_bf16() -> bool | None:
    """Cached BF16 capability: True/False when probed, None if undetectable."""
    global _bf16_support_cache
    if _bf16_support_cache is _BF16_SUPPORT_UNSET:
        _bf16_support_cache = _detect_bf16_support()
    return _bf16_support_cache


def _openvino_precision_hint() -> str:
    """INFERENCE_PRECISION_HINT for OV sessions, gated on BF16 support.

    MANGA_ORT_OPENVINO_PRECISION forces bf16/fp32; otherwise a CPU probed
    without BF16 (no AVX512-BF16 / AMX-BF16) gets the f32 hint so OV runs
    its fp32 path, while capable and undetectable CPUs keep bf16 (the OV
    CPU plugin itself executes FP32 where BF16 hardware is absent).
    """
    override = os.environ.get(_OPENVINO_PRECISION_ENV, "").strip().lower()
    if override == "bf16":
        return "bf16"
    if override in {"fp32", "f32"}:
        return "f32"
    return "f32" if _cpu_supports_bf16() is False else "bf16"


def _directml_selected(model_path) -> bool:
    # CTD historically bypassed DirectML and now routes to OpenVINO/CPU only;
    # keep that boundary explicit so Windows DML auto-selection cannot capture it.
    if _is_ctd_model(model_path):
        return False
    # The LaMa winner graph runs on OpenVINO BF16 (renamed F1 graph, CPU
    # bit-identical); auto-selection must not let DirectML capture it
    # first — but only when OpenVINO is actually available. On a
    # DirectML-only wheel (onnxruntime-directml) excluding DML here
    # would silently drop the winner to CPU. An explicit
    # MANGA_ORT_PROVIDER=directml request is still honored.
    if _is_lama_winner_model(model_path) and os.environ.get(
        _PROVIDER_ENV, "auto"
    ).strip().lower() not in {"dml", "directml"}:
        try:
            openvino_available = (
                "OpenVINOExecutionProvider" in ort.get_available_providers()
            )
        except Exception:
            openvino_available = False
        if openvino_available:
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
    # The known-bad pre-F1 LaMa graph provably fails on OV (see
    # _OV_INCOMPATIBLE_LAMA_MD5S); CPU is its only working provider, so
    # no scope — not even "all" — selects OpenVINO for it.
    if _is_ov_incompatible_lama_graph(model_path):
        return False
    provider = os.environ.get(_PROVIDER_ENV, "auto").strip().lower()
    if provider in {"cpu", "ort", "onnxruntime"}:
        return False
    if provider not in {"auto", "openvino", "ov"}:
        return False

    scope = os.environ.get(_OPENVINO_SCOPE_ENV, "production").strip().lower()
    if scope in {"", "all"}:
        return True
    if scope in {"production", "detector", "detectors"}:
        # Default production scope: the three OV models (Kiuyha, CTD, LaMa).
        # LaMa ships the F1 renamed graph (slash-free tensor names), which
        # removes the ORT 1.24.1 OV-EP constant-output name bug trigger.
        # "detectors" stays as a legacy alias for the same set.
        return _is_detector_model(model_path) or _is_lama_model(model_path)
    if scope in {"lama", "inpaint", "inpainter"}:
        return _is_lama_model(model_path)
    return False


def _openvino_provider_options(model_path=None) -> dict[str, str]:
    hw_cpu = max(1, int(detect_hardware_profile()["cpu_count"]))
    if model_path is not None and (
        _is_ctd_model(model_path) or _is_lama_model(model_path)
    ):
        # Item 16: scale OV threads with actual CPU budget (cap at 4, avoid 4 on 1-2 CPU VMs).
        default_threads = min(4, max(1, hw_cpu))
    else:
        default_threads = min(2, max(1, min(hw_cpu, _configured_intra_op_threads())))
    threads = _positive_env_int(_OPENVINO_THREADS_ENV, default_threads)
    streams = _positive_env_int(_OPENVINO_STREAMS_ENV, 1)
    config: dict[str, dict[str, str]] = {
        "CPU": {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_PRECISION_HINT": _openvino_precision_hint(),
            "NUM_STREAMS": str(streams),
            "INFERENCE_NUM_THREADS": str(threads),
        }
    }

    cache_dir = os.environ.get(_OPENVINO_CACHE_ENV, "").strip()
    if not cache_dir and model_path is not None and (
        _is_lama_model(model_path) or _is_detector_model(model_path)
    ):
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


class SessionCpuFallback:
    """Recover session.run() failures via a CPU session with permanent/transient policy."""

    def __init__(
        self,
        model_path,
        label: str,
        *,
        rebuild_cpu,
        rebuild_preferred,
        set_session,
    ):
        self.model_path = model_path
        self.label = label
        self._rebuild_cpu = rebuild_cpu
        self._rebuild_preferred = rebuild_preferred
        self._set_session = set_session
        self._lock = threading.RLock()
        self._active_session = None
        self._cpu_session = None
        self._pinned = False
        self._cooldown_until = 0.0

    def reset(self) -> None:
        with self._lock:
            self._active_session = None
            self._cpu_session = None
            self._pinned = False
            self._cooldown_until = 0.0

    def _using_cpu(self) -> bool:
        return self._pinned or time.monotonic() < self._cooldown_until

    def _replace_session(self, session) -> None:
        self._active_session = session
        self._set_session(session)

    def _maybe_restore_preferred(self) -> None:
        if self._pinned or not self._cooldown_until:
            return
        if time.monotonic() < self._cooldown_until:
            return
        with self._lock:
            if self._pinned or not self._cooldown_until:
                return
            if time.monotonic() < self._cooldown_until:
                return
            try:
                session = self._rebuild_preferred()
            except Exception:
                logger.exception(
                    "{} preferred-provider restore failed for {}; "
                    "staying on CPU for another cooldown",
                    self.label,
                    self.model_path,
                )
                self._cooldown_until = (
                    time.monotonic() + _TRANSIENT_CPU_COOLDOWN_SECONDS
                )
                return
            # Keep _cpu_session identity so a caller still holding the CPU
            # session is recognized instead of adopted as a new session.
            self._cooldown_until = 0.0
            self._replace_session(session)
            logger.info(
                "{} transient CPU cooldown expired; preferred provider "
                "restored for {}",
                self.label,
                self.model_path,
            )

    def run(self, session, invoke):
        if not _env_flag(_CPU_FALLBACK_ENV, True):
            return invoke(session)
        self._maybe_restore_preferred()
        with self._lock:
            if (
                self._active_session is None
                or (
                    session is not self._active_session
                    and session is not self._cpu_session
                )
            ):
                # Caller swapped in a different session (new detector
                # instance, test injection): adopt it and drop stale
                # pin/cooldown state tied to the previous session.
                self._active_session = session
                self._cpu_session = None
                self._pinned = False
                self._cooldown_until = 0.0
            active = self._active_session
            if self._using_cpu() and self._cpu_session is not None:
                active = self._cpu_session
        try:
            return invoke(active)
        except ORT_RUN_FAILURES as exc:
            return self._recover(active, exc, invoke)

    def _recover(self, failed_session, exc: BaseException, invoke):
        with self._lock:
            if self._active_session is not failed_session:
                cpu_session = self._active_session
            elif self._using_cpu() and self._cpu_session is not None:
                raise exc
            else:
                permanent = is_permanent_ort_run_failure(exc)
                logger.exception(
                    "{} session run failed for {}; rebuilding on "
                    "CPUExecutionProvider",
                    self.label,
                    self.model_path,
                )
                cpu_session = self._rebuild_cpu()
                self._cpu_session = cpu_session
                if permanent:
                    self._pinned = True
                    self._cooldown_until = 0.0
                else:
                    self._cooldown_until = (
                        time.monotonic() + _TRANSIENT_CPU_COOLDOWN_SECONDS
                    )
                self._replace_session(cpu_session)
        return invoke(cpu_session)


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
    # Item 15: respect low-memory hardware budget even under OpenVINO instead of
    # unconditionally enabling CPU mem arena and mem pattern on small VMs.
    low_mem = bool(hw_profile.get("low_memory"))
    default_arena = False if low_mem else bool(use_openvino or hw_profile["enable_cpu_mem_arena"])
    default_pattern = (
        False
        if (use_directml or low_mem)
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
    elif use_openvino and _is_lama_model(model_path):
        # Scale with CPU budget (up to 4 on >=4 CPU hosts, 2 on 1-2 CPU VMs).
        resolved_intra = _user_configured_intra_op_threads() or min(4, max(1, int(hw_profile["cpu_count"])))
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
    if use_openvino and "OpenVINOExecutionProvider" not in active_providers:
        # ORT silently falls back to CPU when the OV EP shared library
        # cannot load (proven on windows-latest: onnxruntime-openvino
        # without the `openvino` package -> openvino.dll missing,
        # Error 126). The session still works, but every OV speedup
        # and the BF16 precision hint are gone; say so loudly.
        logger.warning(
            "ORT OpenVINO EP did not activate for model={} "
            "(providers={}); running on CPU. Install the matching "
            "`openvino` package alongside onnxruntime-openvino.",
            Path(model_path).name,
            active_providers,
        )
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
