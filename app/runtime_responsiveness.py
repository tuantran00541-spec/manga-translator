from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

_ORT_THREAD_ENV = "MANGA_ORT_INTRA_OP_THREADS"
# Records the value configure_local_cpu_headroom itself wrote into
# _ORT_THREAD_ENV, so consumers can tell a headroom default apart from
# a value the user set explicitly.
ORT_THREAD_HEADROOM_ENV = "MANGA_ORT_INTRA_OP_THREADS_HEADROOM"
_LOW_MEMORY_THRESHOLD_BYTES = 6 * 1024 * 1024 * 1024  # 6 GiB
_MAX_ORT_INTRA_THREADS = 8


def _read_positive_int(path: Path) -> int | None:
    try:
        value = int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    return value if value > 0 else None


def _cgroup_cpu_limit() -> int | None:
    try:
        parts = Path("/sys/fs/cgroup/cpu.max").read_text(
            encoding="utf-8"
        ).strip().split()
        if len(parts) >= 2 and parts[0] != "max":
            quota, period = int(parts[0]), int(parts[1])
            if quota > 0 and period > 0:
                return max(1, (quota + period - 1) // period)
    except (OSError, ValueError):
        pass

    quota = _read_positive_int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"))
    period = _read_positive_int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us"))
    if quota is not None and period is not None:
        return max(1, (quota + period - 1) // period)
    return None


def _cgroup_memory_limit_bytes() -> int | None:
    if os.name != "posix":
        return None
    for path in (
        Path("/sys/fs/cgroup/memory.max"),
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ):
        try:
            raw = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if not raw or raw == "max":
            continue
        try:
            val = int(raw)
        except ValueError:
            continue
        # Ignore kernel sentinel values (~2^63) meaning unlimited.
        if 0 < val < (1 << 50):
            return val
    return None


def _host_memory_bytes() -> int | None:
    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullTotalPhys) if stat.ullTotalPhys > 0 else None
        except (AttributeError, OSError, ValueError):
            return None
        return None

    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        if page_size > 0 and phys_pages > 0:
            return int(page_size) * int(phys_pages)
    except (AttributeError, OSError, ValueError):
        pass
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return kb * 1024 if kb > 0 else None
    except (OSError, ValueError, IndexError):
        pass
    return None


def _env_positive_float(name: str) -> float | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        val = float(raw)
        return val if val > 0 else None
    except ValueError:
        return None


def visible_memory_bytes() -> int | None:
    budget_gb = _env_positive_float("MANGA_RAM_BUDGET_GB")
    if budget_gb is not None:
        return int(budget_gb * (1024 ** 3))
    host = _host_memory_bytes()
    cgroup = _cgroup_memory_limit_bytes()
    if host is not None and cgroup is not None:
        return min(host, cgroup)
    return cgroup if cgroup is not None else host


def visible_cpu_count() -> int:
    budget_cpu = _env_positive_float("MANGA_CPU_BUDGET")
    if budget_cpu is not None:
        return max(1, int(round(budget_cpu)))
    host = max(1, os.cpu_count() or 2)
    quota = _cgroup_cpu_limit()
    return min(host, quota) if quota is not None else host


MAX_WORKERS = 8


def clamp_workers(requested: int | None) -> int:
    """Item 14: clamp client-requested workers against the server's hardware budget."""
    cap = recommended_workers(mem_bytes=visible_memory_bytes())
    if os.environ.get("MANGA_ALLOW_UNCLAMPED_WORKERS", "").strip().lower() in ("1", "true", "yes"):
        cap = MAX_WORKERS
    if requested is None:
        return cap
    return max(1, min(cap, int(requested)))


def recommended_workers(cpu_count: int | None = None, *, mem_bytes: int | None = None) -> int:
    cpu = max(1, int(cpu_count or visible_cpu_count()))
    low_mem = mem_bytes is not None and mem_bytes < _LOW_MEMORY_THRESHOLD_BYTES
    if low_mem:
        return min(2, cpu)
    if cpu <= 2:
        return 1
    if cpu <= 12:
        # Favor fewer concurrent workers with more ORT intra-op threads (4-6)
        # to maximize L3 cache hit rate and minimize per-crop LaMa latency on CPU.
        return 2
    return min(MAX_WORKERS, max(2, cpu // 4))


def recommended_ort_intra_threads(cpu_count: int | None = None, *, mem_bytes: int | None = None) -> int:
    cpu = max(1, int(cpu_count or visible_cpu_count()))
    workers = recommended_workers(cpu, mem_bytes=mem_bytes)
    return max(1, min(_MAX_ORT_INTRA_THREADS, cpu // workers))


def detect_hardware_profile(
    cpu_count: int | None = None,
    mem_bytes: int | None = None,
) -> dict[str, Any]:
    """Auto-detect CPU/RAM headroom and compute optimal CPU-only ONNX Runtime defaults."""
    cpu = max(1, int(cpu_count or visible_cpu_count()))
    mem = visible_memory_bytes() if mem_bytes is None else mem_bytes
    low_mem = mem is not None and mem < _LOW_MEMORY_THRESHOLD_BYTES
    workers = recommended_workers(cpu, mem_bytes=mem)
    threads = recommended_ort_intra_threads(cpu, mem_bytes=mem)
    return {
        "cpu_count": cpu,
        "memory_bytes": mem,
        "memory_gb": round(mem / (1024 ** 3), 1) if mem else None,
        "low_memory": low_mem,
        "workers": workers,
        "ort_intra_op_threads": threads,
        "enable_cpu_mem_arena": not low_mem,
        "enable_mem_pattern": not low_mem,
    }


def configure_local_cpu_headroom(cpu_count: int | None = None) -> int:
    profile = detect_hardware_profile(cpu_count)
    # Item 16: cap OpenCV internal thread pool so cv2 doesn't oversubscribe alongside ORT/OV.
    try:
        import cv2
        cv2.setNumThreads(min(2, max(1, int(profile["cpu_count"]))))
    except Exception:
        pass
    recommended = int(profile["ort_intra_op_threads"])
    raw = os.environ.get(_ORT_THREAD_ENV, "").strip()
    headroom_written = os.environ.get(ORT_THREAD_HEADROOM_ENV, "").strip()
    if raw and raw != headroom_written:
        # A value the user set (not one a previous headroom pass wrote).
        try:
            explicit = int(raw)
        except ValueError:
            explicit = 0
        if explicit > 0:
            return explicit

    os.environ[_ORT_THREAD_ENV] = str(recommended)
    os.environ[ORT_THREAD_HEADROOM_ENV] = str(recommended)
    return recommended
