"""Real-time performance metrics, PoE-style graph widgets, and diagnostic session logging."""

from collections import deque
import ctypes
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import sys
from tempfile import NamedTemporaryFile
import threading
import time
import tkinter as tk
import traceback
from typing import NamedTuple

from va_capture_backend import make_click_through
from va_config import APP_VERSION
from va_linux import configure_linux_overlay


PERF_OVERLAY_POSITIONS = ("Top-Right", "Top-Left", "Bottom-Right", "Bottom-Left")
PERF_UNIT_MODES = ("ms", "pct")
PERF_SAMPLE_INTERVAL = 0.25  # 4 Hz live chart updates
FRAME_BUDGET_MS = 1000.0 / 60.0  # Default 60 Hz fallback budget (~16.67 ms)
_CPU_AVG_WINDOW_S = 1.0  # 1-second rolling window matches Task Manager & smooths OS timer ticks
_MIN_REF_FPS = 15.0
_MAX_REF_FPS = 1000.0
_GRAPH_HISTORY_LEN = 128
_SESSION_SAMPLES_MAX = 3600
_SESSION_EVENTS_MAX = 2000
_SESSION_SPIKES_MAX = 120
_SPIKE_THRESHOLD_MS = 20.0
SESSION_LOG_MAX_BYTES = 8_000_000
_USER_HOME = str(Path.home())


def exception_details(exc_type, value, tb):
    frames = traceback.extract_tb(tb, limit=-24)
    return {
        "exception": exc_type.__name__,
        "error": str(value).replace(_USER_HOME, "<home>")[:1000],
        "frames": [[Path(frame.filename).name, frame.lineno, frame.name] for frame in frames],
    }


def _encode_session_report(report):
    def encode():
        return json.dumps(report, separators=(",", ":"), default=str).encode("utf-8")

    data = encode()
    if len(data) <= SESSION_LOG_MAX_BYTES:
        return data

    dropped = report["export_dropped"] = {}
    for key in ("samples", "events", "spikes_over_20ms"):
        rows = report[key]
        while rows and len(data) > SESSION_LOG_MAX_BYTES:
            count = (len(rows) + 1) // 2
            del rows[:count]
            dropped[key] = dropped.get(key, 0) + count
            data = encode()
    if len(data) > SESSION_LOG_MAX_BYTES:
        for key in ("settings", "monitors", "gpus", "environment"):
            dropped[key] = True
            report.pop(key, None)
        data = encode()
    if len(data) > SESSION_LOG_MAX_BYTES:
        raise OSError("Session report exceeded its size limit")
    return data

# Fast flag checked by hot GPU call sites before recording GPU timing.
_PERF_TRACKING_ACTIVE = False
_THREAD_GPU_TIMING = threading.local()


def set_perf_tracking_active(active: bool) -> None:
    """Enable or disable per-call GPU timing instrumentation."""
    global _PERF_TRACKING_ACTIVE
    _PERF_TRACKING_ACTIVE = bool(active)


def is_perf_tracking_active() -> bool:
    return _PERF_TRACKING_ACTIVE


def reset_thread_gpu_ms() -> None:
    """Clear the current thread's accumulated GPU time for the next cycle."""
    _THREAD_GPU_TIMING.gpu_ms = 0.0


def add_thread_gpu_ms(elapsed_ms: float) -> None:
    """Accumulate synchronized GPU execution time on the current thread."""
    if elapsed_ms > 0.0:
        _THREAD_GPU_TIMING.gpu_ms = getattr(_THREAD_GPU_TIMING, "gpu_ms", 0.0) + float(elapsed_ms)


def take_thread_gpu_ms() -> float:
    """Return and reset the current thread's accumulated GPU execution time."""
    value = float(getattr(_THREAD_GPU_TIMING, "gpu_ms", 0.0))
    _THREAD_GPU_TIMING.gpu_ms = 0.0
    return max(0.0, value)


# ---------------------------------------------------------------------------
# System RAM / VRAM probes (zero external dependencies)
# ---------------------------------------------------------------------------

if sys.platform == "win32":
    import ctypes.wintypes as _wt

    class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", _wt.DWORD),
            ("PageFaultCount", _wt.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", _wt.DWORD),
            ("Data2", _wt.WORD),
            ("Data3", _wt.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class _DXGI_QUERY_VIDEO_MEMORY_INFO(ctypes.Structure):
        _fields_ = [
            ("Budget", ctypes.c_uint64),
            ("CurrentUsage", ctypes.c_uint64),
            ("AvailableForReservation", ctypes.c_uint64),
            ("CurrentReservation", ctypes.c_uint64),
        ]

    _IID_IDXGIFactory4 = _GUID(
        0x1BC6EA02, 0xEF36, 0x464F,
        (ctypes.c_ubyte * 8)(0xBF, 0x0C, 0x21, 0xCA, 0x39, 0xE5, 0x16, 0x8A),
    )
    _IID_IDXGIAdapter3 = _GUID(
        0x645967A4, 0x1392, 0x4310,
        (ctypes.c_ubyte * 8)(0xA7, 0x98, 0x80, 0x53, 0xCE, 0x3E, 0x93, 0xFD),
    )

    class _MONITORINFOEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", _wt.DWORD),
            ("rcMonitor", _wt.RECT),
            ("rcWork", _wt.RECT),
            ("dwFlags", _wt.DWORD),
            ("szDevice", _wt.WCHAR * 32),
        ]

    class _DEVMODEW(ctypes.Structure):
        _fields_ = [
            ("dmDeviceName", _wt.WCHAR * 32),
            ("dmSpecVersion", _wt.WORD),
            ("dmDriverVersion", _wt.WORD),
            ("dmSize", _wt.WORD),
            ("dmDriverExtra", _wt.WORD),
            ("dmFields", _wt.DWORD),
            ("dmPositionX", _wt.LONG),
            ("dmPositionY", _wt.LONG),
            ("dmDisplayOrientation", _wt.DWORD),
            ("dmDisplayFixedOutput", _wt.DWORD),
            ("dmColor", _wt.SHORT),
            ("dmDuplex", _wt.SHORT),
            ("dmYResolution", _wt.SHORT),
            ("dmTTOption", _wt.SHORT),
            ("dmCollate", _wt.SHORT),
            ("dmFormName", _wt.WCHAR * 32),
            ("dmLogPixels", _wt.WORD),
            ("dmBitsPerPel", _wt.DWORD),
            ("dmPelsWidth", _wt.DWORD),
            ("dmPelsHeight", _wt.DWORD),
            ("dmDisplayFlags", _wt.DWORD),
            ("dmDisplayFrequency", _wt.DWORD),
            ("dmICMMethod", _wt.DWORD),
            ("dmICMIntent", _wt.DWORD),
            ("dmMediaType", _wt.DWORD),
            ("dmDitherType", _wt.DWORD),
            ("dmReserved1", _wt.DWORD),
            ("dmReserved2", _wt.DWORD),
            ("dmPanningWidth", _wt.DWORD),
            ("dmPanningHeight", _wt.DWORD),
        ]

    try:
        _USER32 = ctypes.WinDLL("user32", use_last_error=True)
        _USER32.MonitorFromPoint.argtypes = [_wt.POINT, _wt.DWORD]
        _USER32.MonitorFromPoint.restype = _wt.HMONITOR
        _USER32.GetMonitorInfoW.argtypes = [_wt.HMONITOR, ctypes.POINTER(_MONITORINFOEXW)]
        _USER32.GetMonitorInfoW.restype = _wt.BOOL
        _USER32.EnumDisplaySettingsW.argtypes = [_wt.LPCWSTR, _wt.DWORD, ctypes.POINTER(_DEVMODEW)]
        _USER32.EnumDisplaySettingsW.restype = _wt.BOOL
    except Exception:
        _USER32 = None

    try:
        _KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
        _KERNEL32.GetCurrentProcess.restype = _wt.HANDLE
        _KERNEL32.K32GetProcessMemoryInfo.argtypes = [
            _wt.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX), _wt.DWORD,
        ]
        _KERNEL32.K32GetProcessMemoryInfo.restype = _wt.BOOL
        _KERNEL32.SetProcessWorkingSetSize.argtypes = [
            _wt.HANDLE, ctypes.c_size_t, ctypes.c_size_t,
        ]
        _KERNEL32.SetProcessWorkingSetSize.restype = _wt.BOOL
        _KERNEL32.QueryPerformanceFrequency.argtypes = [ctypes.POINTER(ctypes.c_int64)]
        _KERNEL32.QueryPerformanceFrequency.restype = _wt.BOOL
        _CURR_PROC = _KERNEL32.GetCurrentProcess()
    except Exception:
        _KERNEL32 = None
        _CURR_PROC = None
else:
    _USER32 = None
    _KERNEL32 = None
    _CURR_PROC = None


_QPC_FREQ_CACHE: float | None = None


def qpc_frequency() -> float:
    """Return Windows QueryPerformanceCounter ticks/second, or 0.0 when unavailable."""
    global _QPC_FREQ_CACHE
    if _QPC_FREQ_CACHE is not None:
        return _QPC_FREQ_CACHE
    if sys.platform == "win32" and _KERNEL32 is not None:
        try:
            freq = ctypes.c_int64(0)
            if _KERNEL32.QueryPerformanceFrequency(ctypes.byref(freq)) and freq.value > 0:
                _QPC_FREQ_CACHE = float(freq.value)
                return _QPC_FREQ_CACHE
        except Exception:
            pass
    _QPC_FREQ_CACHE = 0.0
    return 0.0


def monitor_refresh_hz(monitor: dict | None = None) -> float:
    """Return the active display refresh rate (Hz) for the given monitor rect, defaulting to 60.0."""
    if sys.platform == "win32" and _USER32 is not None:
        try:
            device_name = None
            if isinstance(monitor, dict):
                cx = int(monitor.get("left", 0)) + max(1, int(monitor.get("width", 1920))) // 2
                cy = int(monitor.get("top", 0)) + max(1, int(monitor.get("height", 1080))) // 2
                hmon = _USER32.MonitorFromPoint(_wt.POINT(cx, cy), 2)
                if hmon:
                    mi = _MONITORINFOEXW()
                    mi.cbSize = ctypes.sizeof(_MONITORINFOEXW)
                    if _USER32.GetMonitorInfoW(hmon, ctypes.byref(mi)) and mi.szDevice:
                        device_name = mi.szDevice
            dm = _DEVMODEW()
            dm.dmSize = ctypes.sizeof(_DEVMODEW)
            # ENUM_CURRENT_SETTINGS = 0xFFFFFFFF
            if _USER32.EnumDisplaySettingsW(device_name, 0xFFFFFFFF, ctypes.byref(dm)):
                hz = float(dm.dmDisplayFrequency)
                if 24.0 <= hz <= _MAX_REF_FPS:
                    return hz
        except Exception:
            pass
    return 60.0


def trim_process_working_set() -> None:
    """Ask Windows to trim cold/unused pages from this process's physical working set."""
    if sys.platform == "win32" and _KERNEL32 is not None and _CURR_PROC is not None:
        try:
            _KERNEL32.SetProcessWorkingSetSize(_CURR_PROC, ctypes.c_size_t(-1), ctypes.c_size_t(-1))
        except Exception:
            pass


def process_ram_mb() -> float:
    """Return this process's physical RAM working set in megabytes."""
    if sys.platform == "win32" and _KERNEL32 is not None and _CURR_PROC is not None:
        try:
            pmc = _PROCESS_MEMORY_COUNTERS_EX()
            pmc.cb = ctypes.sizeof(pmc)
            if _KERNEL32.K32GetProcessMemoryInfo(_CURR_PROC, ctypes.byref(pmc), pmc.cb):
                return pmc.WorkingSetSize / 1048576.0
        except Exception:
            pass
        return 0.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) / 1024.0
    except OSError:
        pass
    return 0.0


class _DxgiVramSampler:
    """Queries per-process local GPU memory via DXGI IDXGIAdapter3::QueryVideoMemoryInfo."""

    def __init__(self):
        self._factory = None
        self._adapters = []  # list of (adapter_idx, adapter3_ptr, query_fn, release_fn)
        self._factory_release = None
        if sys.platform != "win32":
            return
        try:
            dxgi = ctypes.WinDLL("dxgi")
            factory = ctypes.c_void_p()
            hr = dxgi.CreateDXGIFactory1(ctypes.byref(_IID_IDXGIFactory4), ctypes.byref(factory))
            if hr != 0 or not factory.value:
                return
            self._factory = factory
            fvtbl = ctypes.cast(
                ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p)).contents,
                ctypes.POINTER(ctypes.c_void_p),
            )
            enum_adapters = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, _wt.UINT, ctypes.POINTER(ctypes.c_void_p)
            )(fvtbl[12])
            self._factory_release = ctypes.WINFUNCTYPE(_wt.ULONG, ctypes.c_void_p)(fvtbl[2])
            for idx in range(8):
                adapter = ctypes.c_void_p()
                if enum_adapters(factory, idx, ctypes.byref(adapter)) != 0 or not adapter.value:
                    break
                avtbl = ctypes.cast(
                    ctypes.cast(adapter, ctypes.POINTER(ctypes.c_void_p)).contents,
                    ctypes.POINTER(ctypes.c_void_p),
                )
                qi = ctypes.WINFUNCTYPE(
                    ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)
                )(avtbl[0])
                arel = ctypes.WINFUNCTYPE(_wt.ULONG, ctypes.c_void_p)(avtbl[2])
                a3 = ctypes.c_void_p()
                if qi(adapter, ctypes.byref(_IID_IDXGIAdapter3), ctypes.byref(a3)) == 0 and a3.value:
                    a3vtbl = ctypes.cast(
                        ctypes.cast(a3, ctypes.POINTER(ctypes.c_void_p)).contents,
                        ctypes.POINTER(ctypes.c_void_p),
                    )
                    qvmi = ctypes.WINFUNCTYPE(
                        ctypes.c_long, ctypes.c_void_p, _wt.UINT, _wt.UINT,
                        ctypes.POINTER(_DXGI_QUERY_VIDEO_MEMORY_INFO),
                    )(a3vtbl[14])
                    a3rel = ctypes.WINFUNCTYPE(_wt.ULONG, ctypes.c_void_p)(a3vtbl[2])
                    self._adapters.append((idx, a3, qvmi, a3rel))
                arel(adapter)
        except Exception:
            self.close()

    def query_mb(self, adapter_index: int | None = None) -> tuple[float, float]:
        """Return (current_usage_mb, budget_mb) for the requested adapter or sum across adapters."""
        if not self._adapters:
            return 0.0, 0.0
        total_usage = 0.0
        max_budget = 0.0
        for idx, ptr, qvmi, _rel in self._adapters:
            if adapter_index is not None and idx != adapter_index:
                continue
            try:
                info = _DXGI_QUERY_VIDEO_MEMORY_INFO()
                # NodeIndex=0, MemorySegmentGroup=0 (DXGI_MEMORY_SEGMENT_GROUP_LOCAL)
                if qvmi(ptr, 0, 0, ctypes.byref(info)) == 0:
                    total_usage += info.CurrentUsage / 1048576.0
                    max_budget = max(max_budget, info.Budget / 1048576.0)
            except Exception:
                continue
        return total_usage, max_budget

    def close(self) -> None:
        adapters, self._adapters = self._adapters, []
        for _idx, ptr, _qvmi, rel in adapters:
            try:
                rel(ptr)
            except Exception:
                pass
        factory, self._factory = self._factory, None
        frel, self._factory_release = self._factory_release, None
        if factory is not None and frel is not None:
            try:
                frel(factory)
            except Exception:
                pass

    def __del__(self):
        self.close()


def process_vram_info(
    dxgi_sampler: _DxgiVramSampler | None = None,
    *,
    cuda_index: int | None = None,
    dml_index: int | None = None,
) -> tuple[float, float]:
    """Return (process_vram_mb, vram_budget_mb) across CUDA/ROCm and DXGI/DirectML."""
    dxgi_mb, budget_mb = (0.0, 0.0)
    if dxgi_sampler is not None:
        dxgi_mb, budget_mb = dxgi_sampler.query_mb(dml_index)
    torch_mb = 0.0
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and cuda_index is not None:
        try:
            if torch_mod.cuda.is_available():
                torch_mb = torch_mod.cuda.memory_reserved(cuda_index) / 1048576.0
                if budget_mb <= 0.0:
                    props = torch_mod.cuda.get_device_properties(cuda_index)
                    budget_mb = getattr(props, "total_memory", 0) / 1048576.0
        except Exception:
            pass
    # On Windows, DXGI local process usage already includes CUDA + DirectML + DXcam allocations;
    # taking max avoids double counting while still covering Linux CUDA/ROCm where DXGI is absent.
    return max(dxgi_mb, torch_mb), budget_mb


# ---------------------------------------------------------------------------
# NVIDIA NVML GPM Hardware Tensor Core Sampler (zero external dependencies)
# ---------------------------------------------------------------------------

_NVML_GPM_SUPPORT_VERSION = 1
_NVML_GPM_METRICS_GET_VERSION = 1
_NVML_GPM_METRIC_ANY_TENSOR_UTIL = 5
_NVML_GPM_METRIC_HMMA_TENSOR_UTIL = 7
_NVML_GPM_METRIC_MAX = 98
_NVML_GPM_MIN_INTERVAL_S = 0.05


class _NVML_GPM_SUPPORT(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("isSupportedDevice", ctypes.c_uint),
    ]


class _NVML_GPM_METRIC_INFO(ctypes.Structure):
    _fields_ = [
        ("shortName", ctypes.c_char_p),
        ("longName", ctypes.c_char_p),
        ("unit", ctypes.c_char_p),
    ]


class _NVML_GPM_METRIC(ctypes.Structure):
    _fields_ = [
        ("metricId", ctypes.c_uint),
        ("nvmlReturn", ctypes.c_uint),
        ("value", ctypes.c_double),
        ("metricInfo", _NVML_GPM_METRIC_INFO),
    ]


class _NVML_GPM_METRICS_GET(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("numMetrics", ctypes.c_uint),
        ("sample1", ctypes.c_void_p),
        ("sample2", ctypes.c_void_p),
        ("metrics", _NVML_GPM_METRIC * _NVML_GPM_METRIC_MAX),
    ]


def _load_nvml_library():
    """Load NVIDIA's native NVML shared library without external Python packages."""
    if sys.platform == "win32":
        candidates = (
            "nvml.dll",
            r"C:\Windows\System32\nvml.dll",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
        )
        for path in candidates:
            try:
                return ctypes.WinDLL(path)
            except OSError:
                continue
        return None
    for name in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


class _NvmlGpmTensorSampler:
    """Lazy NVML GPM hardware Tensor Core utilization sampler (Hopper / Ada / Blackwell+)."""

    def __init__(self, *, nvml_loader=None, clock_probe=None):
        self._loader = nvml_loader or _load_nvml_library
        self._clock_probe = clock_probe or time.monotonic
        self._nvml = None
        self._initialized = False
        self._failed = False
        self._supported_devices: dict[int, bool] = {}
        self._device_index: int | None = None
        self._device_handle = None
        self._sample_prev = None
        self._sample_curr = None
        self._has_baseline = False
        self._last_sample_ts = -math.inf
        self._last_result: tuple[float, float] | None = None

    @property
    def supported(self) -> bool:
        return any(self._supported_devices.values())

    def _init_library(self) -> bool:
        if self._initialized:
            return True
        if self._failed:
            return False
        lib = None
        try:
            lib = self._loader()
        except Exception:
            lib = None
        if lib is None:
            self._failed = True
            return False
        required = (
            "nvmlInit_v2",
            "nvmlShutdown",
            "nvmlDeviceGetHandleByIndex_v2",
            "nvmlGpmQueryDeviceSupport",
            "nvmlGpmSampleAlloc",
            "nvmlGpmSampleFree",
            "nvmlGpmSampleGet",
            "nvmlGpmMetricsGet",
        )
        if not all(hasattr(lib, sym) for sym in required):
            self._failed = True
            return False
        try:
            lib.nvmlInit_v2.argtypes = []
            lib.nvmlInit_v2.restype = ctypes.c_int
            lib.nvmlShutdown.argtypes = []
            lib.nvmlShutdown.restype = ctypes.c_int
            lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
            lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
            lib.nvmlGpmQueryDeviceSupport.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NVML_GPM_SUPPORT)]
            lib.nvmlGpmQueryDeviceSupport.restype = ctypes.c_int
            lib.nvmlGpmSampleAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
            lib.nvmlGpmSampleAlloc.restype = ctypes.c_int
            lib.nvmlGpmSampleFree.argtypes = [ctypes.c_void_p]
            lib.nvmlGpmSampleFree.restype = ctypes.c_int
            lib.nvmlGpmSampleGet.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            lib.nvmlGpmSampleGet.restype = ctypes.c_int
            lib.nvmlGpmMetricsGet.argtypes = [ctypes.POINTER(_NVML_GPM_METRICS_GET)]
            lib.nvmlGpmMetricsGet.restype = ctypes.c_int
            if lib.nvmlInit_v2() != 0:
                self._failed = True
                return False
            self._nvml = lib
            self._initialized = True
            return True
        except Exception:
            self._failed = True
            return False

    def _ensure_device(self, device_index: int) -> bool:
        if not self._init_library():
            return False
        cached = self._supported_devices.get(device_index)
        if cached is False:
            return False
        if self._device_index == device_index and self._device_handle is not None and cached is True:
            return True
        try:
            handle = ctypes.c_void_p()
            if self._nvml.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(device_index), ctypes.byref(handle)) != 0 or not handle.value:
                self._supported_devices[device_index] = False
                return False
            sup = _NVML_GPM_SUPPORT()
            sup.version = _NVML_GPM_SUPPORT_VERSION
            rc = self._nvml.nvmlGpmQueryDeviceSupport(handle, ctypes.byref(sup))
            if rc != 0 or sup.isSupportedDevice == 0:
                self._supported_devices[device_index] = False
                return False
            if self._sample_prev is None:
                s1 = ctypes.c_void_p()
                s2 = ctypes.c_void_p()
                if self._nvml.nvmlGpmSampleAlloc(ctypes.byref(s1)) != 0 or not s1.value:
                    self._supported_devices[device_index] = False
                    return False
                if self._nvml.nvmlGpmSampleAlloc(ctypes.byref(s2)) != 0 or not s2.value:
                    try:
                        self._nvml.nvmlGpmSampleFree(s1)
                    except Exception:
                        pass
                    self._supported_devices[device_index] = False
                    return False
                self._sample_prev = s1
                self._sample_curr = s2
            self._supported_devices[device_index] = True
            self._device_index = device_index
            self._device_handle = handle
            self._has_baseline = False
            self._last_sample_ts = -math.inf
            self._last_result = None
            return True
        except Exception:
            self._supported_devices[device_index] = False
            return False

    def reset(self) -> None:
        """Reset sample baseline so the next active interval starts cleanly."""
        self._has_baseline = False
        self._last_sample_ts = -math.inf
        self._last_result = None

    def query_tensor_util(self, device_index: int | None) -> tuple[float, float] | None:
        """Return (any_tensor_pct, hmma_tensor_pct) via NVML GPM, or None if unavailable."""
        if device_index is None:
            self.reset()
            return None
        try:
            idx = int(device_index)
        except (TypeError, ValueError):
            self.reset()
            return None
        if idx < 0 or not self._ensure_device(idx):
            return None
        now = float(self._clock_probe())
        try:
            if not self._has_baseline:
                if self._nvml.nvmlGpmSampleGet(self._device_handle, self._sample_prev) != 0:
                    return None
                self._has_baseline = True
                self._last_sample_ts = now
                self._last_result = (0.0, 0.0)
                return self._last_result
            if (now - self._last_sample_ts) < _NVML_GPM_MIN_INTERVAL_S:
                return self._last_result
            if self._nvml.nvmlGpmSampleGet(self._device_handle, self._sample_curr) != 0:
                return self._last_result
            mg = _NVML_GPM_METRICS_GET()
            mg.version = _NVML_GPM_METRICS_GET_VERSION
            mg.numMetrics = 2
            mg.sample1 = self._sample_prev
            mg.sample2 = self._sample_curr
            mg.metrics[0].metricId = _NVML_GPM_METRIC_ANY_TENSOR_UTIL
            mg.metrics[1].metricId = _NVML_GPM_METRIC_HMMA_TENSOR_UTIL
            rc = self._nvml.nvmlGpmMetricsGet(ctypes.byref(mg))
            self._sample_prev, self._sample_curr = self._sample_curr, self._sample_prev
            self._last_sample_ts = now
            if rc != 0:
                return self._last_result
            any_ok = mg.metrics[0].nvmlReturn == 0 and math.isfinite(mg.metrics[0].value)
            hmma_ok = mg.metrics[1].nvmlReturn == 0 and math.isfinite(mg.metrics[1].value)
            if not any_ok and not hmma_ok:
                return None
            hmma_val = max(0.0, min(100.0, float(mg.metrics[1].value))) if hmma_ok else 0.0
            any_val = max(0.0, min(100.0, float(mg.metrics[0].value))) if any_ok else hmma_val
            self._last_result = (any_val, hmma_val)
            return self._last_result
        except Exception:
            return None

    def close(self) -> None:
        lib = self._nvml
        prev_s, self._sample_prev = self._sample_prev, None
        curr_s, self._sample_curr = self._sample_curr, None
        self._device_handle = None
        self._device_index = None
        self._has_baseline = False
        self._last_result = None
        if lib is not None:
            for sample in (prev_s, curr_s):
                if sample is not None:
                    try:
                        lib.nvmlGpmSampleFree(sample)
                    except Exception:
                        pass
            if self._initialized:
                try:
                    lib.nvmlShutdown()
                except Exception:
                    pass
        self._initialized = False
        self._nvml = None

    def __del__(self):
        self.close()


# ---------------------------------------------------------------------------
# Performance data model & session log recorder
# ---------------------------------------------------------------------------

class PerfSample(NamedTuple):
    ts: float
    rel_s: float
    cpu_pct: float
    gpu_pct: float
    cpu_ms: float
    gpu_ms: float
    ram_mb: float
    vram_mb: float
    vram_budget_mb: float
    self_graph_ms: float
    status: str
    engine: str
    fps_ref: float = 60.0
    fps_live: bool = False
    tensor_pct: float | None = None
    tensor_ms: float | None = None
    hmma_pct: float | None = None
    worker_gpu_pct: float | None = None
    gpu_sampled: bool = True


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * max(0.0, min(1.0, pct))
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _series_stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "min": 0.0, "avg": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "min": round(ordered[0], 3),
        "avg": round(sum(ordered) / len(ordered), 3),
        "p50": round(_percentile(ordered, 0.50), 3),
        "p95": round(_percentile(ordered, 0.95), 3),
        "max": round(ordered[-1], 3),
    }


class PerfSessionRecorder:
    """Collects real-time app CPU/GPU (%) and RAM/VRAM (MB) metrics (excluding graph overhead) and session events."""

    def __init__(
        self,
        *,
        ram_probe=None,
        vram_probe=None,
        tensor_probe=None,
        cpu_time_probe=None,
        clock_probe=None,
        cpu_count: int | None = None,
    ):
        self._lock = threading.Lock()
        self._ram_probe = ram_probe or process_ram_mb
        self._dxgi = _DxgiVramSampler() if vram_probe is None else None
        self._vram_probe = vram_probe
        self._nvml_gpm = (
            _NvmlGpmTensorSampler(clock_probe=clock_probe)
            if (tensor_probe is None and vram_probe is None)
            else None
        )
        self._tensor_probe = tensor_probe
        self._nvml_gpm_supported = False
        self._cpu_time_probe = cpu_time_probe or time.process_time
        self._clock_probe = clock_probe or time.monotonic
        self._cpu_count = max(1, int(cpu_count if cpu_count is not None else (os.cpu_count() or 1)))
        self.started_mono = float(self._clock_probe())
        self.started_utc = datetime.now(timezone.utc).isoformat()
        self._enabled = False
        self._graph_ram_offset_mb = 0.0

        self.history: deque[PerfSample] = deque(maxlen=_GRAPH_HISTORY_LEN)
        self.session_samples: deque[PerfSample] = deque(maxlen=_SESSION_SAMPLES_MAX)
        self.events: deque[dict] = deque(maxlen=_SESSION_EVENTS_MAX)
        self._events_overwritten = 0
        self.spikes: deque[dict] = deque(maxlen=_SESSION_SPIKES_MAX)

        # Pending cycle accumulators drained on each sample() tick.
        self._pending_worker_cycles: list[tuple[float, float, float, dict]] = []
        self._pending_ui_ms: list[float] = []
        self._last_sample_mono: float | None = None
        self._last_worker_at = -math.inf
        self._last_worker_batch_ts: float | None = None
        self._last_worker_gpu_duty = 0.0
        self._monitor_hz = 60.0
        self._live_fps: float | None = None
        self._live_fps_at = -math.inf
        self._last_present_ticks = 0
        self._last_present_mono = -math.inf
        self._raw_cycle_cpu: deque[float] = deque(maxlen=_SESSION_SAMPLES_MAX)
        self._raw_cycle_gpu: deque[float] = deque(maxlen=_SESSION_SAMPLES_MAX)
        self._active_engine = "Idle"
        self._active_cuda_index: int | None = None
        self._active_dml_index: int | None = None
        self._stage_sums: dict[str, float] = {}
        self._stage_counts: dict[str, int] = {}
        self._self_graph_samples: deque[float] = deque(maxlen=_SESSION_SAMPLES_MAX)
        self._self_graph_total_ms = 0.0
        self._last_self_graph_ms = 0.0
        self._cpu_time_window: deque[tuple[float, float, float]] = deque(
            [(self.started_mono, float(self._cpu_time_probe()), 0.0)],
            maxlen=32,
        )

    def close(self) -> None:
        if self._dxgi is not None:
            self._dxgi.close()
            self._dxgi = None
        if self._nvml_gpm is not None:
            self._nvml_gpm.close()
            self._nvml_gpm = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        flag = bool(enabled)
        now = float(self._clock_probe()) if flag else 0.0
        proc_cpu = float(self._cpu_time_probe()) if flag else 0.0
        with self._lock:
            was_enabled = self._enabled
            self._enabled = flag
            set_perf_tracking_active(flag)
            if flag and not was_enabled:
                self._cpu_time_window.clear()
                self._cpu_time_window.append((now, proc_cpu, self._self_graph_total_ms))

    def set_graph_ram_offset(self, offset_mb: float) -> None:
        """Record the measured memory cost of the graph UI itself so it is excluded from RAM data."""
        with self._lock:
            self._graph_ram_offset_mb = max(0.0, min(64.0, float(offset_mb)))

    def set_active_backend(
        self,
        engine: str,
        *,
        cuda_index: int | None = None,
        dml_index: int | None = None,
    ) -> None:
        with self._lock:
            self._active_engine = str(engine or "Idle")
            self._active_cuda_index = cuda_index
            self._active_dml_index = dml_index

    def set_monitor_refresh_hz(self, hz: float) -> None:
        """Record the selected monitor's refresh rate as the fallback frame-budget reference."""
        try:
            val = float(hz)
        except (TypeError, ValueError):
            return
        if math.isfinite(val) and 24.0 <= val <= _MAX_REF_FPS:
            with self._lock:
                self._monitor_hz = val

    def reset_live_fps(self) -> None:
        """Clear live DXGI frame-rate tracking when gameplay pauses or loses focus."""
        with self._lock:
            self._live_fps = None
            self._live_fps_at = -math.inf
            self._last_present_ticks = 0
            self._last_present_mono = -math.inf

    def record_present_frames(
        self,
        accumulated_frames: int,
        present_ticks: int = 0,
        *,
        qpc_freq: float | None = None,
    ) -> float | None:
        """Update live game FPS estimate from DXGI Desktop Duplication presentation counters."""
        try:
            frames = int(accumulated_frames)
            ticks = int(present_ticks or 0)
        except (TypeError, ValueError):
            return None
        if frames <= 0:
            return None
        now = float(self._clock_probe())
        freq = qpc_frequency() if qpc_freq is None else float(qpc_freq)
        with self._lock:
            prev_ticks = self._last_present_ticks
            prev_mono = self._last_present_mono
            if ticks > 0:
                self._last_present_ticks = ticks
            self._last_present_mono = now
            dt_s = 0.0
            if ticks > prev_ticks > 0 and freq > 0.0:
                dt_s = (ticks - prev_ticks) / freq
            elif prev_mono > 0.0:
                dt_s = now - prev_mono
            if not (0.015 <= dt_s <= 2.0):
                return self._live_fps
            raw_fps = frames / dt_s
            if not math.isfinite(raw_fps) or raw_fps < 1.0 or raw_fps > 2000.0:
                return self._live_fps
            clamped = max(_MIN_REF_FPS, min(_MAX_REF_FPS, raw_fps))
            if self._live_fps is None or (now - self._live_fps_at) > 2.0:
                self._live_fps = clamped
            else:
                self._live_fps = 0.72 * self._live_fps + 0.28 * clamped
            self._live_fps_at = now
            return self._live_fps

    def reset_metrics(self) -> None:
        """Clear graph history and session metric counters (keeping session event log intact)."""
        now = float(self._clock_probe())
        proc_cpu = float(self._cpu_time_probe())
        with self._lock:
            self.history.clear()
            self.session_samples.clear()
            self.spikes.clear()
            self._pending_worker_cycles.clear()
            self._pending_ui_ms.clear()
            self._last_sample_mono = None
            self._last_worker_batch_ts = None
            self._live_fps = None
            self._live_fps_at = -math.inf
            self._last_present_ticks = 0
            self._last_present_mono = -math.inf
            self._raw_cycle_cpu.clear()
            self._raw_cycle_gpu.clear()
            self._stage_sums.clear()
            self._stage_counts.clear()
            self._self_graph_samples.clear()
            self._self_graph_total_ms = 0.0
            self._last_self_graph_ms = 0.0
            self._last_worker_gpu_duty = 0.0
            self._cpu_time_window.clear()
            self._cpu_time_window.append((now, proc_cpu, 0.0))
        if self._nvml_gpm is not None:
            self._nvml_gpm.reset()
        self.record_event("perf", "Performance metrics reset.")

    def record_event(self, kind: str, message: str, **details) -> None:
        """Record a lightweight timestamped diagnostic event for Save Session logs."""
        now = float(self._clock_probe())
        entry = {
            "t_s": round(now - self.started_mono, 3),
            "utc": datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3] + "Z",
            "kind": str(kind),
            "message": str(message),
        }
        if details:
            if len(json.dumps(details, separators=(",", ":"), default=str)) <= 12_000:
                entry["details"] = details
            else:
                entry["details_truncated"] = True
        entry["message"] = entry["message"].replace(_USER_HOME, "<home>")[:2000]
        with self._lock:
            if len(self.events) == self.events.maxlen:
                self._events_overwritten += 1
            self.events.append(entry)

    def record_ui_work(self, ui_ms: float) -> None:
        """Record main-thread app/overlay work time (strictly excluding perf graph draw time)."""
        if ui_ms < 0.0 or not math.isfinite(ui_ms):
            return
        with self._lock:
            if not self._enabled and len(self._pending_ui_ms) >= 16:
                self._pending_ui_ms.pop(0)
            self._pending_ui_ms.append(float(ui_ms))
            self._stage_sums["ui_ms"] = self._stage_sums.get("ui_ms", 0.0) + float(ui_ms)
            self._stage_counts["ui_ms"] = self._stage_counts.get("ui_ms", 0) + 1

    def record_self_graph_ms(self, graph_ms: float) -> None:
        """Track the performance graph's own update/render cost separately (never added to app CPU/GPU)."""
        if graph_ms < 0.0 or not math.isfinite(graph_ms):
            return
        val = float(graph_ms)
        with self._lock:
            self._last_self_graph_ms = val
            self._self_graph_total_ms += val
            self._self_graph_samples.append(val)

    def record_worker_cycle(
        self,
        cpu_ms: float,
        gpu_ms: float,
        *,
        stages: dict[str, float] | None = None,
        note: str = "",
    ) -> None:
        """Record one capture-worker cycle's CPU and GPU work times."""
        cpu_val = max(0.0, float(cpu_ms)) if math.isfinite(cpu_ms) else 0.0
        gpu_val = max(0.0, float(gpu_ms)) if math.isfinite(gpu_ms) else 0.0
        stage_copy = {k: round(max(0.0, float(v)), 3) for k, v in (stages or {}).items()}
        now = float(self._clock_probe())
        with self._lock:
            self._last_worker_at = now
            self._raw_cycle_cpu.append(cpu_val)
            self._raw_cycle_gpu.append(gpu_val)
            if len(self._pending_worker_cycles) < 64:
                self._pending_worker_cycles.append((now, cpu_val, gpu_val, stage_copy))
            for key, val in stage_copy.items():
                self._stage_sums[key] = self._stage_sums.get(key, 0.0) + val
                self._stage_counts[key] = self._stage_counts.get(key, 0) + 1
            if (cpu_val + gpu_val) >= _SPIKE_THRESHOLD_MS:
                spike = {
                    "t_s": round(now - self.started_mono, 3),
                    "cpu_ms": round(cpu_val, 3),
                    "gpu_ms": round(gpu_val, 3),
                    "total_ms": round(cpu_val + gpu_val, 3),
                    "engine": self._active_engine,
                }
                if stage_copy:
                    spike["stages"] = stage_copy
                if note:
                    spike["note"] = note
                self.spikes.append(spike)

    def sample(self, *, status: str = "stopped", poll_delay: float = 0.08,
               diagnostic_only: bool = False) -> PerfSample:
        """Take one real-time metric snapshot in Task-Manager-accurate system % and MB."""
        now = float(self._clock_probe())
        proc_cpu_now = float(self._cpu_time_probe())
        poll_ms = max(10.0, float(poll_delay) * 1000.0)
        with self._lock:
            worker_cycles = list(self._pending_worker_cycles)
            self._pending_worker_cycles.clear()
            self._pending_ui_ms.clear()
            prev_sample_mono = self._last_sample_mono
            self._last_sample_mono = now
            prev_batch_ts = self._last_worker_batch_ts
            if worker_cycles:
                self._last_worker_batch_ts = worker_cycles[-1][0]
            cuda_idx = self._active_cuda_index
            dml_idx = self._active_dml_index
            engine = self._active_engine
            ram_offset = self._graph_ram_offset_mb
            self_graph_ms = self._last_self_graph_ms
            self_graph_total_ms = self._self_graph_total_ms
            recent_worker = (now - self._last_worker_at) <= max(0.65, float(poll_delay) * 2.5)
            last_w_gpu_duty = self._last_worker_gpu_duty if recent_worker else 0.0
            monitor_hz = self._monitor_hz
            live_fps = self._live_fps
            live_fps_fresh = (
                status in ("running", "warning", "calibrating")
                and live_fps is not None
                and (now - self._live_fps_at) <= max(1.5, float(poll_delay) * 4.0)
            )
            # Rolling 1-second OS process CPU window (matches Task Manager & excludes sleep/DXGI wait).
            win = self._cpu_time_window
            if win and (now - win[-1][0]) > 3.0:
                win.clear()
            win.append((now, proc_cpu_now, self_graph_total_ms))
            while len(win) >= 2 and (now - win[1][0]) >= _CPU_AVG_WINDOW_S:
                win.popleft()
            anchor_mono, anchor_proc_cpu, anchor_self_ms = win[0]

        # Query process memory OUTSIDE lock; this probe itself is never billed into app CPU.
        raw_ram_mb = float(self._ram_probe())
        ram_mb = max(0.0, raw_ram_mb - ram_offset)
        if self._vram_probe is not None:
            vram_res = self._vram_probe(cuda_idx, dml_idx)
            if isinstance(vram_res, tuple):
                vram_mb, vram_budget_mb = float(vram_res[0]), float(vram_res[1])
            else:
                vram_mb, vram_budget_mb = float(vram_res), 0.0
        else:
            vram_mb, vram_budget_mb = process_vram_info(
                self._dxgi, cuda_index=cuda_idx, dml_index=dml_idx,
            )

        # Resolve active reference frame rate for diagnostic logging.
        if live_fps_fresh:
            fps_ref = max(_MIN_REF_FPS, min(_MAX_REF_FPS, float(live_fps)))
            fps_live = True
        else:
            fps_ref = max(24.0, min(_MAX_REF_FPS, float(monitor_hz)))
            fps_live = False
        frame_budget_ms = 1000.0 / fps_ref

        # Real process CPU % across all logical cores, strictly excluding perf-graph overhead.
        dt_wall_s = now - anchor_mono
        if dt_wall_s >= 0.05:
            delta_proc_cpu_ms = max(0.0, (proc_cpu_now - anchor_proc_cpu) * 1000.0)
            delta_self_ms = max(0.0, self_graph_total_ms - anchor_self_ms)
            net_cpu_ms = max(0.0, delta_proc_cpu_ms - delta_self_ms)
            cpu_pct = min(100.0, (net_cpu_ms / (dt_wall_s * 1000.0 * self._cpu_count)) * 100.0)
        else:
            cpu_pct = 0.0

        default_window_ms = PERF_SAMPLE_INTERVAL * 1000.0
        if prev_sample_mono is None:
            window_ms = default_window_ms
        else:
            elapsed_ms = (now - prev_sample_mono) * 1000.0
            window_ms = min(2000.0, elapsed_ms) if elapsed_ms >= 50.0 else default_window_ms

        # Synchronized GPU execution duty (% of wall time spent executing VaalAuras GPU kernels).
        if worker_cycles:
            sum_w_cpu = sum(item[1] for item in worker_cycles)
            sum_w_gpu = sum(item[2] for item in worker_cycles)
            sum_w_wall = sum_w_cpu + sum_w_gpu
            nominal_span_ms = len(worker_cycles) * poll_ms
            span_ms = None
            if prev_batch_ts is not None:
                measured_span_ms = (worker_cycles[-1][0] - prev_batch_ts) * 1000.0
                max_plausible = max(window_ms, nominal_span_ms) * 2.5
                if max(50.0, poll_ms * 0.5) <= measured_span_ms <= max_plausible:
                    span_ms = measured_span_ms
            if span_ms is None:
                span_ms = nominal_span_ms
            worker_window_ms = max(span_ms, sum_w_wall)
            worker_gpu_duty = sum_w_gpu / worker_window_ms
            with self._lock:
                self._last_worker_gpu_duty = worker_gpu_duty
            worker_gpu_pct = min(100.0, worker_gpu_duty * 100.0)
        elif status in ("running", "warning", "calibrating") and recent_worker:
            worker_gpu_pct = min(100.0, last_w_gpu_duty * 100.0)
        else:
            worker_gpu_pct = 0.0

        # Hardware Tensor Core utilization via NVML GPM (Hopper / Ada / Blackwell+ on CUDA).
        tensor_pct: float | None = None
        hmma_pct: float | None = None
        tensor_ms: float | None = None
        active_cuda = (not diagnostic_only and status in ("running", "warning", "calibrating")
                       and cuda_idx is not None)
        if active_cuda:
            tensor_res = None
            if self._tensor_probe is not None:
                try:
                    tensor_res = self._tensor_probe(cuda_idx)
                except Exception:
                    tensor_res = None
            elif self._nvml_gpm is not None:
                tensor_res = self._nvml_gpm.query_tensor_util(cuda_idx)
            if tensor_res is not None:
                if isinstance(tensor_res, tuple):
                    raw_any = float(tensor_res[0])
                    raw_hmma = float(tensor_res[1]) if len(tensor_res) > 1 else raw_any
                else:
                    raw_any = float(tensor_res)
                    raw_hmma = raw_any
                if math.isfinite(raw_any):
                    tensor_pct = max(0.0, min(100.0, raw_any))
                    hmma_pct = max(0.0, min(100.0, raw_hmma)) if math.isfinite(raw_hmma) else tensor_pct
                    tensor_ms = (tensor_pct / 100.0) * frame_budget_ms
                    with self._lock:
                        self._nvml_gpm_supported = True
        elif self._nvml_gpm is not None:
            self._nvml_gpm.reset()

        gpu_pct = max(worker_gpu_pct, tensor_pct) if tensor_pct is not None else worker_gpu_pct

        # True system-share per-frame equivalent (for optional diagnostic telemetry).
        cpu_ms = (cpu_pct / 100.0) * frame_budget_ms
        gpu_ms = (gpu_pct / 100.0) * frame_budget_ms

        snap = PerfSample(
            ts=now,
            rel_s=round(now - self.started_mono, 3),
            cpu_pct=round(max(0.0, cpu_pct), 1),
            gpu_pct=round(max(0.0, gpu_pct), 1),
            cpu_ms=round(max(0.0, cpu_ms), 2),
            gpu_ms=round(max(0.0, gpu_ms), 2),
            ram_mb=round(max(0.0, ram_mb), 1),
            vram_mb=round(max(0.0, vram_mb), 1),
            vram_budget_mb=round(max(0.0, vram_budget_mb), 1),
            self_graph_ms=round(max(0.0, self_graph_ms), 3),
            status=str(status),
            engine=engine,
            fps_ref=round(fps_ref, 1),
            fps_live=fps_live,
            tensor_pct=round(tensor_pct, 1) if tensor_pct is not None else None,
            tensor_ms=round(tensor_ms, 2) if tensor_ms is not None else None,
            hmma_pct=round(hmma_pct, 1) if hmma_pct is not None else None,
            worker_gpu_pct=round(max(0.0, worker_gpu_pct), 1),
            gpu_sampled=not diagnostic_only,
        )
        with self._lock:
            if not diagnostic_only:
                self.history.append(snap)
            self.session_samples.append(snap)
        return snap

    def latest(self) -> PerfSample | None:
        with self._lock:
            return self.history[-1] if self.history else None

    def snapshot_history(self) -> list[PerfSample]:
        with self._lock:
            return list(self.history)

    def build_session_report(
        self,
        *,
        settings: dict | None = None,
        gpus: list | tuple = (),
        monitors: list | tuple = (),
        status: str = "stopped",
    ) -> dict:
        """Assemble a sanitized JSON-serializable diagnostic session report."""
        now = float(self._clock_probe())
        with self._lock:
            samples = list(self.session_samples)
            events = list(self.events)
            events_overwritten = self._events_overwritten
            spikes = list(self.spikes)
            stage_avgs = {
                k: round(self._stage_sums[k] / max(1, self._stage_counts.get(k, 1)), 3)
                for k in sorted(self._stage_sums)
            }
            self_graph_vals = list(self._self_graph_samples)
            raw_cycle_cpu = list(self._raw_cycle_cpu)
            raw_cycle_gpu = list(self._raw_cycle_gpu)
            monitor_hz = self._monitor_hz
            engine = self._active_engine
            graph_ram_offset = self._graph_ram_offset_mb
            enabled = self._enabled

        torch_mod = sys.modules.get("torch")
        env = {
            "os": platform.platform(),
            "platform": sys.platform,
            "python": platform.python_version(),
            "compiled_native": __file__.endswith((".pyd", ".so")),
            "frozen": bool(getattr(sys, "frozen", False)),
            "desktop_session": os.environ.get("XDG_SESSION_TYPE") if sys.platform != "win32" else None,
            "cpu_count": os.cpu_count(),
            "torch_loaded": torch_mod is not None,
            "torch": getattr(torch_mod, "__version__", None),
            "torch_cuda": getattr(getattr(torch_mod, "version", None), "cuda", None),
            "torch_hip": getattr(getattr(torch_mod, "version", None), "hip", None),
            "cuda_available": bool(torch_mod is not None and torch_mod.cuda.is_available()),
            "nvml_gpm_supported": bool(
                self._nvml_gpm_supported or (self._nvml_gpm is not None and self._nvml_gpm.supported)
            ),
        }
        try:
            import onnxruntime as ort
            env["onnxruntime"] = getattr(ort, "__version__", None)
            env["ort_providers"] = list(ort.get_available_providers())
        except Exception:
            env["onnxruntime"] = None
        try:
            import cv2
            env["opencv"] = getattr(cv2, "__version__", None)
        except Exception:
            env["opencv"] = None

        gpu_list = []
        for gpu in gpus or ():
            gpu_list.append({
                "name": getattr(gpu, "name", str(gpu)),
                "vendor": getattr(gpu, "vendor", ""),
                "cuda_index": getattr(gpu, "cuda_index", None),
                "rocm_index": getattr(gpu, "rocm_index", None),
                "dml_index": getattr(gpu, "dml_index", None),
            })
        mon_list = [
            {
                "index": idx + 1,
                "width": m.get("width"),
                "height": m.get("height"),
                "left": m.get("left"),
                "top": m.get("top"),
            }
            for idx, m in enumerate(monitors or ())
            if isinstance(m, dict)
        ]

        sanitized_cfg = {}
        if isinstance(settings, dict):
            skills_cfg = settings.get("skills", {})
            sanitized_cfg = {
                "config_version": settings.get("config_version"),
                "detection_system": settings.get("detection_system"),
                "gpu_device": settings.get("gpu_device"),
                "monitor": settings.get("monitor"),
                "poll_delay": settings.get("poll_delay"),
                "app_theme": settings.get("app_theme"),
                "search_zones": settings.get("search_zones"),
                "overlay_graphics": settings.get("overlay_graphics"),
                "overlay_themes": settings.get("overlay_themes"),
                "show_overlay_in_hideouts": settings.get("show_overlay_in_hideouts"),
                "show_charms": settings.get("show_charms"),
                "show_flasks": settings.get("show_flasks"),
                "bar_visibility": settings.get("bar_visibility"),
                "ocr_tuning": settings.get("ocr_tuning"),
                "perf_monitor": settings.get("perf_monitor"),
                "buffs_enabled": settings.get("buffs", {}).get("enabled"),
                "debuffs_enabled": settings.get("debuffs", {}).get("enabled"),
                "skills": {
                    "enabled": skills_cfg.get("enabled"),
                    "auto_identify": skills_cfg.get("auto_identify"),
                    "separate_slots": skills_cfg.get("separate_slots"),
                    "show_cd_text": skills_cfg.get("show_cd_text"),
                    "show_early_glow": skills_cfg.get("show_early_glow"),
                    "detect_regions": skills_cfg.get("detect_regions"),
                    "slots": [
                        {
                            "id": s.get("id"),
                            "key": s.get("key"),
                            "name": s.get("name"),
                            "cooldown": s.get("cooldown"),
                            "dynamic_cd": s.get("dynamic_cd"),
                            "detect_id": s.get("detect_id"),
                            "show_early_glow": s.get("show_early_glow"),
                            "enabled": s.get("enabled"),
                        }
                        for s in skills_cfg.get("slots", ())
                        if isinstance(s, dict)
                    ],
                },
            }

        cpu_pct_vals = [s.cpu_pct for s in samples]
        gpu_pct_vals = [s.gpu_pct for s in samples if s.gpu_sampled]
        worker_gpu_pct_vals = [
            s.worker_gpu_pct if s.worker_gpu_pct is not None else s.gpu_pct
            for s in samples if s.gpu_sampled
        ]
        tensor_pct_vals = [s.tensor_pct for s in samples if s.tensor_pct is not None]
        tensor_ms_vals = [s.tensor_ms for s in samples if s.tensor_ms is not None]
        hmma_pct_vals = [s.hmma_pct for s in samples if s.hmma_pct is not None]
        cpu_vals = [s.cpu_ms for s in samples]
        gpu_vals = [s.gpu_ms for s in samples if s.gpu_sampled]
        tot_vals = [round(s.cpu_ms + s.gpu_ms, 3) for s in samples if s.gpu_sampled]
        ram_vals = [s.ram_mb for s in samples]
        vram_vals = [s.vram_mb for s in samples]

        perf_summary = {
            "metric_basis": "system_usage_pct",
            "cpu_count": self._cpu_count,
            "monitor_refresh_hz": round(monitor_hz, 1),
            "reference_fps": _series_stats([s.fps_ref for s in samples]),
            "sample_count": len(samples),
            "cpu_pct": _series_stats(cpu_pct_vals),
            "gpu_pct": _series_stats(gpu_pct_vals),
            "worker_gpu_pct": _series_stats(worker_gpu_pct_vals),
            "cpu_ms": _series_stats(cpu_vals),
            "gpu_ms": _series_stats(gpu_vals),
            "total_ms": _series_stats(tot_vals),
            "raw_cycle_ms": {
                "cpu_ms": _series_stats(raw_cycle_cpu),
                "gpu_ms": _series_stats(raw_cycle_gpu),
            },
            "ram_mb": _series_stats(ram_vals),
            "vram_mb": _series_stats(vram_vals),
            "stage_avg_ms": stage_avgs,
            "excluded_graph_overhead": {
                "render_ms": _series_stats(self_graph_vals),
                "ram_offset_mb": round(graph_ram_offset, 2),
            },
        }
        if tensor_pct_vals:
            perf_summary["tensor_pct"] = _series_stats(tensor_pct_vals)
            perf_summary["tensor_ms"] = _series_stats(tensor_ms_vals)
            perf_summary["hmma_tensor_pct"] = _series_stats(hmma_pct_vals)

        return {
            "schema_version": 3,
            "app": "VaalAuras",
            "app_version": APP_VERSION,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "session_started_utc": self.started_utc,
            "session_duration_s": round(max(0.0, now - self.started_mono), 2),
            "status": status,
            "active_engine": engine,
            "perf_graph_enabled": enabled,
            "environment": env,
            "gpus": gpu_list,
            "monitors": mon_list,
            "settings": sanitized_cfg,
            "performance_summary": perf_summary,
            "spikes_over_20ms": spikes,
            "events": events,
            "events_overwritten": events_overwritten,
            "samples_format": ["rel_s", "cpu_pct", "gpu_pct", "ram_mb", "vram_mb"],
            "samples": [
                [s.rel_s, s.cpu_pct, s.gpu_pct if s.gpu_sampled else None, s.ram_mb, s.vram_mb]
                for s in samples
            ],
        }

    def save_session_log(
        self,
        path: str | os.PathLike,
        *,
        settings: dict | None = None,
        gpus: list | tuple = (),
        monitors: list | tuple = (),
        status: str = "stopped",
        crash_log: str | None = None,
    ) -> Path:
        """Write the full diagnostic session report atomically to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        report = self.build_session_report(
            settings=settings, gpus=gpus, monitors=monitors, status=status,
        )
        if crash_log:
            report["current_run_crash_log"] = crash_log[:128_000]
        data = _encode_session_report(report)
        temporary = None
        try:
            with NamedTemporaryFile(
                mode="wb", dir=target.parent, delete=False, suffix=".tmp"
            ) as handle:
                temporary = Path(handle.name)
                handle.write(data)
            temporary.replace(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        self.record_event("session", "Saved session log.")
        return target


# ---------------------------------------------------------------------------
# VaalAuras System Resource Monitor Widgets (App-embedded & In-Game Overlay)
# ---------------------------------------------------------------------------

def _short_engine_badge(engine: str) -> str:
    raw = str(engine or "Idle").strip()
    upper = raw.upper()
    if not raw or upper == "IDLE":
        return "IDLE"
    if "CUDA" in upper:
        return "CUDA"
    if "ROCM" in upper or "HIP" in upper:
        return "ROCM"
    if "DIRECTML" in upper or upper == "DML":
        return "DML"
    if upper == "CPU":
        return "CPU"
    return upper[:10]


class PerfGraphWidget(tk.Frame):
    """Compact dark system resource monitor (CPU/GPU % load + RAM/VRAM MB)."""

    _CPU_COLOR = "#e54d4d"
    _CPU_FILL = "#260e13"
    _CPU_DOT = "#ff7a7a"
    _GPU_COLOR = "#4f86ff"
    _GPU_FILL = "#0d1b3b"
    _GPU_DOT = "#85aeff"
    _TENSOR_COLOR = "#b377ff"
    _TENSOR_DOT = "#d4b3ff"
    _RAM_COLOR = "#1fb59c"
    _VRAM_COLOR = "#e08a2e"
    _PLOT_BG = "#07060a"
    _PLOT_BORDER = "#221f2b"
    _CARD_BG = "#121018"
    _CARD_BORDER = "#23202d"
    _TRACK_BG = "#1c1925"
    _GRID_COLOR = "#1e1b26"
    _HEADER_GOLD = "#cbb386"
    _MUTED_TEXT = "#8e8999"
    _VALUE_TEXT = "#f2eff7"
    _PCT_SCALE_STEPS = (10.0, 25.0, 50.0, 100.0)
    _MS_SCALE_STEPS = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0)

    def __init__(
        self,
        parent,
        *,
        width: int = 264,
        height: int = 136,
        bg: str = "#0b0a0e",
        border: str = "#2a2630",
        show_border: bool = True,
        unit_mode: str = "ms",
        header_prefix: str = "VAALAURAS · ",
    ):
        super().__init__(
            parent,
            bg=bg,
            highlightthickness=1 if show_border else 0,
            highlightbackground=border,
            bd=0,
        )
        self._graph_w = int(width)
        self._graph_h = int(height)
        self._bg = bg
        self._unit_mode = unit_mode if unit_mode in PERF_UNIT_MODES else "ms"
        self._scale_pct = self._PCT_SCALE_STEPS[0]
        self._scale_ms = self._MS_SCALE_STEPS[0]
        self._last_texts = {}
        self._last_bars = {}

        self.canvas = tk.Canvas(
            self,
            width=self._graph_w,
            height=self._graph_h,
            bg=bg,
            bd=0,
            highlightthickness=0,
        )
        self.canvas.pack(fill="both", expand=True)

        self._header_prefix = header_prefix
        init_ms = self._unit_mode == "ms"
        self._basis_text = self.canvas.create_text(
            9, 12,
            text=f"{self._header_prefix}IDLE", fill=self._HEADER_GOLD,
            font=("Segoe UI", 7, "bold"), anchor="w",
        )
        self._scale_text = self.canvas.create_text(
            self._graph_w - 9, 12,
            text="0–2 ms" if init_ms else "0–10%", fill=self._MUTED_TEXT,
            font=("Segoe UI", 7, "bold"), anchor="e",
        )

        # Recessed chart well
        self._gx0 = 8
        self._gy0 = 22
        self._gx1 = self._graph_w - 8
        self._gy1 = self._graph_h - 60
        self._gw = max(20, self._gx1 - self._gx0)
        self._gh = max(20, self._gy1 - self._gy0)

        self.canvas.create_rectangle(
            self._gx0, self._gy0, self._gx1, self._gy1,
            fill=self._PLOT_BG, outline=self._PLOT_BORDER, width=1,
        )
        # Under-curve shaded areas
        y_base = self._gy1 - 1
        flat_poly = [self._gx0 + 1, y_base, self._gx1 - 1, y_base, self._gx1 - 1, y_base, self._gx0 + 1, y_base]
        self._cpu_fill = self.canvas.create_polygon(*flat_poly, fill=self._CPU_FILL, outline="")
        self._gpu_fill = self.canvas.create_polygon(*flat_poly, fill=self._GPU_FILL, outline="", state="hidden")

        # Subtle midpoint dashed gridline (50% of active Y scale)
        mid_y = self._gy0 + self._gh / 2.0
        self.canvas.create_line(
            self._gx0 + 1, mid_y, self._gx1 - 1, mid_y,
            fill=self._GRID_COLOR, width=1, dash=(2, 4),
        )

        # Crisp traces (GPU sapphire behind Tensor violet behind CPU crimson)
        flat_line = [self._gx0 + 1, y_base, self._gx1 - 1, y_base]
        self._gpu_line = self.canvas.create_line(*flat_line, fill=self._GPU_COLOR, width=1.5, state="hidden")
        self._tensor_line = self.canvas.create_line(*flat_line, fill=self._TENSOR_COLOR, width=1.3, state="hidden")
        self._cpu_line = self.canvas.create_line(*flat_line, fill=self._CPU_COLOR, width=1.7)
        self._gpu_dot = self.canvas.create_oval(
            self._gx1 - 3, y_base - 2, self._gx1 + 1, y_base + 2,
            fill=self._GPU_DOT, outline="", state="hidden",
        )
        self._tensor_dot = self.canvas.create_oval(
            self._gx1 - 3, y_base - 2, self._gx1 + 1, y_base + 2,
            fill=self._TENSOR_DOT, outline="", state="hidden",
        )
        self._cpu_dot = self.canvas.create_oval(
            self._gx1 - 3, y_base - 2, self._gx1 + 1, y_base + 2,
            fill=self._CPU_DOT, outline="", state="hidden",
        )
        # Clean inner hairline border on top of traces
        self.canvas.create_rectangle(
            self._gx0, self._gy0, self._gx1, self._gy1,
            fill="", outline=self._PLOT_BORDER, width=1,
        )

        # Bottom 2x2 obsidian metric cards with thin micro-progress bars
        col_gap = 6
        row_gap = 5
        grid_top = self._gy1 + 6
        col_w = (self._graph_w - 16 - col_gap) // 2
        row_h = 22
        tag_font = ("Segoe UI", 7, "bold")
        val_font = ("Segoe UI", 8, "bold")
        init_zero = "0.00 ms" if init_ms else "0.0%"
        specs = (
            ("cpu", 0, 0, self._CPU_COLOR, "CPU", init_zero),
            ("gpu", 1, 0, self._GPU_COLOR, "GPU", init_zero),
            ("ram", 0, 1, self._RAM_COLOR, "RAM", "0 MB"),
            ("vram", 1, 1, self._VRAM_COLOR, "VRAM", "0 MB"),
        )
        self._cells = {}
        for key, row_idx, col_idx, color, tag, default_val in specs:
            x0 = self._gx0 + col_idx * (col_w + col_gap)
            y0 = grid_top + row_idx * (row_h + row_gap)
            x1 = x0 + col_w
            y1 = y0 + row_h
            self.canvas.create_rectangle(
                x0, y0, x1, y1, fill=self._CARD_BG, outline=self._CARD_BORDER, width=1,
            )
            # Left color indicator stripe
            self.canvas.create_rectangle(
                x0 + 1, y0 + 1, x0 + 3, y1 - 1, fill=color, outline="",
            )
            text_y = y0 + 9
            tag_id = self.canvas.create_text(
                x0 + 8, text_y, text=tag, fill=self._MUTED_TEXT, font=tag_font, anchor="w",
            )
            val_id = self.canvas.create_text(
                x1 - 6, text_y, text=default_val, fill=self._VALUE_TEXT, font=val_font, anchor="e",
            )
            bx0, bx1 = x0 + 7, x1 - 6
            by0, by1 = y1 - 4, y1 - 2
            self.canvas.create_rectangle(bx0, by0, bx1, by1, fill=self._TRACK_BG, outline="")
            bar_id = self.canvas.create_rectangle(
                bx0, by0, bx0, by1, fill=color, outline="", state="hidden",
            )
            self._cells[key] = (tag, tag_id, bx0, by0, bx1, by1, bar_id, val_id)

    def _set_cell(self, key: str, value_str: str, fill_frac: float, *, tag_override: str | None = None) -> None:
        default_tag, tag_id, bx0, by0, bx1, by1, bar_id, val_id = self._cells[key]
        tag = tag_override if tag_override is not None else default_tag
        tag_cache_key = f"_tag_{key}"
        if self._last_texts.get(tag_cache_key) != tag:
            self._last_texts[tag_cache_key] = tag
            self.canvas.itemconfigure(tag_id, text=tag)
        frac = max(0.0, min(1.0, float(fill_frac)))
        bar_w = max(3, round((bx1 - bx0) * frac)) if frac > 0.0 else 0
        if self._last_bars.get(key) != bar_w:
            self._last_bars[key] = bar_w
            if bar_w > 0:
                self.canvas.coords(bar_id, bx0, by0, bx0 + bar_w, by1)
                self.canvas.itemconfigure(bar_id, state="normal")
            else:
                self.canvas.itemconfigure(bar_id, state="hidden")
        summary = f"{tag}: {value_str}"
        if self._last_texts.get(key) != summary:
            self._last_texts[key] = summary
            self.canvas.itemconfigure(val_id, text=value_str)

    def set_unit_mode(self, unit_mode: str) -> None:
        mode = unit_mode if unit_mode in PERF_UNIT_MODES else "ms"
        if mode == self._unit_mode:
            return
        self._unit_mode = mode
        self._scale_pct = self._PCT_SCALE_STEPS[0]
        self._scale_ms = self._MS_SCALE_STEPS[0]
        if not self._last_texts:
            scale_label = "0–2 ms" if mode == "ms" else "0–10%"
            zero_val = "0.00 ms" if mode == "ms" else "0.0%"
            self.canvas.itemconfigure(self._scale_text, text=scale_label)
            self._set_cell("cpu", zero_val, 0.0)
            self._set_cell("gpu", zero_val, 0.0)

    def _pick_scale(self, peak: float, *, ms_mode: bool = False) -> float:
        # Pick clean round milestone with mild downward hysteresis to avoid scale flicker.
        steps = self._MS_SCALE_STEPS if ms_mode else self._PCT_SCALE_STEPS
        current = self._scale_ms if ms_mode else self._scale_pct
        target = steps[-1]
        for step in steps:
            if peak <= step:
                target = step
                break
        if ms_mode and peak > steps[-1]:
            target = math.ceil(peak / 16.0) * 16.0
        if target > current:
            current = target
        elif target < current:
            # Step down only once peak sits comfortably below the lower milestone.
            if peak <= target * 0.85:
                current = target
        if ms_mode:
            self._scale_ms = current
        else:
            self._scale_pct = current
        return current

    @staticmethod
    def _format_ms(val: float) -> str:
        if val >= 10.0:
            return f"{val:.1f} ms"
        return f"{val:.2f} ms"

    def update_samples(self, samples: list[PerfSample]) -> None:
        """Update the dual CPU/GPU waveforms and 2x2 system metric cards in place."""
        ms_mode = self._unit_mode == "ms"
        if not samples:
            scale_label = "0–2 ms" if ms_mode else "0–10%"
            if self._last_texts.get("_scale") != scale_label:
                self._last_texts["_scale"] = scale_label
                self.canvas.itemconfigure(self._scale_text, text=scale_label)
            zero_val = "0.00 ms" if ms_mode else "0.0%"
            self._set_cell("cpu", zero_val, 0.0)
            self._set_cell("gpu", zero_val, 0.0)
            self._set_cell("ram", "0 MB", 0.0)
            self._set_cell("vram", "0 MB", 0.0)
            self.canvas.itemconfigure(self._cpu_dot, state="hidden")
            self.canvas.itemconfigure(self._gpu_dot, state="hidden")
            self.canvas.itemconfigure(self._tensor_line, state="hidden")
            self.canvas.itemconfigure(self._tensor_dot, state="hidden")
            return

        latest = samples[-1]
        badge = _short_engine_badge(latest.engine)
        fps_ref = max(_MIN_REF_FPS, min(_MAX_REF_FPS, float(getattr(latest, "fps_ref", 60.0) or 60.0)))
        fps_live = bool(getattr(latest, "fps_live", False))
        if ms_mode:
            fps_tag = f"{round(fps_ref)} {'FPS' if fps_live else 'HZ'}"
            basis_label = f"{self._header_prefix}{badge} · {fps_tag}"
        else:
            basis_label = f"{self._header_prefix}{badge}"
        if self._last_texts.get("_basis") != basis_label:
            self._last_texts["_basis"] = basis_label
            self.canvas.itemconfigure(self._basis_text, text=basis_label)

        if ms_mode:
            peak = max((max(s.cpu_ms, s.gpu_ms) for s in samples), default=0.0)
            scale = self._pick_scale(peak, ms_mode=True)
            scale_label = f"0–{int(round(scale))} ms"
        else:
            peak = max((max(s.cpu_pct, s.gpu_pct) for s in samples), default=0.0)
            scale = self._pick_scale(peak, ms_mode=False)
            scale_label = f"0–{int(round(scale))}%"
        if self._last_texts.get("_scale") != scale_label:
            self._last_texts["_scale"] = scale_label
            self.canvas.itemconfigure(self._scale_text, text=scale_label)

        n = len(samples)
        span = max(1, _GRAPH_HISTORY_LEN - 1)
        x_step = (self._gw - 4) / span
        x_end = self._gx1 - 2
        x_start = x_end - (n - 1) * x_step
        y_base = self._gy1 - 2
        y_span = self._gh - 5

        cpu_coords = []
        gpu_coords = []
        tensor_coords = []
        any_gpu = False
        any_tensor = False
        gpu_threshold = 0.005 if ms_mode else 0.05
        for idx, sample in enumerate(samples):
            x = x_start + idx * x_step
            cpu_val = sample.cpu_ms if ms_mode else sample.cpu_pct
            gpu_val = sample.gpu_ms if ms_mode else sample.gpu_pct
            raw_t = (sample.tensor_ms if ms_mode else sample.tensor_pct)
            tensor_val = float(raw_t) if raw_t is not None else 0.0
            cpu_y = y_base - min(1.0, cpu_val / scale) * y_span
            gpu_y = y_base - min(1.0, gpu_val / scale) * y_span
            tensor_y = y_base - min(1.0, tensor_val / scale) * y_span
            if gpu_val > gpu_threshold:
                any_gpu = True
            if tensor_val > gpu_threshold:
                any_tensor = True
            cpu_coords.extend((x, cpu_y))
            gpu_coords.extend((x, gpu_y))
            tensor_coords.extend((x, tensor_y))
        if n == 1:
            cpu_y = cpu_coords[1]
            gpu_y = gpu_coords[1]
            tensor_y = tensor_coords[1]
            cpu_coords = [self._gx0 + 2, cpu_y, x_end, cpu_y]
            gpu_coords = [self._gx0 + 2, gpu_y, x_end, gpu_y]
            tensor_coords = [self._gx0 + 2, tensor_y, x_end, tensor_y]

        dot_min_y = self._gy0 + 3
        dot_max_y = self._gy1 - 3
        cpu_poly = [cpu_coords[0], self._gy1 - 1, *cpu_coords, cpu_coords[-2], self._gy1 - 1]
        self.canvas.coords(self._cpu_fill, *cpu_poly)
        self.canvas.coords(self._cpu_line, *cpu_coords)
        cx = cpu_coords[-2]
        cy = max(dot_min_y, min(dot_max_y, cpu_coords[-1]))
        self.canvas.coords(self._cpu_dot, cx - 2, cy - 2, cx + 2, cy + 2)
        self.canvas.itemconfigure(self._cpu_dot, state="normal")

        latest_gpu_val = latest.gpu_ms if ms_mode else latest.gpu_pct
        if any_gpu:
            gpu_poly = [gpu_coords[0], self._gy1 - 1, *gpu_coords, gpu_coords[-2], self._gy1 - 1]
            self.canvas.coords(self._gpu_fill, *gpu_poly)
            self.canvas.itemconfigure(self._gpu_fill, state="normal")
            self.canvas.coords(self._gpu_line, *gpu_coords)
            self.canvas.itemconfigure(self._gpu_line, state="normal")
            if latest_gpu_val > gpu_threshold:
                gx = gpu_coords[-2]
                gy = max(dot_min_y, min(dot_max_y, gpu_coords[-1]))
                self.canvas.coords(self._gpu_dot, gx - 2, gy - 2, gx + 2, gy + 2)
                self.canvas.itemconfigure(self._gpu_dot, state="normal")
            else:
                self.canvas.itemconfigure(self._gpu_dot, state="hidden")
        else:
            self.canvas.itemconfigure(self._gpu_fill, state="hidden")
            self.canvas.itemconfigure(self._gpu_line, state="hidden")
            self.canvas.itemconfigure(self._gpu_dot, state="hidden")

        latest_tensor_raw = latest.tensor_ms if ms_mode else latest.tensor_pct
        latest_tensor_val = float(latest_tensor_raw) if latest_tensor_raw is not None else 0.0
        if any_tensor:
            self.canvas.coords(self._tensor_line, *tensor_coords)
            self.canvas.itemconfigure(self._tensor_line, state="normal")
            if latest_tensor_val > gpu_threshold:
                tx = tensor_coords[-2]
                ty = max(dot_min_y, min(dot_max_y, tensor_coords[-1]))
                self.canvas.coords(self._tensor_dot, tx - 2, ty - 2, tx + 2, ty + 2)
                self.canvas.itemconfigure(self._tensor_dot, state="normal")
            else:
                self.canvas.itemconfigure(self._tensor_dot, state="hidden")
        else:
            self.canvas.itemconfigure(self._tensor_line, state="hidden")
            self.canvas.itemconfigure(self._tensor_dot, state="hidden")

        # Update 2x2 cards (bars directly reflect true share of system CPU/GPU and memory)
        ram_ref = 1024.0
        vram_ref = latest.vram_budget_mb if latest.vram_budget_mb >= 512.0 else 2048.0
        gpu_tag = "GPU·TC" if latest.tensor_pct is not None else "GPU"
        if ms_mode:
            frame_budget = 1000.0 / fps_ref
            self._set_cell("cpu", self._format_ms(latest.cpu_ms), min(1.0, latest.cpu_ms / frame_budget))
            self._set_cell(
                "gpu", self._format_ms(latest.gpu_ms), min(1.0, latest.gpu_ms / frame_budget), tag_override=gpu_tag
            )
        else:
            self._set_cell("cpu", f"{latest.cpu_pct:.1f}%", min(1.0, latest.cpu_pct / 100.0))
            self._set_cell(
                "gpu", f"{latest.gpu_pct:.1f}%", min(1.0, latest.gpu_pct / 100.0), tag_override=gpu_tag
            )
        self._set_cell("ram", f"{round(latest.ram_mb)} MB", min(1.0, latest.ram_mb / ram_ref))
        self._set_cell("vram", f"{round(latest.vram_mb)} MB", min(1.0, latest.vram_mb / vram_ref))


class PerfOverlayWindow:
    """Click-through borderless in-game overlay displaying the VaalAuras system resource monitor."""

    WIDTH = 264
    HEIGHT = 136
    MARGIN = 14

    def __init__(self, root, *, unit_mode: str = "ms"):
        self.root = root
        self.window = tk.Toplevel(root)
        self.window.withdraw()
        self.window.overrideredirect(True)
        self.window.configure(bg="#0a090d")
        try:
            self.window.attributes("-topmost", True)
        except tk.TclError:
            pass
        if sys.platform == "win32":
            try:
                self.window.attributes("-alpha", 0.88)
            except tk.TclError:
                pass
        self.graph = PerfGraphWidget(
            self.window, width=self.WIDTH, height=self.HEIGHT,
            bg="#0a090d", border="#2a2630", show_border=False, unit_mode=unit_mode,
            header_prefix="",
        )
        self.graph.pack(fill="both", expand=True)
        self._visible = False
        self._last_geometry = None
        if sys.platform != "win32":
            configure_linux_overlay(self.window)
        else:
            self.window.update_idletasks()
            make_click_through(self.window)

    def set_unit_mode(self, unit_mode: str) -> None:
        self.graph.set_unit_mode(unit_mode)

    def position_on_monitor(self, monitor: dict, corner: str = "Top-Right") -> None:
        if not monitor:
            return
        left = int(monitor.get("left", 0))
        top = int(monitor.get("top", 0))
        mw = int(monitor.get("width", 1920))
        mh = int(monitor.get("height", 1080))
        margin = self.MARGIN
        if corner == "Top-Left":
            x, y = left + margin, top + margin
        elif corner == "Bottom-Left":
            x, y = left + margin, top + mh - self.HEIGHT - margin
        elif corner == "Bottom-Right":
            x, y = left + mw - self.WIDTH - margin, top + mh - self.HEIGHT - margin
        else:
            x, y = left + mw - self.WIDTH - margin, top + margin
        geom = f"{self.WIDTH}x{self.HEIGHT}+{x}+{y}"
        if geom != self._last_geometry:
            self._last_geometry = geom
            self.window.geometry(geom)

    def set_visible(self, visible: bool) -> None:
        flag = bool(visible)
        if flag == self._visible:
            return
        self._visible = flag
        if flag:
            self.window.deiconify()
            if sys.platform != "win32":
                configure_linux_overlay(self.window)
            else:
                make_click_through(self.window)
        else:
            self.window.withdraw()

    def update_samples(self, samples: list[PerfSample]) -> None:
        if self._visible:
            self.graph.update_samples(samples)

    def destroy(self) -> None:
        self._visible = False
        if self.window is not None:
            try:
                if self.window.winfo_exists():
                    self.window.destroy()
            except tk.TclError:
                pass
            self.window = None
