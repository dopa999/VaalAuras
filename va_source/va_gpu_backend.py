"""GPU enumeration, Detection System selection (CUDA NVIDIA / ROCm AMD / DirectML), and DirectML OCR backend."""

from __future__ import annotations

import copy
import ctypes
import gc
import importlib.metadata
import importlib.util
import os
import sys
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from va_config import (
    DATA_DIR,
    DETECTION_SYSTEM_CUDA,
    DETECTION_SYSTEM_DIRECTML,
    DETECTION_SYSTEM_ROCM,
    available_detection_systems,
    normalize_detection_system,
)
from va_gc import can_collect_here
from va_perf_monitor import add_thread_gpu_ms, is_perf_tracking_active, trim_process_working_set


def _get_torch():
    mod = globals().get("torch")
    if mod is not None:
        return mod
    import torch as _torch
    globals()["torch"] = _torch
    return _torch


_TORCH_CLASSES_BUILT = False


def _ensure_torch_classes():
    global _TORCH_CLASSES_BUILT
    if _TORCH_CLASSES_BUILT:
        return
    _torch = _get_torch()

    class _CrnnFeExportWrapper(_torch.nn.Module):
        """Exports EasyOCR CRNN VGG FeatureExtraction + vertical mean without AdaptiveAvgPool2d(None, 1)."""

        def __init__(self, fe: _torch.nn.Module):
            super().__init__()
            self.fe = fe

        def forward(self, x: _torch.Tensor) -> _torch.Tensor:
            return self.fe(x).permute(0, 3, 1, 2).mean(dim=3)

    class _CrnnSeqExportWrapper(_torch.nn.Module):
        """Exports EasyOCR CRNN BidirectionalLSTM sequence modeling + linear prediction head."""

        def __init__(self, seq: _torch.nn.Module, pred: _torch.nn.Module):
            super().__init__()
            self.seq = seq
            self.pred = pred

        def forward(self, feat: _torch.Tensor) -> _torch.Tensor:
            return self.pred(self.seq(feat).contiguous())

    class _DirectMLCraftModule(_torch.nn.Module):
        """Drop-in torch.nn.Module wrapper executing EasyOCR CRAFT on ONNX Runtime DirectML."""

        is_directml = True

        def __init__(self, session, *, onnx_path: Path | None = None):
            super().__init__()
            self._session = session
            self._onnx_path = onnx_path
            self._cpu_fallback = None
            self.on_fallback = None

        def _run_cpu_fallback(self, arr: np.ndarray):
            if self._cpu_fallback is None and self._onnx_path is not None and self._onnx_path.is_file():
                self._cpu_fallback = _acquire_pooled_session(
                    ("cpu", str(self._onnx_path)),
                    lambda p=self._onnx_path: _create_cpu_ort_session(p),
                )
            if self._cpu_fallback is None:
                raise RuntimeError("DirectML CRAFT failed and CPU fallback model is unavailable")
            return self._cpu_fallback.run(["y", "feature"], {"input": arr})

        def forward(self, x: _torch.Tensor):
            arr = np.ascontiguousarray(x.detach().cpu().numpy(), dtype=np.float32)
            if self._session is not None:
                try:
                    y_np, feat_np = self._session.run(["y", "feature"], {"input": arr})
                    return _torch.from_numpy(y_np), _torch.from_numpy(feat_np)
                except Exception as error:
                    if self._onnx_path is None:
                        raise
                    # Release the failed DirectML session before retrying on CPU.
                    session, self._session = self._session, None
                    if isinstance(session, _PooledOrtSession):
                        _release_pooled_session(session)
                    if self.on_fallback is not None:
                        self.on_fallback("CRAFT", type(error).__name__)
            y_np, feat_np = self._run_cpu_fallback(arr)
            return _torch.from_numpy(y_np), _torch.from_numpy(feat_np)

        def release(self):
            session, self._session = self._session, None
            cpu_fb, self._cpu_fallback = self._cpu_fallback, None
            if isinstance(session, _PooledOrtSession):
                _release_pooled_session(session)
            if isinstance(cpu_fb, _PooledOrtSession):
                _release_pooled_session(cpu_fb)

    class _DirectMLCrnnModule(_torch.nn.Module):
        """Drop-in torch.nn.Module running CRNN CNN features on DirectML GPU + BiLSTM on ORT CPU.

        Uses a single safe FP32 DirectML session (with optional static buckets) and falls back
        transparently to CPU ORT if DirectML encounters a runtime or device-removed error.
        """

        is_directml = True

        def __init__(
            self,
            fe_session,
            seq_session,
            *,
            static_buckets: dict[int, object] | None = None,
            static_width: int = _CRNN_STATIC_WIDTH,
            static_fp16: bool = False,
            img_h: int = 64,
            fe_onnx_path: Path | None = None,
        ):
            super().__init__()
            self._fe_session = fe_session
            self._seq_session = seq_session
            self._fe_onnx_path = fe_onnx_path
            self._fe_cpu_fallback = None
            self.on_fallback = None
            self._static_buckets = dict(static_buckets) if static_buckets else {}
            self._sorted_buckets = tuple(sorted(self._static_buckets))
            self._static_width = int(static_width)
            self._static_dtype = np.float16 if static_fp16 else np.float32
            self._img_h = int(img_h)
            self._staging = {
                b: np.empty((b, 1, self._img_h, self._static_width), dtype=self._static_dtype)
                for b in self._sorted_buckets
            }

        def _run_static_fe(self, arr: np.ndarray) -> np.ndarray:
            b, _c, _h, w = arr.shape
            steps = max(1, (w // 4) - 1)
            src = arr.astype(self._static_dtype, copy=False)
            out_feats = []
            pos = 0
            max_bk = self._sorted_buckets[-1]
            while pos < b:
                rem = b - pos
                bk = next((k for k in self._sorted_buckets if k >= rem), max_bk)
                take = min(rem, bk)
                buf = self._staging[bk]
                buf[:take, :, :, :w] = src[pos : pos + take]
                if w < self._static_width:
                    buf[:take, :, :, w:] = src[pos : pos + take, :, :, w - 1 : w]
                if take < bk:
                    buf[take:] = buf[take - 1 : take]
                feat = self._static_buckets[bk].run(["feat"], {"input": buf})[0]
                sliced = feat[:take, :steps, :]
                out_feats.append(sliced.astype(np.float32, copy=False))
                pos += take
            return np.concatenate(out_feats, axis=0) if len(out_feats) > 1 else np.ascontiguousarray(out_feats[0], dtype=np.float32)

        def _release_dml_fe_sessions(self):
            fe_session, self._fe_session = self._fe_session, None
            static_buckets, self._static_buckets = self._static_buckets, {}
            self._sorted_buckets = ()
            self._staging.clear()
            for sess in static_buckets.values():
                if isinstance(sess, _PooledOrtSession):
                    _release_pooled_session(sess)
            if isinstance(fe_session, _PooledOrtSession):
                _release_pooled_session(fe_session)

        def _run_fe_cpu_fallback(self, arr: np.ndarray) -> np.ndarray:
            if self._fe_cpu_fallback is None and self._fe_onnx_path is not None and self._fe_onnx_path.is_file():
                self._fe_cpu_fallback = _acquire_pooled_session(
                    ("cpu", str(self._fe_onnx_path)),
                    lambda p=self._fe_onnx_path: _create_cpu_ort_session(p),
                )
            if self._fe_cpu_fallback is None:
                raise RuntimeError("DirectML CRNN failed and CPU fallback model is unavailable")
            return self._fe_cpu_fallback.run(["feat"], {"input": arr})[0]

        def forward(self, x: _torch.Tensor, text=None) -> _torch.Tensor:
            arr = np.ascontiguousarray(x.detach().cpu().numpy(), dtype=np.float32)
            feat = None
            if self._sorted_buckets or self._fe_session is not None:
                try:
                    if (self._sorted_buckets
                            and arr.ndim == 4
                            and arr.shape[1] == 1
                            and arr.shape[2] == self._img_h
                            and arr.shape[3] <= self._static_width):
                        feat = self._run_static_fe(arr)
                    else:
                        feat = self._fe_session.run(["feat"], {"input": arr})[0]
                except Exception as error:
                    if self._fe_onnx_path is None:
                        raise
                    self._release_dml_fe_sessions()
                    if self.on_fallback is not None:
                        self.on_fallback("CRNN", type(error).__name__)
            if feat is None:
                feat = self._run_fe_cpu_fallback(arr)
            logits = self._seq_session.run(["logits"], {"feat": feat})[0]
            return _torch.from_numpy(logits)

        def release(self):
            self._release_dml_fe_sessions()
            seq_session, self._seq_session = self._seq_session, None
            fe_cpu_fb, self._fe_cpu_fallback = self._fe_cpu_fallback, None
            if isinstance(seq_session, _PooledOrtSession):
                _release_pooled_session(seq_session)
            if isinstance(fe_cpu_fb, _PooledOrtSession):
                _release_pooled_session(fe_cpu_fb)

    globals()["_CrnnFeExportWrapper"] = _CrnnFeExportWrapper
    globals()["_CrnnSeqExportWrapper"] = _CrnnSeqExportWrapper
    globals()["_DirectMLCraftModule"] = _DirectMLCraftModule
    globals()["_DirectMLCrnnModule"] = _DirectMLCrnnModule
    _TORCH_CLASSES_BUILT = True


def __getattr__(name: str):
    if name == "torch":
        return _get_torch()
    if name in ("_CrnnFeExportWrapper", "_CrnnSeqExportWrapper", "_DirectMLCraftModule", "_DirectMLCrnnModule"):
        _ensure_torch_classes()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_VENDOR_NAMES = {
    0x10DE: "NVIDIA",
    0x1002: "AMD",
    0x1022: "AMD",
    0x8086: "Intel",
}
_DXGI_ADAPTER_FLAG_SOFTWARE = 0x2
_ONNX_CACHE_VERSION = "v2"
_CRNN_STATIC_WIDTH = 256
_CRNN_STATIC_BATCHES = (1, 4, 8)


@dataclass(frozen=True)
class GpuAdapter:
    """Represents a physical GPU adapter addressable by DirectML, NVIDIA CUDA, and/or AMD ROCm/HIP."""

    name: str
    vendor: str
    dml_index: int | None
    cuda_index: int | None
    vram_mb: int = 0
    key: str = ""
    rocm_index: int | None = None

    def __post_init__(self):
        if not self.key:
            tag = (f"dml{self.dml_index}" if self.dml_index is not None
                   else f"cuda{self.cuda_index}" if self.cuda_index is not None
                   else f"rocm{self.rocm_index}" if self.rocm_index is not None
                   else "gpu")
            object.__setattr__(self, "key", f"{tag}:{self.name}")

    @property
    def supports_cuda(self) -> bool:
        return self.cuda_index is not None

    @property
    def supports_rocm(self) -> bool:
        return self.rocm_index is not None

    @property
    def supports_directml(self) -> bool:
        return self.dml_index is not None


@dataclass(frozen=True)
class ResolvedDetectionBackend:
    """Concrete runtime backend resolved from user settings and available hardware."""

    requested_system: str
    active_system: str          # "CUDA NVIDIA", "ROCm AMD", "DirectML", or "CPU"
    torch_device: torch.device
    cuda_index: int | None
    dml_index: int | None
    gpu_name: str
    gpu_key: str
    fallback_reason: str | None = None
    rocm_index: int | None = None

    @property
    def use_cuda(self) -> bool:
        return self.active_system == DETECTION_SYSTEM_CUDA

    @property
    def use_rocm(self) -> bool:
        return self.active_system == DETECTION_SYSTEM_ROCM

    @property
    def use_torch_gpu(self) -> bool:
        return self.active_system in (DETECTION_SYSTEM_CUDA, DETECTION_SYSTEM_ROCM)

    @property
    def use_directml(self) -> bool:
        return self.active_system == DETECTION_SYSTEM_DIRECTML

    @property
    def torch_gpu_index(self) -> int | None:
        return self.rocm_index if self.use_rocm else self.cuda_index


def _vendor_from_name(name: str, vendor_id: int | None = None) -> str:
    if vendor_id in _VENDOR_NAMES:
        return _VENDOR_NAMES[vendor_id]
    lowered = (name or "").casefold()
    if any(tok in lowered for tok in ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla")):
        return "NVIDIA"
    if any(tok in lowered for tok in ("amd", "radeon", "ati")):
        return "AMD"
    if any(tok in lowered for tok in ("intel", "arc", "uhd", "iris", "hd graphics")):
        return "Intel"
    return "Unknown"


def _normalize_gpu_name(name: str) -> str:
    return " ".join((name or "").casefold().replace("(tm)", "").replace("(r)", "").split())


def _enum_dxgi_adapters() -> list[dict]:
    """Enumerate Windows DXGI hardware adapters in exact DirectML device_id order (< 1 ms)."""
    if sys.platform != "win32":
        return []
    try:
        class _LUID(ctypes.Structure):
            _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]

        class _DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", ctypes.c_wchar * 128),
                ("VendorId", ctypes.c_uint32),
                ("DeviceId", ctypes.c_uint32),
                ("SubSysId", ctypes.c_uint32),
                ("Revision", ctypes.c_uint32),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", _LUID),
                ("Flags", ctypes.c_uint32),
            ]

        class _GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", ctypes.c_uint32),
                ("Data2", ctypes.c_uint16),
                ("Data3", ctypes.c_uint16),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        iid = _GUID(
            0x770AAE78, 0xF26F, 0x4DBA,
            (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
        )
        dxgi = ctypes.WinDLL("dxgi.dll")
        factory = ctypes.c_void_p()
        if dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
            return []

        adapters = []
        try:
            vtable = ctypes.cast(factory, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
            enum_fn = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)
            )(vtable[12])
            release_factory = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable[2])
            idx = 0
            while True:
                adapter = ctypes.c_void_p()
                if enum_fn(factory, idx, ctypes.byref(adapter)) != 0:
                    break
                try:
                    avt = ctypes.cast(adapter, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
                    get_desc1 = ctypes.WINFUNCTYPE(
                        ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_DXGI_ADAPTER_DESC1)
                    )(avt[10])
                    release_adapter = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(avt[2])
                    desc = _DXGI_ADAPTER_DESC1()
                    if get_desc1(adapter, ctypes.byref(desc)) == 0:
                        software = bool(desc.Flags & _DXGI_ADAPTER_FLAG_SOFTWARE)
                        name = desc.Description.strip()
                        if not software and name and desc.VendorId != 0x1414:
                            adapters.append({
                                "dml_index": idx,
                                "name": name,
                                "vendor": _vendor_from_name(name, desc.VendorId),
                                "vram_mb": int(desc.DedicatedVideoMemory // (1024 * 1024)),
                            })
                finally:
                    release_adapter(adapter)
                idx += 1
        finally:
            release_factory(factory)
        return adapters
    except Exception:
        return []


def is_rocm_torch() -> bool:
    """Return True when the installed PyTorch build targets AMD ROCm / HIP."""
    _torch = _get_torch()
    return bool(getattr(getattr(_torch, "version", None), "hip", None))


def configure_rocm_env() -> None:
    """Apply safe MIOpen defaults before ROCm/HIP kernel execution without overriding user env vars."""
    # Avoid multi-second exhaustive MIOpen kernel searches on every newly seen OCR strip width.
    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
    os.environ.setdefault("MIOPEN_LOG_LEVEL", "3")


def _torch_dist_is_rocm() -> bool | None:
    """Cheaply detect whether installed PyTorch is a ROCm build without importing torch DLLs."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        return bool(getattr(getattr(torch_mod, "version", None), "hip", None))
    try:
        ver = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return False
    except Exception:
        return None
    low = (ver or "").casefold()
    if "+rocm" in low or "rocm" in low or "+hip" in low:
        return True
    if "+cu" in low or "+cpu" in low:
        return False
    return None


def rocm_setup_issue() -> str:
    """Return a concise setup hint when ROCm AMD is selected without a ROCm PyTorch build."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        if rocm_available():
            return ""
        if sys.platform == "win32":
            if directml_available():
                return "PyTorch ROCm/HIP is not installed — will fall back to DirectML."
            return "PyTorch ROCm/HIP is not installed — will fall back to CPU."
        return "PyTorch ROCm/HIP GPU is unavailable — will fall back to CPU."
    is_rocm_pkg = _torch_dist_is_rocm()
    if is_rocm_pkg is True:
        return ""
    if sys.platform == "win32":
        if directml_available():
            return "PyTorch ROCm/HIP is not installed — will fall back to DirectML."
        return "PyTorch ROCm/HIP is not installed — will fall back to CPU."
    if is_rocm_pkg is False:
        return "PyTorch ROCm/HIP build is not installed — will fall back to CPU."
    return ""


def rocm_available() -> bool:
    """Return True if PyTorch ROCm / HIP is installed and sees at least one AMD GPU."""
    try:
        _torch = _get_torch()
        return is_rocm_torch() and bool(_torch.cuda.is_available())
    except Exception:
        return False


def nvidia_cuda_available() -> bool:
    """Return True if PyTorch NVIDIA CUDA (non-ROCm) is installed and sees at least one GPU."""
    try:
        _torch = _get_torch()
        return (not is_rocm_torch()) and bool(_torch.cuda.is_available())
    except Exception:
        return False


def _enum_drm_adapters() -> list[dict]:
    """Enumerate Linux / WSL2 DRM PCI GPU adapters from sysfs when DXGI is unavailable."""
    if sys.platform == "win32":
        return []
    drm_root = Path("/sys/class/drm")
    if not drm_root.is_dir():
        return []
    adapters = []
    try:
        for card in sorted(drm_root.iterdir(), key=lambda p: p.name):
            name = card.name
            if not name.startswith("card") or not name[4:].isdigit():
                continue
            vendor_file = card / "device" / "vendor"
            if not vendor_file.is_file():
                continue
            try:
                vendor_id = int(vendor_file.read_text(encoding="utf-8").strip(), 16)
            except (OSError, ValueError):
                continue
            vendor = _VENDOR_NAMES.get(vendor_id)
            if not vendor:
                continue
            device_file = card / "device" / "device"
            dev_hex = ""
            if device_file.is_file():
                try:
                    dev_hex = device_file.read_text(encoding="utf-8").strip()
                except OSError:
                    dev_hex = ""
            product_name = ""
            product_file = card / "device" / "product_name"
            if product_file.is_file():
                try:
                    product_name = product_file.read_text(encoding="utf-8", errors="ignore").strip()
                except OSError:
                    product_name = ""
            vram_mb = 0
            vram_file = card / "device" / "mem_info_vram_total"
            if vram_file.is_file():
                try:
                    vram_bytes = int(vram_file.read_text(encoding="utf-8").strip())
                    if vram_bytes > 0:
                        vram_mb = int(vram_bytes // (1024 * 1024))
                except (OSError, ValueError):
                    vram_mb = 0
            label = product_name or (f"{vendor} GPU ({dev_hex})" if dev_hex else f"{vendor} GPU ({name})")
            adapters.append({"name": label, "vendor": vendor, "vram_mb": vram_mb})
    except OSError:
        return []
    return adapters


def _enum_torch_gpu_devices(default_prefix: str) -> list[tuple[int, str]]:
    """Return [(index, name), ...] from PyTorch's torch.cuda/HIP runtime."""
    try:
        _torch = _get_torch()
        if not _torch.cuda.is_available():
            return []
        count = int(_torch.cuda.device_count())
        devices = []
        for idx in range(count):
            try:
                name = str(_torch.cuda.get_device_name(idx)).strip()
            except Exception:
                name = f"{default_prefix} {idx}"
            devices.append((idx, name))
        return devices
    except Exception:
        return []


def _enum_cuda_devices() -> list[tuple[int, str]]:
    """Return [(cuda_index, name), ...] from PyTorch NVIDIA CUDA when available."""
    if is_rocm_torch():
        return []
    return _enum_torch_gpu_devices("CUDA GPU")


def _enum_rocm_devices() -> list[tuple[int, str]]:
    """Return [(rocm_index, name), ...] from PyTorch AMD ROCm / HIP when available."""
    if not is_rocm_torch():
        return []
    return _enum_torch_gpu_devices("AMD ROCm GPU")


def _pop_matching_device(remaining: list[tuple[int, str]], target_name: str) -> int | None:
    if not remaining:
        return None
    norm = _normalize_gpu_name(target_name)
    match_pos = next(
        (i for i, (_, dname) in enumerate(remaining) if _normalize_gpu_name(dname) == norm),
        None,
    )
    if match_pos is None:
        match_pos = next(
            (i for i, (_, dname) in enumerate(remaining)
             if norm in _normalize_gpu_name(dname) or _normalize_gpu_name(dname) in norm),
            None,
        )
    if match_pos is None:
        match_pos = 0
    return remaining.pop(match_pos)[0]


def enumerate_gpus(*, probe_torch: bool | None = None) -> list[GpuAdapter]:
    """Enumerate physical GPUs and correlate DirectML DXGI, NVIDIA CUDA, and AMD ROCm/HIP indices."""
    dxgi_list = _enum_dxgi_adapters()
    if probe_torch is None:
        # On Windows, DXGI enumerates all hardware GPUs in <1ms without loading 500+ MB of PyTorch/CUDA DLLs.
        probe_torch = (sys.platform != "win32") or ("torch" in sys.modules) or (not dxgi_list)
    cuda_list = _enum_cuda_devices() if probe_torch else []
    rocm_list = _enum_rocm_devices() if probe_torch else []
    remaining_cuda = list(cuda_list)
    remaining_rocm = list(rocm_list)
    adapters: list[GpuAdapter] = []

    for entry in dxgi_list:
        cuda_idx = None
        rocm_idx = None
        if entry["vendor"] == "NVIDIA" and remaining_cuda:
            cuda_idx = _pop_matching_device(remaining_cuda, entry["name"])
        elif entry["vendor"] == "AMD" and remaining_rocm:
            rocm_idx = _pop_matching_device(remaining_rocm, entry["name"])
        adapters.append(GpuAdapter(
            name=entry["name"],
            vendor=entry["vendor"],
            dml_index=entry["dml_index"],
            cuda_index=cuda_idx,
            vram_mb=entry["vram_mb"],
            rocm_index=rocm_idx,
        ))

    for cuda_idx, cname in remaining_cuda:
        adapters.append(GpuAdapter(
            name=cname,
            vendor=_vendor_from_name(cname),
            dml_index=None,
            cuda_index=cuda_idx,
        ))

    for rocm_idx, rname in remaining_rocm:
        vendor = _vendor_from_name(rname)
        adapters.append(GpuAdapter(
            name=rname,
            vendor="AMD" if vendor == "Unknown" else vendor,
            dml_index=None,
            cuda_index=None,
            rocm_index=rocm_idx,
        ))

    if not adapters:
        for idx, entry in enumerate(_enum_drm_adapters()):
            adapters.append(GpuAdapter(
                name=entry["name"],
                vendor=entry["vendor"],
                dml_index=None,
                cuda_index=None,
                vram_mb=entry["vram_mb"],
                key=f"drm{idx}:{entry['name']}",
            ))
    return adapters


def directml_available() -> bool:
    """Return True if running on Windows with onnxruntime DmlExecutionProvider usable."""
    if sys.platform != "win32":
        return False
    try:
        import onnxruntime as ort
        return "DmlExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def directml_setup_issue(storage: str = "") -> str:
    """Return a concise setup warning when DirectML cannot initialize or export ONNX models."""
    if sys.platform != "win32":
        return ""
    if not directml_available():
        return "onnxruntime-directml is not installed — DirectML will fall back to CPU."
    if not DirectMLOcrBackend.has_cached_models(storage=storage) and importlib.util.find_spec("onnx") is None:
        return "First-time DirectML setup requires 'onnx' (pip install onnx) — otherwise falls back to CPU."
    return ""


def cuda_context_active() -> bool:
    """Return True when PyTorch CUDA has already initialized a driver context in this process."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    try:
        return bool(torch_mod.cuda.is_initialized())
    except Exception:
        return False


def _is_integrated_gpu(gpu: GpuAdapter) -> bool:
    """Heuristic identifying integrated Ryzen/Intel iGPUs so discrete cards are preferred."""
    norm = _normalize_gpu_name(gpu.name)
    if gpu.vendor == "AMD":
        # Discrete Radeon GPUs carry series tokens (RX, PRO, FirePro, Instinct, Vega, VII, W/R-series).
        if any(tok in norm for tok in (" rx ", " rx", "radeon pro", "instinct", "firepro", "radeon vii")):
            return False
        if norm in ("amd radeon graphics", "radeon graphics") or (
            "radeon" in norm and "graphics" in norm and gpu.vram_mb <= 2048
        ):
            return True
    elif gpu.vendor == "Intel":
        if "arc" in norm:
            return False
        if any(tok in norm for tok in ("uhd", "iris", "hd graphics")):
            return True
    return False


def _pick_best_adapter(candidates: list[GpuAdapter], *, prefer_discrete_when_vram_zero: bool = True) -> GpuAdapter:
    if len(candidates) <= 1:
        return candidates[0]
    has_vram = any(g.vram_mb > 0 for g in candidates)
    if not has_vram and not prefer_discrete_when_vram_zero:
        return candidates[0]
    return max(
        enumerate(candidates),
        key=lambda item: (
            0 if _is_integrated_gpu(item[1]) else 1,
            item[1].vram_mb if has_vram else 0,
            -item[0],
        ),
    )[1]


def default_detection_system(gpus: list[GpuAdapter] | None = None) -> str:
    """Default to CUDA NVIDIA for NVIDIA, ROCm AMD on Linux/ROCm builds, and DirectML for Windows AMD/Intel."""
    if gpus is None:
        gpus = enumerate_gpus()
    allowed = available_detection_systems(gpus=gpus)
    if DETECTION_SYSTEM_ROCM in allowed and any(gpu.supports_rocm for gpu in gpus):
        return DETECTION_SYSTEM_ROCM
    if any(gpu.vendor == "NVIDIA" or gpu.supports_cuda for gpu in gpus):
        return DETECTION_SYSTEM_CUDA
    if any(gpu.vendor == "AMD" for gpu in gpus):
        # On Windows without a ROCm PyTorch build, default AMD GPUs cleanly to DirectML
        # instead of triggering a startup ROCm->DirectML fallback warning.
        if sys.platform == "win32" and DETECTION_SYSTEM_DIRECTML in allowed and _torch_dist_is_rocm() is not True:
            return DETECTION_SYSTEM_DIRECTML
        if DETECTION_SYSTEM_ROCM in allowed:
            return DETECTION_SYSTEM_ROCM
    if any(gpu.vendor == "Intel" for gpu in gpus) and DETECTION_SYSTEM_DIRECTML in allowed:
        return DETECTION_SYSTEM_DIRECTML
    if DETECTION_SYSTEM_ROCM in allowed and rocm_available():
        return DETECTION_SYSTEM_ROCM
    if nvidia_cuda_available():
        return DETECTION_SYSTEM_CUDA
    return DETECTION_SYSTEM_DIRECTML if DETECTION_SYSTEM_DIRECTML in allowed else DETECTION_SYSTEM_CUDA


def format_gpu_labels(gpus: list[GpuAdapter]) -> list[str]:
    """Build concise, unambiguous display labels for the Setup GPU dropdown."""
    counts: dict[str, int] = {}
    for gpu in gpus:
        counts[gpu.name] = counts.get(gpu.name, 0) + 1
    seen: dict[str, int] = {}
    labels = []
    for idx, gpu in enumerate(gpus):
        if counts[gpu.name] > 1:
            seen[gpu.name] = seen.get(gpu.name, 0) + 1
            labels.append(f"GPU {idx} · {gpu.name} (#{seen[gpu.name]})")
        else:
            labels.append(f"GPU {idx} · {gpu.name}")
    return labels


def select_gpu_adapter(
    gpus: list[GpuAdapter],
    saved_key: str = "",
    system: str = "",
) -> GpuAdapter | None:
    """Pick the configured GPU adapter, preferring discrete high-VRAM GPUs matching `system`."""
    if not gpus:
        return None
    saved = (saved_key or "").strip()
    if saved:
        for gpu in gpus:
            if gpu.key == saved:
                return gpu
        norm_saved = _normalize_gpu_name(saved)
        for gpu in gpus:
            if _normalize_gpu_name(gpu.name) == norm_saved:
                return gpu
    canonical = normalize_detection_system(system)
    if canonical == DETECTION_SYSTEM_CUDA:
        cands = [gpu for gpu in gpus if gpu.supports_cuda]
        if cands:
            return _pick_best_adapter(cands)
        cands = [gpu for gpu in gpus if gpu.vendor == "NVIDIA"]
        if cands:
            return _pick_best_adapter(cands)
    elif canonical == DETECTION_SYSTEM_ROCM:
        cands = [gpu for gpu in gpus if gpu.supports_rocm]
        if cands:
            return _pick_best_adapter(cands)
        cands = [gpu for gpu in gpus if gpu.vendor == "AMD"]
        if cands:
            return _pick_best_adapter(cands)
    elif canonical == DETECTION_SYSTEM_DIRECTML:
        cands = [gpu for gpu in gpus if gpu.supports_directml]
        if cands:
            return _pick_best_adapter(cands, prefer_discrete_when_vram_zero=False)
    return _pick_best_adapter(list(gpus), prefer_discrete_when_vram_zero=False)


def resolve_detection_backend(
    settings: dict | None,
    gpus: list[GpuAdapter] | None = None,
) -> ResolvedDetectionBackend:
    """Resolve user Detection System + GPU settings into an executable runtime backend."""
    _torch = _get_torch()
    settings = settings or {}
    requested_hint = normalize_detection_system(settings.get("detection_system", ""))
    need_torch_probe = True
    if gpus is None:
        # Avoid probing/initializing torch.cuda when DirectML is explicitly requested on Windows.
        need_torch_probe = (requested_hint != DETECTION_SYSTEM_DIRECTML) or (sys.platform != "win32")
        gpus = enumerate_gpus(probe_torch=need_torch_probe)
    allowed = available_detection_systems(gpus=gpus)
    requested = requested_hint
    if requested not in allowed:
        requested = default_detection_system(gpus)
        if requested in (DETECTION_SYSTEM_CUDA, DETECTION_SYSTEM_ROCM) and not need_torch_probe:
            gpus = enumerate_gpus(probe_torch=True)
    saved_gpu = str(settings.get("gpu_device", "") or "")
    selected = select_gpu_adapter(gpus, saved_gpu, requested)

    if requested == DETECTION_SYSTEM_CUDA:
        if nvidia_cuda_available():
            if selected is not None and selected.supports_cuda:
                idx = selected.cuda_index
                return ResolvedDetectionBackend(
                    requested_system=DETECTION_SYSTEM_CUDA,
                    active_system=DETECTION_SYSTEM_CUDA,
                    torch_device=_torch.device(f"cuda:{idx}"),
                    cuda_index=idx,
                    dml_index=selected.dml_index,
                    gpu_name=selected.name,
                    gpu_key=selected.key,
                )
            # If user explicitly picked a non-CUDA GPU (AMD/Intel) while on CUDA NVIDIA, try DirectML first.
            if selected is not None and not selected.supports_cuda and selected.supports_directml and directml_available():
                return ResolvedDetectionBackend(
                    requested_system=DETECTION_SYSTEM_CUDA,
                    active_system=DETECTION_SYSTEM_DIRECTML,
                    torch_device=_torch.device("cpu"),
                    cuda_index=None,
                    dml_index=selected.dml_index,
                    gpu_name=selected.name,
                    gpu_key=selected.key,
                    fallback_reason=f"{selected.name} does not support CUDA NVIDIA; using DirectML.",
                )
            cuda_gpu = next((g for g in gpus if g.supports_cuda), None)
            if cuda_gpu is not None:
                return ResolvedDetectionBackend(
                    requested_system=DETECTION_SYSTEM_CUDA,
                    active_system=DETECTION_SYSTEM_CUDA,
                    torch_device=_torch.device(f"cuda:{cuda_gpu.cuda_index}"),
                    cuda_index=cuda_gpu.cuda_index,
                    dml_index=cuda_gpu.dml_index,
                    gpu_name=cuda_gpu.name,
                    gpu_key=cuda_gpu.key,
                )
            return ResolvedDetectionBackend(
                requested_system=DETECTION_SYSTEM_CUDA,
                active_system=DETECTION_SYSTEM_CUDA,
                torch_device=_torch.device("cuda:0"),
                cuda_index=0,
                dml_index=None,
                gpu_name="CUDA GPU 0",
                gpu_key=saved_gpu,
            )
        return ResolvedDetectionBackend(
            requested_system=DETECTION_SYSTEM_CUDA,
            active_system="CPU",
            torch_device=_torch.device("cpu"),
            cuda_index=None,
            dml_index=selected.dml_index if selected else None,
            gpu_name=selected.name if selected else "CPU",
            gpu_key=selected.key if selected else "",
            fallback_reason="CUDA NVIDIA is unavailable on this system; using CPU.",
        )

    if requested == DETECTION_SYSTEM_ROCM:
        if rocm_available():
            if selected is not None and selected.supports_rocm:
                idx = selected.rocm_index
                return ResolvedDetectionBackend(
                    requested_system=DETECTION_SYSTEM_ROCM,
                    active_system=DETECTION_SYSTEM_ROCM,
                    torch_device=_torch.device(f"cuda:{idx}"),
                    cuda_index=None,
                    dml_index=selected.dml_index,
                    gpu_name=selected.name,
                    gpu_key=selected.key,
                    rocm_index=idx,
                )
            if selected is not None and not selected.supports_rocm and selected.supports_directml and directml_available():
                return ResolvedDetectionBackend(
                    requested_system=DETECTION_SYSTEM_ROCM,
                    active_system=DETECTION_SYSTEM_DIRECTML,
                    torch_device=_torch.device("cpu"),
                    cuda_index=selected.cuda_index,
                    dml_index=selected.dml_index,
                    gpu_name=selected.name,
                    gpu_key=selected.key,
                    fallback_reason=f"{selected.name} does not support ROCm AMD; using DirectML.",
                )
            rocm_gpu = next((g for g in gpus if g.supports_rocm), None)
            if rocm_gpu is not None:
                return ResolvedDetectionBackend(
                    requested_system=DETECTION_SYSTEM_ROCM,
                    active_system=DETECTION_SYSTEM_ROCM,
                    torch_device=_torch.device(f"cuda:{rocm_gpu.rocm_index}"),
                    cuda_index=None,
                    dml_index=rocm_gpu.dml_index,
                    gpu_name=rocm_gpu.name,
                    gpu_key=rocm_gpu.key,
                    rocm_index=rocm_gpu.rocm_index,
                )
            return ResolvedDetectionBackend(
                requested_system=DETECTION_SYSTEM_ROCM,
                active_system=DETECTION_SYSTEM_ROCM,
                torch_device=_torch.device("cuda:0"),
                cuda_index=None,
                dml_index=None,
                gpu_name="AMD ROCm GPU 0",
                gpu_key=saved_gpu,
                rocm_index=0,
            )
        # Use DirectML on Windows when the ROCm runtime is unavailable.
        if directml_available():
            dml_target = (selected if (selected is not None and selected.supports_directml)
                          else next((g for g in gpus if g.supports_directml), None))
            if dml_target is not None:
                return ResolvedDetectionBackend(
                    requested_system=DETECTION_SYSTEM_ROCM,
                    active_system=DETECTION_SYSTEM_DIRECTML,
                    torch_device=_torch.device("cpu"),
                    cuda_index=dml_target.cuda_index,
                    dml_index=dml_target.dml_index,
                    gpu_name=dml_target.name,
                    gpu_key=dml_target.key,
                    fallback_reason="PyTorch ROCm/HIP is unavailable on this system (recommended on Linux / WSL2); using DirectML.",
                )
        return ResolvedDetectionBackend(
            requested_system=DETECTION_SYSTEM_ROCM,
            active_system="CPU",
            torch_device=_torch.device("cpu"),
            cuda_index=None,
            dml_index=selected.dml_index if selected else None,
            gpu_name=selected.name if selected else "CPU",
            gpu_key=selected.key if selected else "",
            fallback_reason="PyTorch ROCm/HIP is unavailable on this system (recommended on Linux / WSL2); using CPU.",
        )

    # Requested DirectML
    if directml_available():
        if selected is not None and selected.supports_directml:
            return ResolvedDetectionBackend(
                requested_system=DETECTION_SYSTEM_DIRECTML,
                active_system=DETECTION_SYSTEM_DIRECTML,
                torch_device=_torch.device("cpu"),
                cuda_index=selected.cuda_index,
                dml_index=selected.dml_index,
                gpu_name=selected.name,
                gpu_key=selected.key,
                rocm_index=selected.rocm_index,
            )
        dml_gpu = next((g for g in gpus if g.supports_directml), None)
        dml_idx = dml_gpu.dml_index if dml_gpu is not None else 0
        return ResolvedDetectionBackend(
            requested_system=DETECTION_SYSTEM_DIRECTML,
            active_system=DETECTION_SYSTEM_DIRECTML,
            torch_device=_torch.device("cpu"),
            cuda_index=dml_gpu.cuda_index if dml_gpu else None,
            dml_index=dml_idx,
            gpu_name=dml_gpu.name if dml_gpu else f"DirectML GPU {dml_idx}",
            gpu_key=dml_gpu.key if dml_gpu else "",
            rocm_index=dml_gpu.rocm_index if dml_gpu else None,
        )
    return ResolvedDetectionBackend(
        requested_system=DETECTION_SYSTEM_DIRECTML,
        active_system="CPU",
        torch_device=_torch.device("cpu"),
        cuda_index=selected.cuda_index if selected else None,
        dml_index=selected.dml_index if selected else None,
        gpu_name=selected.name if selected else "CPU",
        gpu_key=selected.key if selected else "",
        fallback_reason="onnxruntime-directml is not installed; using CPU.",
        rocm_index=selected.rocm_index if selected else None,
    )


def _onnx_cache_dir() -> Path:
    local = os.environ.get("LOCALAPPDATA")
    base = Path(local) if local else (Path.home() / ".cache")
    path = base / "VaalAuras" / "onnx_cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _bundled_onnx_path(filename: str) -> Path | None:
    if getattr(sys, "frozen", False):
        candidate = Path(DATA_DIR) / "onnx_models" / filename
        if candidate.is_file():
            return candidate
    return None


def _fuse_conv_bn(module) -> None:
    """Fuse Conv2d + BatchNorm2d pairs in eval mode before ONNX export."""
    _torch = _get_torch()
    try:
        fuse_fn = _torch.nn.utils.fusion.fuse_conv_bn_eval
    except AttributeError:
        return
    for mod in module.modules():
        if isinstance(mod, _torch.nn.Sequential):
            items = list(mod._modules.items())
            for k in range(len(items) - 1):
                n1, m1 = items[k]
                n2, m2 = items[k + 1]
                if isinstance(m1, _torch.nn.Conv2d) and isinstance(m2, _torch.nn.BatchNorm2d):
                    try:
                        mod._modules[n1] = fuse_fn(m1, m2)
                        mod._modules[n2] = _torch.nn.Identity()
                    except Exception:
                        pass
        for c_name, b_name in (("conv1", "bn1"), ("conv2", "bn2"), ("conv0_1", "bn0_1"), ("conv0_2", "bn0_2")):
            c_mod = getattr(mod, c_name, None)
            b_mod = getattr(mod, b_name, None)
            if isinstance(c_mod, _torch.nn.Conv2d) and isinstance(b_mod, _torch.nn.BatchNorm2d):
                try:
                    setattr(mod, c_name, fuse_fn(c_mod, b_mod))
                    setattr(mod, b_name, _torch.nn.Identity())
                except Exception:
                    pass


def _export_onnx_atomic(module, dummy_input, target: Path, **export_kwargs) -> None:
    _torch = _get_torch()
    tmp_path = target.with_suffix(f".tmp.{os.getpid()}.onnx")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with _torch.inference_mode():
                _torch.onnx.export(
                    module,
                    (dummy_input,),
                    str(tmp_path),
                    opset_version=14,
                    dynamo=False,
                    **export_kwargs,
                )
        tmp_path.replace(target)
    finally:
        tmp_path.unlink(missing_ok=True)


def _create_dml_session(onnx_path: Path, dml_index: int, *, static_dims: dict[str, int] | None = None):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    # DirectML EP explicitly forbids memory pattern optimization and parallel execution.
    # Enabling mem_pattern aliases D3D12 buffers across operators and can trigger GPU TDR hangs/reboots.
    opts.enable_mem_pattern = False
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.log_severity_level = 3
    if static_dims:
        for dim_name, dim_val in static_dims.items():
            opts.add_free_dimension_override_by_name(dim_name, int(dim_val))
    provider_options = {
        "device_id": int(dml_index),
        "disable_metacommands": "true",
        "enable_dynamic_graph_fusion": "0",
    }
    with _DML_EXEC_LOCK:
        return ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=[("DmlExecutionProvider", provider_options), "CPUExecutionProvider"],
        )


def _create_cpu_ort_session(onnx_path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(4, max(2, (os.cpu_count() or 4) // 4))
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


# Serialize DirectML session creation, execution, and D3D12 teardown globally so multiple
# sessions never submit or destroy D3D12 command queues concurrently alongside PoE2 (DX12).
_DML_EXEC_LOCK = threading.RLock()


class _PooledOrtSession:
    """Thread-safe, reference-counted ORT session wrapper preventing overlapping DirectML teardowns."""

    def __init__(self, key: tuple, session):
        self.key = key
        self.session = session
        self.lock = threading.Lock()
        self.refcount = 1
        self.providers = tuple(session.get_providers()) if hasattr(session, "get_providers") else ()
        self._is_dml = "DmlExecutionProvider" in self.providers or (bool(key) and str(key[0]).startswith("dml"))

    def run(self, output_names, input_feed):
        if self._is_dml:
            with _DML_EXEC_LOCK, self.lock:
                if self.session is None:
                    raise RuntimeError("ONNX Runtime session has been released")
                if is_perf_tracking_active():
                    t0 = time.perf_counter()
                    result = self.session.run(output_names, input_feed)
                    add_thread_gpu_ms((time.perf_counter() - t0) * 1000.0)
                    return result
                return self.session.run(output_names, input_feed)
        with self.lock:
            if self.session is None:
                raise RuntimeError("ONNX Runtime session has been released")
            return self.session.run(output_names, input_feed)

    def get_providers(self):
        return list(self.providers)


_ORT_SESSION_POOL_LOCK = threading.Lock()
_ORT_SESSION_POOL: dict[tuple, _PooledOrtSession] = {}


def _acquire_pooled_session(key: tuple, factory) -> _PooledOrtSession:
    with _ORT_SESSION_POOL_LOCK:
        entry = _ORT_SESSION_POOL.get(key)
        if entry is not None and entry.session is not None:
            entry.refcount += 1
            return entry
        session = factory()
        entry = _PooledOrtSession(key, session)
        _ORT_SESSION_POOL[key] = entry
        return entry


def _safe_gc_collect() -> None:
    """Run gc.collect() only when safe with respect to Tkinter's main-thread finalizers."""
    if can_collect_here():
        gc.collect()


def _release_pooled_session(entry: _PooledOrtSession | None) -> None:
    if entry is None:
        return
    released_dml = False
    with _ORT_SESSION_POOL_LOCK:
        entry.refcount -= 1
        if entry.refcount > 0:
            return
        if _ORT_SESSION_POOL.get(entry.key) is entry:
            del _ORT_SESSION_POOL[entry.key]
        if entry._is_dml:
            with _DML_EXEC_LOCK, entry.lock:
                entry.session = None
            released_dml = True
        else:
            with entry.lock:
                entry.session = None
    if released_dml:
        # Reclaim D3D12 heaps/command queues promptly when safe to collect on this thread.
        _safe_gc_collect()


def _model_signature_for_dir(storage: str, img_h: int = 64) -> str:
    parts = [_ONNX_CACHE_VERSION, f"h{int(img_h)}"]
    for fname in ("craft_mlt_25k.pth", "english_g2.pth"):
        fpath = Path(storage) / fname if storage else None
        if fpath is not None and fpath.is_file():
            try:
                parts.append(f"{fname}_{fpath.stat().st_size}")
            except OSError:
                pass
    return "_".join(parts)


class DirectMLOcrBackend:
    """Exports/caches EasyOCR CRAFT & CRNN models as ONNX and attaches DirectML sessions."""

    def __init__(self, ocr, dml_index: int = 0):
        self.dml_index = int(dml_index)
        self.enabled = False
        self.craft_on_dml = False
        self.crnn_on_dml = False
        self.error: str | None = None
        self._craft_mod = None
        self._crnn_mod = None
        self._attach(ocr)

    def set_fallback_callback(self, callback):
        for module in (self._craft_mod, self._crnn_mod):
            if module is not None:
                module.on_fallback = callback

    @staticmethod
    def cached_onnx_paths(storage: str, img_h: int = 64) -> tuple[Path, Path, Path] | None:
        cache_dir = _onnx_cache_dir()
        sig = _model_signature_for_dir(storage, img_h)
        craft_name = f"craft_{sig}.onnx"
        fe_name = f"crnn_fe_{sig}.onnx"
        seq_name = f"crnn_seq_{sig}.onnx"
        craft_path = _bundled_onnx_path(craft_name) or (cache_dir / craft_name)
        fe_path = _bundled_onnx_path(fe_name) or (cache_dir / fe_name)
        seq_path = _bundled_onnx_path(seq_name) or (cache_dir / seq_name)
        if craft_path.is_file() and fe_path.is_file() and seq_path.is_file():
            return craft_path, fe_path, seq_path
        return None

    @classmethod
    def has_cached_models(cls, storage: str = "", img_h: int = 64) -> bool:
        if not directml_available():
            return False
        if not storage:
            if getattr(sys, "frozen", False):
                frozen_dir = os.path.join(DATA_DIR, "ocr_models")
                if os.path.isdir(frozen_dir):
                    storage = frozen_dir
            if not storage:
                mod_root = os.environ.get("EASYOCR_MODULE_PATH") or os.environ.get("MODULE_PATH") or str(Path.home() / ".EasyOCR")
                storage = os.path.join(mod_root, "model")
        return cls.cached_onnx_paths(storage, img_h=img_h) is not None

    def _model_signature(self, ocr) -> str:
        storage = getattr(ocr, "model_storage_directory", "") or ""
        return _model_signature_for_dir(storage, int(getattr(ocr, "imgH", 64)))

    @staticmethod
    def _ensure_easyocr_runtime(ocr, img_h: int) -> None:
        if getattr(ocr, "get_textbox", None) is None:
            from easyocr.detection import get_textbox
            ocr.get_textbox = get_textbox
        if getattr(ocr, "converter", None) is None:
            character = getattr(ocr, "character", None)
            if character:
                from easyocr import easyocr as _easyocr_mod
                from easyocr.utils import CTCLabelConverter

                base_path = getattr(_easyocr_mod, "BASE_PATH", "")
                dict_path = os.path.join(base_path, "dict", "en.txt") if base_path else ""
                dict_list = {"en": dict_path} if dict_path and os.path.isfile(dict_path) else {}
                ocr.converter = CTCLabelConverter(character, {}, dict_list)
        if not hasattr(ocr, "imgH"):
            ocr.imgH = img_h

    def _attach(self, ocr) -> None:
        if not directml_available():
            self.error = "onnxruntime-directml is not installed"
            return
        try:
            _torch = _get_torch()
            _ensure_torch_classes()
            craft_cls = globals()["_DirectMLCraftModule"]
            crnn_cls = globals()["_DirectMLCrnnModule"]
            fe_wrap_cls = globals()["_CrnnFeExportWrapper"]
            seq_wrap_cls = globals()["_CrnnSeqExportWrapper"]

            cache_dir = _onnx_cache_dir()
            sig = self._model_signature(ocr)
            img_h = int(getattr(ocr, "imgH", 64))
            replaced_torch_weights = False

            # 1) EasyOCR CRAFT text detector -> DirectML GPU
            det = getattr(ocr, "detector", None)
            raw_det = det.module if hasattr(det, "module") else det
            craft_name = f"craft_{sig}.onnx"
            craft_path = _bundled_onnx_path(craft_name) or (cache_dir / craft_name)
            if isinstance(raw_det, _torch.nn.Module):
                if not craft_path.is_file():
                    det_copy = copy.deepcopy(raw_det).cpu().eval()
                    _export_onnx_atomic(
                        det_copy,
                        _torch.zeros((1, 3, 128, 256), dtype=_torch.float32),
                        craft_path,
                        input_names=["input"],
                        output_names=["y", "feature"],
                        dynamic_axes={
                            "input": {0: "batch", 2: "height", 3: "width"},
                            "y": {0: "batch", 1: "oh", 2: "ow"},
                            "feature": {0: "batch", 2: "fh", 3: "fw"},
                        },
                    )
                    del det_copy
                craft_sess = _acquire_pooled_session(
                    ("dml", str(craft_path), self.dml_index),
                    lambda p=craft_path: _create_dml_session(p, self.dml_index),
                )
                self.craft_on_dml = "DmlExecutionProvider" in craft_sess.get_providers()
                self._craft_mod = craft_cls(craft_sess, onnx_path=craft_path).eval()
                ocr.detector = self._craft_mod
                replaced_torch_weights = True
            elif det is None and craft_path.is_file():
                craft_sess = _acquire_pooled_session(
                    ("dml", str(craft_path), self.dml_index),
                    lambda p=craft_path: _create_dml_session(p, self.dml_index),
                )
                self.craft_on_dml = "DmlExecutionProvider" in craft_sess.get_providers()
                self._craft_mod = craft_cls(craft_sess, onnx_path=craft_path).eval()
                ocr.detector = self._craft_mod
                self._ensure_easyocr_runtime(ocr, img_h)
            det = raw_det = None

            # 2) EasyOCR CRNN recognizer -> single safe FP32 DirectML FE session + ORT CPU BiLSTM
            # Avoids spawning extra static FP16 D3D12 devices/heaps and vendor FP16 metacommand TDRs.
            rec = getattr(ocr, "recognizer", None)
            raw_rec = rec.module if hasattr(rec, "module") else rec
            fe_name = f"crnn_fe_{sig}.onnx"
            seq_name = f"crnn_seq_{sig}.onnx"
            fe_path = _bundled_onnx_path(fe_name) or (cache_dir / fe_name)
            seq_path = _bundled_onnx_path(seq_name) or (cache_dir / seq_name)
            if (isinstance(raw_rec, _torch.nn.Module)
                    and all(hasattr(raw_rec, attr) for attr in ("FeatureExtraction", "SequenceModeling", "Prediction"))):
                if not fe_path.is_file() or not seq_path.is_file():
                    rec_copy = copy.deepcopy(raw_rec).cpu().eval()
                    _fuse_conv_bn(rec_copy)
                    fe_wrap = fe_wrap_cls(rec_copy.FeatureExtraction).eval()
                    seq_wrap = seq_wrap_cls(rec_copy.SequenceModeling, rec_copy.Prediction).eval()
                    dummy_img = _torch.zeros((1, 1, img_h, 128), dtype=_torch.float32)
                    with _torch.inference_mode():
                        dummy_feat = fe_wrap(dummy_img)
                    if not fe_path.is_file():
                        _export_onnx_atomic(
                            fe_wrap,
                            dummy_img,
                            fe_path,
                            input_names=["input"],
                            output_names=["feat"],
                            dynamic_axes={"input": {0: "batch", 3: "width"}, "feat": {0: "batch", 1: "steps"}},
                        )
                    if not seq_path.is_file():
                        _export_onnx_atomic(
                            seq_wrap,
                            dummy_feat,
                            seq_path,
                            input_names=["feat"],
                            output_names=["logits"],
                            dynamic_axes={"feat": {0: "batch", 1: "steps"}, "logits": {0: "batch", 1: "steps"}},
                        )
                    del rec_copy, fe_wrap, seq_wrap, dummy_img, dummy_feat
                fe_sess = _acquire_pooled_session(
                    ("dml", str(fe_path), self.dml_index),
                    lambda p=fe_path: _create_dml_session(p, self.dml_index),
                )
                seq_sess = _acquire_pooled_session(
                    ("cpu", str(seq_path)),
                    lambda p=seq_path: _create_cpu_ort_session(p),
                )
                self.crnn_on_dml = "DmlExecutionProvider" in fe_sess.get_providers()
                self._crnn_mod = crnn_cls(
                    fe_sess,
                    seq_sess,
                    static_buckets=None,
                    static_width=_CRNN_STATIC_WIDTH,
                    static_fp16=False,
                    img_h=img_h,
                    fe_onnx_path=fe_path,
                ).eval()
                ocr.recognizer = self._crnn_mod
                replaced_torch_weights = True
            elif rec is None and fe_path.is_file() and seq_path.is_file():
                fe_sess = _acquire_pooled_session(
                    ("dml", str(fe_path), self.dml_index),
                    lambda p=fe_path: _create_dml_session(p, self.dml_index),
                )
                seq_sess = _acquire_pooled_session(
                    ("cpu", str(seq_path)),
                    lambda p=seq_path: _create_cpu_ort_session(p),
                )
                self.crnn_on_dml = "DmlExecutionProvider" in fe_sess.get_providers()
                self._crnn_mod = crnn_cls(
                    fe_sess,
                    seq_sess,
                    static_buckets=None,
                    static_width=_CRNN_STATIC_WIDTH,
                    static_fp16=False,
                    img_h=img_h,
                    fe_onnx_path=fe_path,
                ).eval()
                ocr.recognizer = self._crnn_mod
                self._ensure_easyocr_runtime(ocr, img_h)
            rec = raw_rec = None

            self.enabled = self.craft_on_dml or self.crnn_on_dml
            if self.enabled:
                if replaced_torch_weights:
                    _safe_gc_collect()
                # Release cold PyTorch/CUDA DLL pages from the physical working set when running DirectML.
                trim_process_working_set()
        except Exception as error:
            self.error = str(error)
            self.release()

    def release(self) -> None:
        if self._craft_mod is not None:
            self._craft_mod.release()
            self._craft_mod = None
        if self._crnn_mod is not None:
            self._crnn_mod.release()
            self._crnn_mod = None
        self.enabled = False
        self.craft_on_dml = False
        self.crnn_on_dml = False
