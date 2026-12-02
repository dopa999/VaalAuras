"""Launch the VaalAuras Path of Exile 2 overlay."""

import atexit
import ctypes
import faulthandler
import importlib.util
import multiprocessing
import os
from pathlib import Path
import sys
import threading
import time
import traceback

from va_gc import create_ui_root


class _NullStream:
    """Safe no-op stream for frozen windowed builds where stdout/stderr are None."""

    encoding = "utf-8"

    def write(self, data):
        return len(data) if data else 0

    def flush(self):
        pass

    def isatty(self):
        return False


APP_USER_MODEL_ID = "VaalAuras.Poe2Overlay.Runtime"


_CRASH_LOG_FH = None
_CRASH_LOG_PATH = None
_CRASH_LOCK = threading.Lock()
_PYTHON_CRASH_MAX_BYTES = 256_000


def _ensure_stdio():
    if sys.stdout is None:
        sys.stdout = _NullStream()
    if sys.stderr is None:
        sys.stderr = _NullStream()


def _redact_home_path(text: str) -> str:
    home = str(Path.home())
    if not home:
        return text
    if sys.platform == "win32":
        import re
        pattern = re.escape(home).replace(r"\\", r"[\\/]")
        return re.sub(pattern, "<home>", text, flags=re.IGNORECASE)
    return text.replace(home, "<home>")


def _write_crash_traceback(header, exc_type, exc_value, exc_tb):
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    trace = traceback.TracebackException(exc_type, exc_value, exc_tb, limit=-24)
    text = _redact_home_path("".join(trace.format(chain=False)))
    record = f"\n[{stamp}] {header}\n{text[-24_000:]}\n".encode("utf-8", errors="replace")
    with _CRASH_LOCK:
        fh = _CRASH_LOG_FH
        if fh is None or fh.closed:
            return
        try:
            if fh.tell() + len(record) > _PYTHON_CRASH_MAX_BYTES:
                fh.seek(0)
                fh.truncate()
            fh.write(record)
        except OSError:
            pass
    incidents = _INCIDENT_LOG
    if incidents is not None and not issubclass(exc_type, (SystemExit, KeyboardInterrupt)):
        incidents.record("unhandled_exception", target=header.split(" (", 1)[0].rstrip(":"),
                         exception=exc_type.__name__)


def _close_crash_log():
    global _CRASH_LOG_FH, _INCIDENT_LOG
    with _CRASH_LOCK:
        if _INCIDENT_LOG is not None:
            _INCIDENT_LOG.close()
            _INCIDENT_LOG = None
        fh = _CRASH_LOG_FH
        _CRASH_LOG_FH = None
        if fh is None:
            return
        try:
            faulthandler.disable()
        except Exception:
            pass
        try:
            empty = fh.tell() == 0
            fh.close()
            if empty:
                os.unlink(_CRASH_LOG_PATH)
        except OSError:
            pass


def _install_crash_handlers(log_dir=None):
    global _CRASH_LOG_FH, _CRASH_LOG_PATH, _INCIDENT_LOG
    if _CRASH_LOG_FH is not None and not _CRASH_LOG_FH.closed:
        return _CRASH_LOG_PATH
    if log_dir is None:
        if sys.platform == "win32":
            state_dir = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "VaalAuras"
        else:
            state_dir = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "vaalauras"
        log_dir = state_dir / "logs"
    log_path = os.path.join(log_dir, "vaalauras_crash.log")
    prev_path = os.path.join(log_dir, "vaalauras_crash.prev.log")
    _INCIDENT_LOG = IncidentLog(log_dir, APP_VERSION)
    try:
        os.makedirs(log_dir, exist_ok=True)
        if os.path.isfile(log_path) and os.path.getsize(log_path) > 0:
            try:
                os.replace(log_path, prev_path)
            except OSError:
                pass
            else:
                try:
                    with open(prev_path, "rb") as previous:
                        if any(line.startswith((b"Fatal Python error:", b"Windows fatal exception:"))
                               for line in previous):
                            modified = os.fstat(previous.fileno()).st_mtime
                            _INCIDENT_LOG.record(
                                "native_crash",
                                crash_log_modified_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(modified)),
                            )
                except OSError:
                    pass
        fh = open(log_path, "wb", buffering=0)
    except OSError:
        return None
    _CRASH_LOG_FH = fh
    _CRASH_LOG_PATH = log_path
    try:
        # CPython bounds the native dump to 100 threads, 100 frames and 500 characters per string.
        faulthandler.enable(fh, all_threads=True)
    except Exception:
        pass
    prev_excepthook = sys.excepthook

    def _sys_hook(exc_type, exc_value, exc_tb):
        _write_crash_traceback("Unhandled exception:", exc_type, exc_value, exc_tb)
        prev_excepthook(exc_type, exc_value, exc_tb)

    sys.excepthook = _sys_hook
    prev_thread_hook = threading.excepthook

    def _thread_hook(args):
        name = getattr(args.thread, "name", "unknown")
        _write_crash_traceback(f"Unhandled thread exception ({name}):", args.exc_type, args.exc_value, args.exc_traceback)
        prev_thread_hook(args)

    threading.excepthook = _thread_hook
    atexit.register(_close_crash_log)
    return log_path


_ensure_stdio()

if importlib.util.find_spec("torch") is None or importlib.util.find_spec("easyocr") is None:
    print("ERROR: PyTorch and EasyOCR are required. Run: pip install easyocr torch torchvision torchaudio")
    sys.exit(1)

from va_app import VaalAurasApp
from va_capture_backend import is_poe2_in_foreground, make_click_through, scaled_box
from va_config import APP_VERSION
from va_incidents import IncidentLog
from va_resources import SpatialAnchorMemory, Stat, detect_resource_rows

_INCIDENT_LOG = None

__all__ = [
    "SpatialAnchorMemory",
    "Stat",
    "VaalAurasApp",
    "detect_resource_rows",
    "is_poe2_in_foreground",
    "main",
    "make_click_through",
    "scaled_box",
]


def _run_smoke_test(report_path):
    """Initialize UI, asset catalogs, and GPU/OCR probes, then write a JSON report and exit."""
    import json
    from pathlib import Path
    import traceback

    def _emit(payload):
        text = json.dumps(payload, indent=2)
        if report_path and report_path != "-":
            Path(report_path).write_text(text, encoding="utf-8")
        else:
            print(text)

    root = None
    app = None
    try:
        from va_assets import asset_dir_exists, asset_exists, has_packed_assets
        from va_charms import _art_templates as charm_templates, _icon_paths as charm_icon_paths
        from va_config import (
            ABILITIES_PATH,
            APP_DIR,
            APP_VERSION,
            BUFF_ROOT,
            BUNDLED_ICON_DIRS,
            DATA_DIR,
            DEBUFF_ICON_DIR,
            DEBUFF_LIST_PATH,
            EFFECT_CATALOGS,
        )
        from va_debuff_detection import BuffDetector, DebuffDetector
        from va_flasks import _flask_catalog
        from va_game_screens import _gameplay_markers
        from va_gpu_backend import DirectMLOcrBackend, enumerate_gpus, resolve_detection_backend
        from va_sound_alerts import sound_presets

        root = create_ui_root()
        root.withdraw()
        app = VaalAurasApp(root)
        root.update_idletasks()

        gpus = enumerate_gpus()
        backend = resolve_detection_backend(app.settings)
        ocr_dir = Path(DATA_DIR) / "ocr_models"
        onnx_dir = Path(DATA_DIR) / "onnx_models"

        import cv2
        try:
            import dxcam
        except ImportError:
            dxcam = None
        import mss
        try:
            import onnxruntime as ort
        except ImportError:
            ort = None
        import torch
        from va_resources import _open_ocr_reader

        reader = _open_ocr_reader(use_gpu=torch.cuda.is_available())
        ocr_ready = getattr(reader, "detector", None) is not None and getattr(reader, "recognizer", None) is not None
        del reader

        theme_logo = app._load_theme_logo()
        app.skill_catalog._load_templates()
        debuff_entries, _ = DebuffDetector.load_icons(*EFFECT_CATALOGS["debuffs"])
        buff_entries, _ = BuffDetector.load_icons(*EFFECT_CATALOGS["buffs"])
        flask_catalog = _flask_catalog()

        report = {
            "ok": True,
            "version": APP_VERSION,
            "compiled_native": str(globals().get("__file__", "")).endswith((".pyd", ".so")),
            "frozen": bool(getattr(sys, "frozen", False)),
            "packed_assets": has_packed_assets(),
            "executable": sys.executable,
            "app_dir": APP_DIR,
            "data_dir": DATA_DIR,
            "abilities_exists": asset_exists(ABILITIES_PATH),
            "debuff_list_exists": asset_exists(DEBUFF_LIST_PATH),
            "debuff_icons_exists": asset_dir_exists(DEBUFF_ICON_DIR),
            "buff_root_exists": asset_dir_exists(BUFF_ROOT),
            "bundled_icon_dirs": [d for d in BUNDLED_ICON_DIRS if asset_dir_exists(d)],
            "theme_logo_size": list(theme_logo.size) if theme_logo is not None else None,
            "skill_catalog_count": len(getattr(app.skill_catalog, "bundled", {}) or {}),
            "skill_template_count": len(getattr(app.skill_catalog, "_template_names", ()) or ()),
            "debuff_icon_count": len(debuff_entries),
            "buff_icon_count": len(buff_entries),
            "charm_icon_count": len(charm_icon_paths()),
            "charm_template_count": len(charm_templates()),
            "flask_template_count": sum(len(items) for items in flask_catalog.values()),
            "gameplay_markers_count": len(_gameplay_markers()),
            "sound_presets": sorted(sound_presets(DATA_DIR, APP_DIR).keys()),
            "ocr_models": sorted(p.name for p in ocr_dir.glob("*.pth")) if ocr_dir.is_dir() else [],
            "onnx_models": sorted(p.name for p in onnx_dir.glob("*.onnx")) if onnx_dir.is_dir() else [],
            "directml_cached_models": DirectMLOcrBackend.has_cached_models(),
            "torch_version": getattr(torch, "__version__", ""),
            "cuda_available": bool(torch.cuda.is_available()),
            "ort_providers": list(ort.get_available_providers()) if ort is not None else [],
            "cv2_version": getattr(cv2, "__version__", ""),
            "dxcam_loaded": dxcam is not None,
            "mss_loaded": mss is not None,
            "ocr_reader_ready": ocr_ready,
            "gpu_count": len(gpus),
            "active_system": backend.active_system,
            "active_gpu": backend.gpu_name,
            "window_title": root.title(),
        }
        _emit(report)
    except Exception:
        _emit({"ok": False, "error": traceback.format_exc()})
        sys.exit(1)
    finally:
        if app is not None:
            try:
                app._close()
            except Exception:
                pass
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass


def main():
    multiprocessing.freeze_support()
    _ensure_stdio()
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
        except (AttributeError, OSError):
            pass
        try: ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception: pass
    for arg in sys.argv[1:]:
        if arg == "--smoke-test":
            _run_smoke_test("-")
            return
        if arg.startswith("--smoke-test="):
            _run_smoke_test(arg.split("=", 1)[1])
            return
    crash_log_path = _install_crash_handlers()
    root = create_ui_root()
    orig_tk_exc = root.report_callback_exception

    def _tk_exc(exc, val, tb):
        _write_crash_traceback("Unhandled Tk callback exception:", exc, val, tb)
        orig_tk_exc(exc, val, tb)

    root.report_callback_exception = _tk_exc
    root.withdraw()
    app = VaalAurasApp(root)
    app._crash_log_path = crash_log_path
    app._incident_log = _INCIDENT_LOG
    root.deiconify()
    root.mainloop()


if __name__ == "__main__":
    main()
