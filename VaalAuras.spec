# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building the standalone VaalAuras Windows executable."""

import importlib.util
import os
from pathlib import Path
import sys

from PyInstaller.utils.hooks import (
    collect_all,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

sys.setrecursionlimit(max(sys.getrecursionlimit(), 5000))

ROOT = Path(SPECPATH).resolve()
SOURCE_DIR = ROOT / "va_source"
BUILD_DIR = ROOT / "build"
GENERATED_PKG_DIR = BUILD_DIR / "_generated_pkg"
ASSETS_PKG_DIR = GENERATED_PKG_DIR / "_vaalauras_assets"
CONSOLE_MODE = os.environ.get("VAALAURAS_CONSOLE", "0") == "1"
SKIP_MODELS = os.environ.get("VAALAURAS_SKIP_MODELS", "0") == "1"

icon_path = BUILD_DIR / "vaalauras.ico"
version_path = BUILD_DIR / "version_info.txt"

datas = []
binaries = []
hiddenimports = [
    "ctypes.wintypes",
    "cv2",
    "dxcam",
    "easyocr",
    "easyocr.craft",
    "easyocr.detection",
    "easyocr.model.model",
    "easyocr.model.modules",
    "easyocr.model.vgg_model",
    "easyocr.recognition",
    "mss",
    "onnx",
    "onnxruntime",
    "PIL.ImageTk",
    "va_assets",
    "va_gpu_backend",
    "va_gpu_capture",
    "va_gpu_ocr",
    "va_sound_alerts",
    "scipy.ndimage",
    "skimage.color",
    "skimage.io",
    "skimage.transform",
    "tkinter",
    "tkinter.colorchooser",
    "tkinter.filedialog",
    "tkinter.messagebox",
    "tkinter.ttk",
    "torch",
    "torchvision",
]

# 1. Include all Python-compiled asset chunks (icons, artwork, markers, lists, audio presets)
# directly inside PYZ-00.pyz so no loose icon/asset folders sit in _internal/.
if ASSETS_PKG_DIR.is_dir():
    hiddenimports.append("_vaalauras_assets")
    for mod_file in sorted(ASSETS_PKG_DIR.glob("*.py")):
        if mod_file.stem != "__init__":
            hiddenimports.append(f"_vaalauras_assets.{mod_file.stem}")
else:
    raise FileNotFoundError(
        f"Generated asset package missing at {ASSETS_PKG_DIR}. Run `python va_source/build_exe.py`."
    )

# 2. Optional offline EasyOCR PyTorch weights and matching DirectML ONNX cache.
if not SKIP_MODELS:
    mod_root = Path(
        os.environ.get("EASYOCR_MODULE_PATH")
        or os.environ.get("MODULE_PATH")
        or (Path.home() / ".EasyOCR")
    )
    ocr_model_dir = mod_root / "model"
    bundled_pth = {}
    for fname in ("craft_mlt_25k.pth", "english_g2.pth"):
        fpath = ocr_model_dir / fname
        if fpath.is_file():
            datas.append((str(fpath), "ocr_models"))
            bundled_pth[fname] = fpath.stat().st_size

    if len(bundled_pth) == 2:
        local_app = os.environ.get("LOCALAPPDATA")
        onnx_cache = (Path(local_app) if local_app else (Path.home() / ".cache")) / "VaalAuras" / "onnx_cache"
        sig = (
            f"v2_h64_craft_mlt_25k.pth_{bundled_pth['craft_mlt_25k.pth']}"
            f"_english_g2.pth_{bundled_pth['english_g2.pth']}"
        )
        for prefix in ("craft", "crnn_fe", "crnn_seq"):
            onnx_file = onnx_cache / f"{prefix}_{sig}.onnx"
            if onnx_file.is_file():
                datas.append((str(onnx_file), "onnx_models"))

# 3. Third-party runtime packages: keep Python modules compiled in PYZ rather than loose .py files,
# and only extract required native DLLs/PYDs (plus English EasyOCR character/dict files via hook).
for pkg in ("onnxruntime", "dxcam"):
    if importlib.util.find_spec(pkg) is not None:
        binaries.extend(collect_dynamic_libs(pkg))
        hiddenimports.extend(collect_submodules(pkg))

for pkg in ("easyocr", "comtypes", "mss"):
    if importlib.util.find_spec(pkg) is not None:
        hiddenimports.extend(collect_submodules(pkg))

# torchvision >= 0.29 ships stable-ABI extensions (_C_stable.pyd, image_stable.pyd) and DLLs
# that PyInstaller's older hook-torchvision misses. Bundle them directly into torchvision/.
tv_spec = importlib.util.find_spec("torchvision")
if tv_spec is not None and tv_spec.submodule_search_locations:
    tv_dir = Path(next(iter(tv_spec.submodule_search_locations)))
    for pattern in ("*.pyd", "*.dll"):
        for lib_file in sorted(tv_dir.glob(pattern)):
            binaries.append((str(lib_file), "torchvision"))

if importlib.util.find_spec("pygame") is not None:
    pg_datas, pg_binaries, pg_hidden = collect_all("pygame")
    datas.extend(pg_datas)
    binaries.extend(pg_binaries)
    hiddenimports.extend(pg_hidden)

for dist_name in (
    "torch",
    "torchvision",
    "easyocr",
    "onnxruntime-directml",
    "onnxruntime",
    "onnx",
    "numpy",
    "scipy",
    "scikit-image",
    "pillow",
):
    try:
        datas.extend(copy_metadata(dist_name))
    except Exception:
        pass

hiddenimports = sorted(set(hiddenimports))

a = Analysis(
    [str(SOURCE_DIR / "va_bars.py")],
    pathex=[str(SOURCE_DIR), str(GENERATED_PKG_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={"easyocr": {"lang_codes": ["en"]}},
    runtime_hooks=[],
    excludes=[
        "IPython",
        "jupyter",
        "notebook",
        "pytest",
        "PyQt5",
        "PyQt6",
        "PySide2",
        "PySide6",
        "sphinx",
        "wx",
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VaalAuras",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=CONSOLE_MODE,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(icon_path) if icon_path.is_file() else None,
    version=str(version_path) if version_path.is_file() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="VaalAuras",
)
