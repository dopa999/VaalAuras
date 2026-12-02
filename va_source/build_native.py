"""Build Windows and Linux CPython 3.12 extensions with Cython and Zig.

Package the assets and sign the manifest used for delta updates.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request

from build_exe import _collect_group_files
from va_assets import build_asset_pak
from va_config import APP_VERSION
from va_manifest_sig import load_signing_key, sign_manifest
from va_updater import DEPS_FINGERPRINT

SOURCE_DIR = Path(__file__).resolve().parent
ROOT = SOURCE_DIR.parent
BUILD_DIR = ROOT / "build"
COMPILER_VENV = BUILD_DIR / ".compiler-venv"
NATIVE_OUT_DIR = BUILD_DIR / "native"
WIN_NATIVE_DIR = NATIVE_OUT_DIR / "win-x64"
LINUX_NATIVE_DIR = NATIVE_OUT_DIR / "linux-x64"
CYTHON_C_DIR = NATIVE_OUT_DIR / "c_src"
LINUX_HEADERS_DIR = BUILD_DIR / "toolchains" / "linux-py312-include"
RELEASE_DIR = ROOT / "dist" / "release"

_EXCLUDED_RUNTIME_MODULES = frozenset({
    "va_barsWORKING.py",
})

_PBS_LATEST_API = "https://api.github.com/repos/astral-sh/python-build-standalone/releases/latest"


def collect_runtime_modules(root_dir: Path = SOURCE_DIR) -> list[Path]:
    """Find runtime modules in the source root, excluding local reference files."""
    modules = [
        p for p in sorted(root_dir.glob("va_*.py"), key=lambda path: path.name.casefold())
        if p.is_file() and p.name not in _EXCLUDED_RUNTIME_MODULES
    ]
    if not any(m.name == "va_bars.py" for m in modules):
        raise FileNotFoundError(f"Missing required entry module va_bars.py in {root_dir}")
    return modules


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_uv_exe() -> Path:
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "VaalAuras" / "tools" / "uv.exe",
        Path(shutil.which("uv") or ""),
    ]
    for path in candidates:
        if path and path.is_file():
            return path
    raise FileNotFoundError("uv executable not found. Run VaalAuras installer or install uv first.")


def find_win_py312_home() -> Path:
    py_root = Path(os.environ.get("LOCALAPPDATA", "")) / "VaalAuras" / "python"
    if py_root.is_dir():
        for entry in sorted(py_root.iterdir(), reverse=True):
            if entry.is_dir() and (entry / "include" / "Python.h").is_file() and (entry / "python312.dll").is_file():
                return entry
    raise FileNotFoundError(f"Managed CPython 3.12 with include/Python.h not found under {py_root}")


def ensure_compiler_venv(win_py312: Path) -> Path:
    venv_py = COMPILER_VENV / "Scripts" / "python.exe"
    if venv_py.is_file():
        probe = subprocess.run(
            [str(venv_py), "-c", "import Cython, ziglang"],
            capture_output=True,
            check=False,
        )
        if probe.returncode == 0:
            return venv_py
    uv_exe = find_uv_exe()
    COMPILER_VENV.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(uv_exe), "venv", str(COMPILER_VENV), "--python", str(win_py312 / "python.exe"), "--clear"], check=True)
    subprocess.run([str(uv_exe), "pip", "install", "--python", str(venv_py), "cython", "ziglang"], check=True)
    return venv_py


def ensure_linux_py312_headers() -> Path:
    """Download and extract only include/python3.12 headers from python-build-standalone once."""
    if (LINUX_HEADERS_DIR / "Python.h").is_file():
        return LINUX_HEADERS_DIR

    req = urllib.request.Request(
        _PBS_LATEST_API,
        headers={"Accept": "application/vnd.github+json", "User-Agent": "VaalAurasBuild/1.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        rel = json.loads(resp.read().decode("utf-8"))

    asset_url = None
    for asset in rel.get("assets", []):
        name = str(asset.get("name", ""))
        if (
            name.startswith("cpython-3.12.")
            and "x86_64-unknown-linux-gnu-install_only_stripped.tar.gz" in name
        ):
            asset_url = asset.get("browser_download_url")
            break
    if not asset_url:
        raise RuntimeError("Could not locate Linux CPython 3.12 install_only_stripped release asset.")

    print(f"Downloading Linux CPython 3.12 headers from {asset_url}...", flush=True)
    LINUX_HEADERS_DIR.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vaalauras_linux_hdr_") as tmp:
        archive = Path(tmp) / "linux_py312.tar.gz"
        urllib.request.urlretrieve(asset_url, archive)
        stage = Path(tmp) / "hdr"
        stage.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                norm = member.name.replace("\\", "/")
                marker = "/include/python3.12/"
                idx = norm.find(marker)
                if idx < 0:
                    continue
                rel_hdr = norm[idx + len(marker):]
                if not rel_hdr or ".." in rel_hdr.split("/"):
                    continue
                dest = stage / rel_hdr
                dest.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is not None:
                    with src, open(dest, "wb") as out:
                        shutil.copyfileobj(src, out)
        if not (stage / "Python.h").is_file():
            raise RuntimeError("Extracted Linux archive did not contain include/python3.12/Python.h")
        if LINUX_HEADERS_DIR.exists():
            shutil.rmtree(LINUX_HEADERS_DIR)
        shutil.move(str(stage), str(LINUX_HEADERS_DIR))
    return LINUX_HEADERS_DIR


def _cythonize_all(compiler_py: Path, modules: list[Path], c_out_dir: Path) -> list[tuple[str, Path]]:
    """Transpile all runtime va_*.py modules to C in a single Python process (fast & parallel-safe)."""
    c_out_dir.mkdir(parents=True, exist_ok=True)
    script = (
        "import json, pathlib, sys\n"
        "from Cython.Compiler import Main, Options\n"
        "Options.docstrings = False\n"
        "Options.emit_code_comments = False\n"
        "out_dir = pathlib.Path(sys.argv[1])\n"
        "files = json.loads(sys.argv[2])\n"
        "for src in files:\n"
        "    p = pathlib.Path(src)\n"
        "    out_c = out_dir / (p.stem + '.c')\n"
        "    opts = Main.CompilationOptions(\n"
        "        language_level=3,\n"
        "        output_file=str(out_c),\n"
        "        compiler_directives={'binding': True, 'linetrace': False, 'embedsignature': False, 'annotation_typing': False},\n"
        "    )\n"
        "    res = Main.compile(str(p), opts)\n"
        "    if res.num_errors:\n"
        "        raise SystemExit(f'Cython failed on {p.name}: {res.num_errors} errors')\n"
        "print(f'Cythonized {len(files)} modules OK', flush=True)\n"
    )
    subprocess.run(
        [str(compiler_py), "-c", script, str(c_out_dir), json.dumps([str(m) for m in modules])],
        check=True,
    )
    return [(m.stem, c_out_dir / f"{m.stem}.c") for m in modules]


def _compile_one_win(compiler_py: Path, win_py312: Path, stem: str, c_path: Path, out_dir: Path) -> Path:
    out_pyd = out_dir / f"{stem}.cp312-win_amd64.pyd"
    cmd = [
        str(compiler_py), "-m", "ziglang", "cc",
        "-target", "x86_64-windows-gnu",
        "-shared", "-O2", "-s",
        "-DCYTHON_WITHOUT_ASSERTIONS",
        "-Werror=int-to-pointer-cast",
        "-Werror=pointer-to-int-cast",
        "-Werror=incompatible-pointer-types",
        "-Werror=int-conversion",
        "-Wno-unused-function", "-Wno-unused-variable", "-Wno-macro-redefined",
        f"-I{win_py312 / 'include'}",
        str(c_path),
        str(win_py312 / "python312.dll"),
        "-o", str(out_pyd),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Windows compile failed for {stem}:\n{res.stderr}")
    return out_pyd


def _compile_one_linux(compiler_py: Path, linux_inc: Path, stem: str, c_path: Path, out_dir: Path) -> Path:
    out_so = out_dir / f"{stem}.cpython-312-x86_64-linux-gnu.so"
    cmd = [
        str(compiler_py), "-m", "ziglang", "cc",
        "-target", "x86_64-linux-gnu.2.28",
        "-shared", "-fPIC", "-O2", "-s",
        "-DCYTHON_WITHOUT_ASSERTIONS",
        "-Werror=int-to-pointer-cast",
        "-Werror=pointer-to-int-cast",
        "-Werror=incompatible-pointer-types",
        "-Werror=int-conversion",
        "-Wno-unused-function", "-Wno-unused-variable",
        f"-I{linux_inc}",
        str(c_path),
        "-o", str(out_so),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Linux cross-compile failed for {stem}:\n{res.stderr}")
    header = out_so.read_bytes()[:4]
    if header != b"\x7fELF":
        raise RuntimeError(f"Compiled Linux library {out_so.name} does not have ELF header: {header!r}")
    return out_so


def _pack_code_targz(source_dir: Path, pattern: str, target_tgz: Path) -> tuple[int, int, str]:
    target_tgz.parent.mkdir(parents=True, exist_ok=True)
    tmp_tgz = target_tgz.with_suffix(".tmp.tar.gz")
    files = sorted(source_dir.glob(pattern), key=lambda p: p.name.casefold())
    if not files:
        raise FileNotFoundError(f"No compiled binaries matching {pattern} in {source_dir}")
    with tarfile.open(tmp_tgz, "w:gz", compresslevel=6) as tf:
        for item in files:
            tf.add(item, arcname=item.name, recursive=False)
    os.replace(tmp_tgz, target_tgz)
    return len(files), target_tgz.stat().st_size, sha256_file(target_tgz)


def build_all_native_artifacts(
    *,
    root_dir: Path = ROOT,
    targets: tuple[str, ...] = ("windows", "linux"),
    max_workers: int | None = None,
    sign: bool = True,
) -> dict:
    """Compile native Windows .pyd and/or Linux .so binaries, VAALPAK1 assets, and delta manifest."""
    win_py312 = find_win_py312_home()
    compiler_py = ensure_compiler_venv(win_py312)
    modules = collect_runtime_modules(root_dir / SOURCE_DIR.name)
    workers = max_workers or max(2, min(8, (os.cpu_count() or 4)))

    if CYTHON_C_DIR.exists():
        shutil.rmtree(CYTHON_C_DIR)
    print(f"Transpiling {len(modules)} runtime modules with Cython...", flush=True)
    c_pairs = _cythonize_all(compiler_py, modules, CYTHON_C_DIR)

    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = RELEASE_DIR / "vaalauras-update-manifest.json"
    manifest: dict = {
        "version": APP_VERSION,
        "deps_fingerprint": DEPS_FINGERPRINT,
        "python_abi": "cp312",
    }

    # Use the same asset groups as the standalone build.
    asset_entries: list[tuple[str, Path]] = []
    for _group_name, group_files in _collect_group_files(root_dir):
        asset_entries.extend(group_files)
    pak_path = RELEASE_DIR / "vaalauras-assets.pak"
    pak_count, pak_raw_bytes, pak_sha = build_asset_pak(asset_entries, pak_path)
    pak_size = pak_path.stat().st_size
    if len(targets) < 2 and manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = None
        previous_pak = existing.get("assets_pak") if isinstance(existing, dict) else None
        # Reuse an archive only with the pack its asset paths were built for.
        if (
            isinstance(previous_pak, dict)
            and previous_pak.get("sha256") == pak_sha
            and existing.get("version") == APP_VERSION
            and existing.get("deps_fingerprint") == DEPS_FINGERPRINT
            and existing.get("python_abi") == "cp312"
        ):
            for other_target, key, entry in (
                ("windows", "code_win_x64", "va_bars.cp312-win_amd64.pyd"),
                ("linux", "code_linux_x64", "va_bars.cpython-312-x86_64-linux-gnu.so"),
            ):
                if other_target in targets or not isinstance(existing.get(key), dict):
                    continue
                other_file = existing[key].get("file")
                if isinstance(other_file, str):
                    # An archive from before the rename uses different module and asset names.
                    try:
                        with tarfile.open(RELEASE_DIR / other_file, "r:gz") as archive:
                            if archive.getmember(entry).isfile():
                                manifest[key] = existing[key]
                    except (OSError, EOFError, KeyError, tarfile.TarError):
                        pass

    manifest["assets_pak"] = {
        "file": pak_path.name,
        "entries": pak_count,
        "size": pak_size,
        "sha256": pak_sha,
    }
    print(
        f"Built {pak_path.name}: {pak_count} assets ({pak_raw_bytes / 1_048_576:.1f} MB, sha256={pak_sha[:12]}).",
        flush=True,
    )

    if "windows" in targets:
        if WIN_NATIVE_DIR.exists():
            shutil.rmtree(WIN_NATIVE_DIR)
        WIN_NATIVE_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Compiling {len(c_pairs)} Windows x64 .pyd binaries ({workers} threads)...", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(_compile_one_win, compiler_py, win_py312, stem, c_path, WIN_NATIVE_DIR)
                for stem, c_path in c_pairs
            ]
            for fut in as_completed(futs):
                fut.result()
        win_tgz = RELEASE_DIR / "vaalauras-code-win-x64.tar.gz"
        w_cnt, w_size, w_sha = _pack_code_targz(WIN_NATIVE_DIR, "*.pyd", win_tgz)
        manifest["code_win_x64"] = {
            "file": win_tgz.name,
            "modules": w_cnt,
            "size": w_size,
            "sha256": w_sha,
        }
        print(
            f"Built Windows native code archive: {w_cnt} .pyd binaries -> {win_tgz.name} ({w_size / 1_048_576:.1f} MB).",
            flush=True,
        )

    if "linux" in targets:
        linux_inc = ensure_linux_py312_headers()
        if LINUX_NATIVE_DIR.exists():
            shutil.rmtree(LINUX_NATIVE_DIR)
        LINUX_NATIVE_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Cross-compiling {len(c_pairs)} Linux x64 .so binaries ({workers} threads)...", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(_compile_one_linux, compiler_py, linux_inc, stem, c_path, LINUX_NATIVE_DIR)
                for stem, c_path in c_pairs
            ]
            for fut in as_completed(futs):
                fut.result()
        linux_tgz = RELEASE_DIR / "vaalauras-code-linux-x64.tar.gz"
        l_cnt, l_size, l_sha = _pack_code_targz(LINUX_NATIVE_DIR, "*.so", linux_tgz)
        manifest["code_linux_x64"] = {
            "file": linux_tgz.name,
            "modules": l_cnt,
            "size": l_size,
            "sha256": l_sha,
        }
        print(
            f"Built Linux native code archive: {l_cnt} .so binaries -> {linux_tgz.name} ({l_size / 1_048_576:.1f} MB).",
            flush=True,
        )

    if sign:
        manifest = sign_manifest(manifest, load_signing_key())

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {'signed ' if sign else ''}update manifest: {manifest_path}", flush=True)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compile VaalAuras native .pyd/.so binaries and VAALPAK1 assets.")
    parser.add_argument("--windows-only", action="store_true", help="Compile Windows .pyd binaries only.")
    parser.add_argument("--linux-only", action="store_true", help="Compile Linux .so binaries only.")
    parser.add_argument("--allow-unsigned", action="store_true", help="Skip ECDSA manifest signing (local dev only).")
    args = parser.parse_args(argv)
    if args.windows_only:
        targets = ("windows",)
    elif args.linux_only:
        targets = ("linux",)
    else:
        targets = ("windows", "linux")
    build_all_native_artifacts(targets=targets, sign=not args.allow_unsigned)


if __name__ == "__main__":
    main()
