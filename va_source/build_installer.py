"""Build the single-file WinUI 3 VaalAurasSetup.exe (and optional Linux) installer."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

from build_exe import ICON_PATH, LOGO_PATH, generate_icon
from build_native import (
    RELEASE_DIR,
    WIN_NATIVE_DIR,
    build_all_native_artifacts,
)

ROOT = Path(__file__).resolve().parents[1]
BUILD_DIR = ROOT / "build" / "installer"
WINUI_OUT_DIR = BUILD_DIR / "winui"
PAYLOAD_TAR_BR = BUILD_DIR / "winui-payload.tar.br"
BOOTSTRAP_OUT_DIR = BUILD_DIR / "bootstrapper"
DIST_EXE = ROOT / "dist" / "VaalAurasSetup.exe"

SETUP_CSPROJ = ROOT / "installer" / "VaalAuras.Setup" / "VaalAuras.Setup.csproj"
BOOTSTRAP_CSPROJ = ROOT / "installer" / "VaalAuras.Bootstrapper" / "VaalAuras.Bootstrapper.csproj"

# Unused native files pulled transitively by WindowsAppSDK.WinUI that the installer never loads.
_PRUNE_PREFIXES = (
    "WebView2Loader.dll",
    "Microsoft.DiaSymReader.Native",
)


def _pack_native_win_tar(
    native_dir: Path,
    pak_path: Path,
    manifest_path: Path,
    target_tar: Path,
) -> tuple[int, int]:
    """Pack native Windows modules, the asset archive, and the update manifest."""
    target_tar.parent.mkdir(parents=True, exist_ok=True)
    if target_tar.exists():
        target_tar.unlink()

    pyd_files = sorted(native_dir.glob("va_*.cp312-win_amd64.pyd"), key=lambda p: p.name.casefold())
    if not any(p.name == "va_bars.cp312-win_amd64.pyd" for p in pyd_files):
        raise FileNotFoundError(f"Missing compiled native va_bars.cp312-win_amd64.pyd in {native_dir}")
    if not pak_path.is_file():
        raise FileNotFoundError(f"Missing VAALPAK1 asset archive: {pak_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing update manifest: {manifest_path}")

    entries: list[tuple[str, Path]] = [(p.name, p) for p in pyd_files]
    entries.append(("vaalauras.pak", pak_path))
    entries.append(("vaalauras-update-manifest.json", manifest_path))

    file_count = 0
    total_bytes = 0
    with tarfile.open(target_tar, "w") as tf:
        for arcname, src_path in entries:
            if not (
                arcname in ("vaalauras.pak", "vaalauras-update-manifest.json")
                or (arcname.startswith("va_") and arcname.endswith(".pyd") and "/" not in arcname)
            ):
                raise ValueError(f"Refusing to pack non-whitelisted entry into installer tar: {arcname}")
            tf.add(src_path, arcname=arcname, recursive=False)
            file_count += 1
            total_bytes += src_path.stat().st_size

    print(
        f"Bundled {len(pyd_files)} native .pyd binaries + vaalauras.pak ({total_bytes / 1_048_576:.1f} MB) into installer tar.",
        flush=True,
    )
    return file_count, total_bytes


def _run(cmd: list[str], cwd: Path = ROOT) -> None:
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _prune_winui_output(winui_dir: Path) -> int:
    removed = 0
    for path in list(winui_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() in (".pdb", ".xml"):
            path.unlink()
            removed += 1
            continue
        if any(path.name.startswith(prefix) for prefix in _PRUNE_PREFIXES):
            path.unlink()
            removed += 1
    return removed


def _pack_solid_tar_br(source_dir: Path, target_file: Path) -> tuple[int, int]:
    """Pack directory into a solid tar.br archive compressed with .NET 10 Brotli quality 11."""
    target_file.parent.mkdir(parents=True, exist_ok=True)
    if target_file.exists():
        target_file.unlink()

    raw_tar = target_file.with_suffix(".tmp.tar")
    try:
        raw_bytes = 0
        with tarfile.open(raw_tar, "w") as tf:
            for item in sorted(source_dir.rglob("*"), key=lambda p: p.as_posix().casefold()):
                if item.is_file():
                    rel = item.relative_to(source_dir).as_posix()
                    tf.add(item, arcname=rel, recursive=False)
                    raw_bytes += item.stat().st_size

        compress_proj = BUILD_DIR / "_packer"
        compress_proj.mkdir(parents=True, exist_ok=True)
        (compress_proj / "Packer.csproj").write_text(
            "<Project Sdk=\"Microsoft.NET.Sdk\">\n"
            "  <PropertyGroup>\n"
            "    <OutputType>Exe</OutputType>\n"
            "    <TargetFramework>net10.0</TargetFramework>\n"
            "    <ImplicitUsings>enable</ImplicitUsings>\n"
            "  </PropertyGroup>\n"
            "</Project>\n",
            encoding="utf-8",
        )
        (compress_proj / "Program.cs").write_text(
            "using System.IO.Compression;\n"
            "using var src = File.OpenRead(args[0]);\n"
            "using var dst = File.Create(args[1]);\n"
            "using var br = new BrotliStream(dst, new BrotliCompressionOptions { Quality = 11 });\n"
            "src.CopyTo(br);\n",
            encoding="utf-8",
        )
        _run([
            "dotnet", "run", "-c", "Release",
            "--project", str(compress_proj / "Packer.csproj"),
            "--", str(raw_tar), str(target_file),
        ])
        return raw_bytes, target_file.stat().st_size
    finally:
        if raw_tar.exists():
            raw_tar.unlink()


def run_smoke_test(exe_path: Path = DIST_EXE) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        report_path = Path(tmp) / "setup_smoke.json"
        proc = subprocess.run(
            [str(exe_path), f"--smoke-test={report_path}"],
            cwd=str(exe_path.parent),
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        if not report_path.is_file():
            raise RuntimeError(
                f"VaalAurasSetup.exe exited {proc.returncode} without writing smoke report.\n"
                f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
            )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if proc.returncode != 0 or not report.get("ok", False):
            raise RuntimeError(f"VaalAurasSetup.exe smoke test failed:\n{json.dumps(report, indent=2)}")
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build single-file WinUI 3 VaalAurasSetup.exe.")
    parser.add_argument("--verify", action="store_true", help="Smoke-test VaalAurasSetup.exe after building.")
    parser.add_argument("--skip-native", action="store_true", help="Reuse existing compiled native binaries in build/native.")
    parser.add_argument("--all", action="store_true", help="Build both Windows and Linux installers + delta release assets.")
    args = parser.parse_args(argv)

    if not args.skip_native:
        targets = ("windows", "linux") if args.all else ("windows",)
        build_all_native_artifacts(targets=targets)

    if LOGO_PATH.is_file():
        generate_icon(LOGO_PATH, ICON_PATH)

    if WINUI_OUT_DIR.exists():
        shutil.rmtree(WINUI_OUT_DIR)
    if BOOTSTRAP_OUT_DIR.exists():
        shutil.rmtree(BOOTSTRAP_OUT_DIR)

    _run([
        "dotnet", "publish", str(SETUP_CSPROJ),
        "-c", "Release", "-r", "win-x64", "-p:Platform=x64",
        "-o", str(WINUI_OUT_DIR),
    ])

    pruned = _prune_winui_output(WINUI_OUT_DIR)
    print(f"Pruned {pruned} unused debug/symbol/WebView2 files from WinUI 3 output.", flush=True)

    app_files, app_bytes = _pack_native_win_tar(
        WIN_NATIVE_DIR,
        RELEASE_DIR / "vaalauras-assets.pak",
        RELEASE_DIR / "vaalauras-update-manifest.json",
        WINUI_OUT_DIR / "Assets" / "vaalauras-app.tar",
    )
    print(f"Bundled {app_files} native Windows app artifacts ({app_bytes / 1_048_576:.1f} MB) into installer.", flush=True)

    raw_bytes, br_bytes = _pack_solid_tar_br(WINUI_OUT_DIR, PAYLOAD_TAR_BR)
    print(
        f"Packed WinUI 3 payload: {raw_bytes / 1_048_576:.1f} MB -> "
        f"{br_bytes / 1_048_576:.1f} MB ({br_bytes * 100.0 / max(1, raw_bytes):.1f}%)",
        flush=True,
    )

    _run([
        "dotnet", "publish", str(BOOTSTRAP_CSPROJ),
        "-c", "Release", "-r", "win-x64",
        "-o", str(BOOTSTRAP_OUT_DIR),
    ])

    built_exe = BOOTSTRAP_OUT_DIR / "VaalAurasSetup.exe"
    if not built_exe.is_file():
        raise FileNotFoundError(f"Expected single-file bootstrapper not found: {built_exe}")

    DIST_EXE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built_exe, DIST_EXE)
    print(f"Built single-file WinUI 3 installer: {DIST_EXE} ({DIST_EXE.stat().st_size / 1_048_576:.1f} MB)", flush=True)

    if args.all:
        from build_linux_installer import build_linux_installer
        build_linux_installer(skip_native=True)

    if args.verify:
        print("Running single-file VaalAurasSetup.exe smoke test...", flush=True)
        report = run_smoke_test(DIST_EXE)
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
