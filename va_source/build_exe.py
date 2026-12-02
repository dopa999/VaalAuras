"""Build the standalone Windows VaalAuras.exe bundle with PyInstaller."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from PIL import Image, ImageEnhance
from va_config import APP_VERSION

ROOT = Path(__file__).resolve().parents[1]
BUILD_DIR = ROOT / "build"
GENERATED_PKG_DIR = BUILD_DIR / "_generated_pkg"
ASSETS_PKG_DIR = GENERATED_PKG_DIR / "_vaalauras_assets"
DIST_DIR = ROOT / "dist" / "VaalAuras"
EXE_PATH = DIST_DIR / "VaalAuras.exe"
ICON_PATH = BUILD_DIR / "vaalauras.ico"
VERSION_PATH = BUILD_DIR / "version_info.txt"
LOGO_PATH = ROOT / "va_assets/va_artwork" / "vaalauras_logo.png"

ICON_SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
ASSET_CHUNK_TARGET_BYTES = 1_500_000

ASSET_GROUPS = (
    ("charms", ("va_assets/va_charms",)),
    ("flasks", ("va_assets/va_flasks",)),
    ("sounds", ("va_assets/va_sounds",)),
    ("skills", ("va_assets/va_skill_icons",)),
    ("artwork", ("va_assets/va_artwork",)),
    ("buffs", ("va_assets/va_player_buffs",)),
)

ROOT_ASSET_FILES = ("abilities.txt",)

VERSION_INFO_TEMPLATE = """# UTF-8
VSVersionInfo(
  ffi=FixedFileInfo(
    filevers={filevers},
    prodvers={filevers},
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0)
  ),
  kids=[
    StringFileInfo(
      [
        StringTable(
          u'040904B0',
          [
            StringStruct(u'CompanyName', u'VaalAuras'),
            StringStruct(u'FileDescription', u'VaalAuras - Path of Exile 2 Overlay'),
            StringStruct(u'FileVersion', u'{file_version}'),
            StringStruct(u'InternalName', u'VaalAuras'),
            StringStruct(u'OriginalFilename', u'VaalAuras.exe'),
            StringStruct(u'ProductName', u'VaalAuras'),
            StringStruct(u'ProductVersion', u'{product_version}'),
          ]
        )
      ]
    ),
    VarFileInfo([VarStruct(u'Translation', [1033, 1200])])
  ]
)
"""


def _collect_group_files(root: Path) -> list[tuple[str, list[tuple[str, Path]]]]:
    groups: list[tuple[str, list[tuple[str, Path]]]] = []

    root_files: list[tuple[str, Path]] = []
    for name in ROOT_ASSET_FILES:
        src = root / name
        if src.is_file():
            root_files.append((name, src))
    if root_files:
        groups.append(("root", root_files))

    for group_name, dir_names in ASSET_GROUPS:
        items: list[tuple[str, Path]] = []
        for dir_name in dir_names:
            base = root / dir_name
            if not base.is_dir():
                continue
            for file_path in sorted(base.rglob("*"), key=lambda p: p.as_posix().casefold()):
                if file_path.is_file():
                    rel = file_path.relative_to(root).as_posix()
                    items.append((rel, file_path))
        if items:
            groups.append((group_name, items))
    return groups


def generate_asset_package(
    root: Path = ROOT,
    pkg_dir: Path = ASSETS_PKG_DIR,
    *,
    chunk_target_bytes: int = ASSET_CHUNK_TARGET_BYTES,
) -> tuple[int, int, int]:
    """Pack icons, artwork, text lists, and audio presets into sharded Python modules."""
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    pkg_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, str] = {}
    dir_entries: dict[str, set[str]] = {}
    chunk_names: list[str] = []
    total_files = 0
    total_bytes = 0

    def _write_chunk(chunk_name: str, entries: list[tuple[str, bytes]]) -> None:
        chunk_names.append(chunk_name)
        lines = [
            f'"""Auto-generated packed asset chunk `{chunk_name}`."""\n\n',
            "DATA = {\n",
        ]
        for rel, raw in entries:
            manifest[rel] = chunk_name
            parent, _, leaf = rel.rpartition("/")
            dir_entries.setdefault(parent, set()).add(leaf)
            lines.append(f"    {rel!r}: {raw!r},\n")
        lines.append("}\n")
        (pkg_dir / f"{chunk_name}.py").write_text("".join(lines), encoding="utf-8")

    for group_name, files in _collect_group_files(root):
        chunk_idx = 0
        current: list[tuple[str, bytes]] = []
        current_bytes = 0
        for rel, src in files:
            raw = src.read_bytes()
            total_files += 1
            total_bytes += len(raw)
            if current and current_bytes + len(raw) > chunk_target_bytes:
                _write_chunk(f"{group_name}_{chunk_idx}", current)
                chunk_idx += 1
                current = []
                current_bytes = 0
            current.append((rel, raw))
            current_bytes += len(raw)
        if current:
            _write_chunk(f"{group_name}_{chunk_idx}", current)

    dir_index = {
        folder: tuple(sorted(names, key=str.casefold))
        for folder, names in sorted(dir_entries.items())
    }
    init_lines = [
        '"""Auto-generated index of Python-packed VaalAuras assets."""\n\n',
        f"CHUNKS = {tuple(chunk_names)!r}\n\n",
        "MANIFEST = {\n",
        *(f"    {rel!r}: {chunk!r},\n" for rel, chunk in sorted(manifest.items())),
        "}\n\n",
        "DIR_INDEX = {\n",
        *(f"    {folder!r}: {names!r},\n" for folder, names in dir_index.items()),
        "}\n",
    ]
    (pkg_dir / "__init__.py").write_text("".join(init_lines), encoding="utf-8")
    return total_files, len(chunk_names), total_bytes


def generate_icon(source_png: Path = LOGO_PATH, target_ico: Path = ICON_PATH) -> Path:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    with Image.open(source_png) as raw:
        img = raw.convert("RGBA")
        side = min(img.size)
        if img.width != img.height:
            left = (img.width - side) // 2
            top = (img.height - side) // 2
            img = img.crop((left, top, left + side, top + side))
        img = ImageEnhance.Brightness(img).enhance(1.15)
        img.save(target_ico, format="ICO", sizes=ICON_SIZES)
    return target_ico


def write_version_info(target_path: Path = VERSION_PATH, version: str = APP_VERSION) -> Path:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    nums = [int(n) for n in re.findall(r"\d+", version.split("-", 1)[0])[:4]]
    while len(nums) < 4:
        nums.append(0)
    filevers = tuple(nums)
    file_version = ".".join(str(n) for n in filevers)
    target_path.write_text(
        VERSION_INFO_TEMPLATE.format(
            filevers=filevers,
            file_version=file_version,
            product_version=version,
        ),
        encoding="utf-8",
    )
    return target_path


def run_smoke_test(exe_path: Path = EXE_PATH) -> dict:
    settings_file = exe_path.parent / "va_settings.json"
    had_settings = settings_file.exists()
    with tempfile.TemporaryDirectory() as tmp:
        report_path = Path(tmp) / "smoke_report.json"
        try:
            proc = subprocess.run(
                [str(exe_path), f"--smoke-test={report_path}"],
                cwd=str(exe_path.parent),
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            if not report_path.is_file():
                raise RuntimeError(
                    f"VaalAuras.exe exited {proc.returncode} without writing smoke_report.json.\n"
                    f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
                )
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if proc.returncode != 0 or not report.get("ok", False):
                raise RuntimeError(
                    f"VaalAuras.exe smoke test failed (exit {proc.returncode}):\n"
                    f"{report.get('error') or json.dumps(report, indent=2)}"
                )
            return report
        finally:
            if not had_settings and settings_file.exists():
                try:
                    settings_file.unlink()
                except OSError:
                    pass


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build VaalAuras.exe with PyInstaller.")
    parser.add_argument("--console", action="store_true", help="Attach a console window for debugging.")
    parser.add_argument("--skip-models", action="store_true", help="Do not bundle local EasyOCR/ONNX weights.")
    parser.add_argument("--no-clean", action="store_true", help="Reuse PyInstaller's build cache.")
    parser.add_argument("--verify", action="store_true", help="Run VaalAuras.exe --smoke-test after building.")
    args = parser.parse_args(argv)

    asset_count, chunk_count, asset_bytes = generate_asset_package()
    print(f"Packed {asset_count} assets ({asset_bytes / (1024 * 1024):.2f} MB) into {chunk_count} Python chunks.")
    if LOGO_PATH.is_file():
        generate_icon()
    write_version_info()

    env = os.environ.copy()
    env["VAALAURAS_CONSOLE"] = "1" if args.console else "0"
    env["VAALAURAS_SKIP_MODELS"] = "1" if args.skip_models else "0"

    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm"]
    if not args.no_clean:
        cmd.append("--clean")
    cmd.append(str(ROOT / "VaalAuras.spec"))

    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)

    if not EXE_PATH.is_file():
        raise FileNotFoundError(f"Expected executable was not created: {EXE_PATH}")
    for name in ("LICENSE", "THIRD_PARTY_NOTICES"):
        shutil.copyfile(ROOT / name, EXE_PATH.parent / name)
    print(f"Built: {EXE_PATH} ({EXE_PATH.stat().st_size / (1024 * 1024):.1f} MB)")

    if args.verify:
        print("Running frozen executable smoke test...")
        report = run_smoke_test(EXE_PATH)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
