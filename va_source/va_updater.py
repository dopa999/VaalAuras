"""Check the public release endpoint and apply signed delta updates."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import threading
from typing import Callable
import urllib.error
import urllib.parse
import urllib.request

from va_assets import PAK_FILENAME
from va_config import APP_DIR, APP_VERSION
from va_manifest_sig import is_valid_sha256, verify_manifest_signature

DEFAULT_UPDATE_URL = "https://vaalauras.com/api/releases/latest"
UPDATE_CHECK_INTERVAL_SECONDS = 4 * 60 * 60
_USER_AGENT = f"VaalAuras/{APP_VERSION}"
_VERSION_PART_RE = re.compile(r"\d+")
_PRERELEASE_SUFFIX_RE = re.compile(r"-?(alpha|beta|rc)(?:[.-]?(\d+))?$", re.IGNORECASE)
_PRERELEASE_RANK = {"alpha": 0, "beta": 1, "rc": 2}

# Fingerprint of the Python runtime dependency stack (bumped only when pip packages change).
DEPS_FINGERPRINT = "py312-torch-easyocr-cv-dml-audio-v2"


@dataclass(frozen=True)
class ReleaseAsset:
    name: str
    size: int
    download_url: str
    digest: str = ""


@dataclass(frozen=True)
class ReleaseInfo:
    version: str
    tag: str
    name: str
    notes: str
    published_at: str
    assets: tuple[ReleaseAsset, ...]

    def find_asset(self, filename: str) -> ReleaseAsset | None:
        target = filename.casefold()
        for asset in self.assets:
            if asset.name.casefold() == target:
                return asset
        return None


@dataclass(frozen=True)
class DeltaUpdatePlan:
    release: ReleaseInfo
    code_asset: ReleaseAsset | None
    code_sha256: str
    assets_pak_asset: ReleaseAsset | None
    assets_pak_sha256: str
    need_assets_pak: bool
    needs_full_installer: bool
    installer_asset: ReleaseAsset | None
    estimated_download_bytes: int
    deps_fingerprint: str = DEPS_FINGERPRINT


def parse_version(raw: str | None) -> tuple[int, ...]:
    """Parse a semantic version string like 'v1.0.2' into a comparable integer tuple."""
    if not raw:
        return (0, 0, 0)
    parts = [int(tok) for tok in _VERSION_PART_RE.findall(str(raw).strip())]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts[:4])


def is_safe_download_url(url: str | None, *, allow_loopback_http: bool = True) -> bool:
    """Allow https:// URLs (and loopback http:// for local tests); reject file:// and unsafe schemes."""
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urllib.parse.urlparse(url.strip())
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https" and host:
        return True
    if allow_loopback_http and scheme == "http" and host in ("127.0.0.1", "localhost", "::1"):
        return True
    return False


def is_newer_version(remote_version: str | None, current_version: str = APP_VERSION) -> bool:
    def sort_key(raw: str | None) -> tuple[tuple[int, ...], int, int]:
        version = (raw or "").strip()
        pre = _PRERELEASE_SUFFIX_RE.search(version)
        if pre:
            kind = pre.group(1).lower()
            return parse_version(version[:pre.start()]), _PRERELEASE_RANK.get(kind, 0), int(pre.group(2) or 0)
        return parse_version(version), 3, 0

    return sort_key(remote_version) > sort_key(current_version)


def update_endpoint_url(override_url: str | None = None) -> str:
    if override_url and override_url.strip():
        return override_url.strip()
    env_url = os.environ.get("VAALAURAS_UPDATE_URL", "").strip()
    return env_url or DEFAULT_UPDATE_URL


def platform_code_archive_name(platform_name: str | None = None) -> str:
    plat = (platform_name or sys.platform).lower()
    if plat.startswith("win"):
        return "vaalauras-code-win-x64.tar.gz"
    return "vaalauras-code-linux-x64.tar.gz"


def platform_installer_asset_name(platform_name: str | None = None) -> str:
    plat = (platform_name or sys.platform).lower()
    if plat.startswith("win"):
        return "VaalAurasSetup.exe"
    return "VaalAurasSetup-linux-x86_64.sh"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _http_get_json(url: str, timeout: float = 8.0) -> dict | None:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    data = json.loads(raw)
    return data if isinstance(data, dict) else None


def parse_release_payload(data: dict) -> ReleaseInfo | None:
    """Parse either vaalauras.com Worker relay JSON or GitHub Releases API JSON."""
    if not isinstance(data, dict):
        return None
    if data.get("ok") is False:
        return None

    tag = str(data.get("tag") or data.get("tag_name") or "").strip()
    version = str(data.get("version") or tag.lstrip("vV")).strip()
    if not version:
        return None
    if not tag:
        tag = f"v{version}"
    name = str(data.get("name") or f"VaalAuras {tag}").strip()
    notes = str(data.get("notes") if "notes" in data else data.get("body") or "").strip()
    published_at = str(data.get("publishedAt") or data.get("published_at") or "").strip()

    raw_assets = data.get("assets")
    assets: list[ReleaseAsset] = []
    if isinstance(raw_assets, list):
        for item in raw_assets:
            if not isinstance(item, dict):
                continue
            a_name = str(item.get("name") or "").strip()
            a_url = str(item.get("downloadUrl") or item.get("browser_download_url") or "").strip()
            if not a_name or not is_safe_download_url(a_url):
                continue
            assets.append(
                ReleaseAsset(
                    name=a_name,
                    size=int(item.get("size") or 0),
                    download_url=a_url,
                    digest=str(item.get("digest") or ""),
                )
            )
    return ReleaseInfo(
        version=version,
        tag=tag,
        name=name,
        notes=notes,
        published_at=published_at,
        assets=tuple(assets),
    )


def check_for_update(
    current_version: str = APP_VERSION,
    *,
    url: str | None = None,
    timeout: float = 8.0,
) -> ReleaseInfo | None:
    """Query the release endpoint and return ReleaseInfo if a newer version exists."""
    if os.environ.get("VAALAURAS_DISABLE_UPDATE_CHECK", "").strip() == "1":
        return None
    try:
        payload = _http_get_json(update_endpoint_url(url), timeout=timeout)
    except (OSError, urllib.error.URLError, ValueError, json.JSONDecodeError):
        return None
    release = parse_release_payload(payload) if payload else None
    if release is None:
        return None
    if not is_newer_version(release.version, current_version):
        return None
    return release


def _read_local_install_manifest(install_root: Path) -> dict:
    manifest_path = install_root / "install_manifest.json"
    if not manifest_path.is_file():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def resolve_install_root(app_dir: str | Path = APP_DIR) -> Path | None:
    """Return the VaalAuras installation root if running from an installed folder."""
    app_path = Path(app_dir).resolve()
    parent = app_path.parent
    if app_path.name.casefold() == "app" and (
        (parent / "install_manifest.json").is_file()
        or (parent / "venv").is_dir()
    ):
        return parent
    return None


def plan_delta_update(
    release: ReleaseInfo,
    *,
    app_dir: str | Path = APP_DIR,
    platform_name: str | None = None,
    timeout: float = 10.0,
) -> DeltaUpdatePlan:
    """Determine the minimal set of files to download for updating an existing installation."""
    code_name = platform_code_archive_name(platform_name)
    installer_name = platform_installer_asset_name(platform_name)
    code_asset = release.find_asset(code_name)
    pak_asset = release.find_asset("vaalauras-assets.pak")
    installer_asset = release.find_asset(installer_name)
    manifest_asset = release.find_asset("vaalauras-update-manifest.json")

    if manifest_asset is None:
        raise ValueError("Release is missing signed vaalauras-update-manifest.json.")
    try:
        manifest = _http_get_json(manifest_asset.download_url, timeout=timeout)
    except (OSError, urllib.error.URLError, ValueError, json.JSONDecodeError) as err:
        raise ValueError(f"Failed to download update manifest: {err}") from err
    if not isinstance(manifest, dict):
        raise ValueError("Update manifest is empty or invalid JSON.")
    verify_manifest_signature(manifest, expected_version=release.version)

    plat_key = "win_x64" if (platform_name or sys.platform).lower().startswith("win") else "linux_x64"
    code_meta = manifest.get(f"code_{plat_key}") if isinstance(manifest.get(f"code_{plat_key}"), dict) else {}
    pak_meta = manifest.get("assets_pak") if isinstance(manifest.get("assets_pak"), dict) else {}
    code_sha = str(code_meta.get("sha256") or "").strip().lower()
    pak_sha = str(pak_meta.get("sha256") or "").strip().lower()
    if code_asset is not None and not is_valid_sha256(code_sha):
        raise ValueError(f"Signed update manifest is missing a valid SHA-256 for {code_name}.")
    if pak_asset is not None and not is_valid_sha256(pak_sha):
        raise ValueError("Signed update manifest is missing a valid SHA-256 for vaalauras-assets.pak.")
    remote_deps = str(manifest.get("deps_fingerprint") or DEPS_FINGERPRINT).strip()

    app_path = Path(app_dir).resolve()
    install_root = resolve_install_root(app_path)
    local_manifest = _read_local_install_manifest(install_root) if install_root else {}
    local_deps = str(local_manifest.get("depsFingerprint") or DEPS_FINGERPRINT).strip()

    local_pak = app_path / PAK_FILENAME
    need_assets_pak = True
    if pak_asset is None:
        need_assets_pak = False
    elif local_pak.is_file() and pak_sha:
        try:
            local_pak_sha = str(local_manifest.get("assetsSha256") or "").strip().lower()
            if local_pak_sha != pak_sha:
                local_pak_sha = sha256_file(local_pak).lower()
            if local_pak_sha == pak_sha:
                need_assets_pak = False
        except OSError:
            need_assets_pak = True

    needs_full_installer = (
        code_asset is None
        or install_root is None
        or remote_deps != local_deps
    )

    if needs_full_installer and installer_asset is not None:
        est_bytes = installer_asset.size
    else:
        est_bytes = (code_asset.size if code_asset else 0) + (
            pak_asset.size if (need_assets_pak and pak_asset) else 0
        )

    return DeltaUpdatePlan(
        release=release,
        code_asset=code_asset,
        code_sha256=code_sha,
        assets_pak_asset=pak_asset,
        assets_pak_sha256=pak_sha,
        need_assets_pak=need_assets_pak,
        needs_full_installer=needs_full_installer,
        installer_asset=installer_asset,
        estimated_download_bytes=est_bytes,
        deps_fingerprint=remote_deps,
    )


def download_file_verified(
    url: str,
    dest_path: Path,
    *,
    expected_sha256: str = "",
    on_progress: Callable[[int, int], None] | None = None,
    timeout: float = 120.0,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Stream-download a URL to dest_path and enforce mandatory SHA-256 verification."""
    expected_norm = expected_sha256.strip().lower() if isinstance(expected_sha256, str) else ""
    if not is_valid_sha256(expected_norm):
        raise ValueError(f"Missing or invalid expected SHA-256 checksum for {dest_path.name}.")
    if not is_safe_download_url(url):
        raise ValueError(f"Refusing to download from unsafe URL scheme for {dest_path.name}.")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    hasher = hashlib.sha256()
    downloaded = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Update download cancelled.")
                chunk = resp.read(262_144)
                if not chunk:
                    break
                out.write(chunk)
                hasher.update(chunk)
                downloaded += len(chunk)
                if on_progress is not None:
                    on_progress(downloaded, total)
        actual_sha = hasher.hexdigest().lower()
        if actual_sha != expected_norm:
            raise ValueError(
                f"Checksum mismatch for {dest_path.name}: expected {expected_norm}, got {actual_sha}"
            )
        os.replace(tmp_path, dest_path)
        return dest_path
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


_APPLY_HELPER_SCRIPT = """
import json, os, pathlib, shutil, subprocess, sys, time

pid = int(sys.argv[1])
install_root = pathlib.Path(sys.argv[2])
staging_dir = pathlib.Path(sys.argv[3])
new_version = sys.argv[4]
new_assets_sha = sys.argv[5]
new_deps_fp = sys.argv[6]
relaunch_exe = sys.argv[7]
app_dir = install_root / "app"

def _pid_alive(target_pid):
    if target_pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        SYNCHRONIZE = 0x00100000
        handle = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, target_pid)
        if not handle:
            return False
        res = ctypes.windll.kernel32.WaitForSingleObject(handle, 200)
        ctypes.windll.kernel32.CloseHandle(handle)
        return res == 0x00000102
    try:
        os.kill(target_pid, 0)
        return True
    except OSError:
        return False

deadline = time.monotonic() + 20.0
while _pid_alive(pid) and time.monotonic() < deadline:
    time.sleep(0.15)
time.sleep(0.25)

def _retry_fs(fn, label):
    last_err = None
    for _ in range(15):
        try:
            fn()
            return
        except OSError as err:
            last_err = err
            time.sleep(0.2)
    raise RuntimeError(f"Failed to {label}: {last_err}")

try:
    app_dir.mkdir(parents=True, exist_ok=True)
    code_dir = staging_dir / "code"
    if code_dir.is_dir():
        # Remove stale compiled/source code files before placing the new native binaries.
        for existing in list(app_dir.iterdir()):
            if existing.is_file() and existing.suffix.lower() in (".pyd", ".so", ".py", ".pyc", ".pyz"):
                _retry_fs(existing.unlink, f"remove old file {existing.name}")
        for item in code_dir.iterdir():
            if item.is_file():
                dest = app_dir / item.name
                _retry_fs(lambda s=item, d=dest: shutil.copy2(s, d), f"install {item.name}")

    staged_pak = staging_dir / "vaalauras.pak"
    if staged_pak.is_file():
        dest_pak = app_dir / "vaalauras.pak"
        _retry_fs(lambda: shutil.move(str(staged_pak), str(dest_pak)), "replace vaalauras.pak")
except Exception as err:
    try:
        with open(app_dir / "vaalauras_crash.log", "a", encoding="utf-8") as log:
            log.write(f"\\n[updater] Update aborted to avoid partial install: {err}\\n")
    except OSError:
        pass
    sys.exit(1)

manifest_path = install_root / "install_manifest.json"
try:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
except Exception:
    manifest = {}
manifest["version"] = new_version
if new_assets_sha:
    manifest["assetsSha256"] = new_assets_sha
if new_deps_fp:
    manifest["depsFingerprint"] = new_deps_fp
manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

if sys.platform == "win32":
    try:
        import winreg
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\VaalAuras",
            0,
            winreg.KEY_SET_VALUE,
        ) as key:
            winreg.SetValueEx(key, "DisplayVersion", 0, winreg.REG_SZ, new_version)
    except OSError:
        pass

shutil.rmtree(staging_dir, ignore_errors=True)

if relaunch_exe and pathlib.Path(relaunch_exe).is_file():
    subprocess.Popen(
        [relaunch_exe, "-c", "import va_bars; va_bars.main()"],
        cwd=str(app_dir),
    )
"""


def _safe_extract_code_tar(tar_path: Path, dest_dir: Path) -> int:
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name = Path(member.name).name
            if not (name.startswith("va_") and (name.endswith(".pyd") or name.endswith(".so"))):
                continue
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, open(dest_dir / name, "wb") as out:
                shutil.copyfileobj(src, out)
            extracted += 1
    if extracted == 0:
        raise ValueError("Update archive did not contain any compiled VaalAuras modules.")
    return extracted


def stage_delta_update(
    plan: DeltaUpdatePlan,
    *,
    app_dir: str | Path = APP_DIR,
    on_status: Callable[[str, float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Download and verify ONLY the changed delta files into <InstallDir>/.update-staging."""
    install_root = resolve_install_root(app_dir)
    if install_root is None:
        raise RuntimeError("Delta in-place updates are only supported for installed copies of VaalAuras.")
    if plan.code_asset is None:
        raise RuntimeError("Release is missing compiled code package for this platform.")

    if not is_valid_sha256(plan.code_sha256):
        raise ValueError(f"Refusing to install {plan.code_asset.name} without a valid expected SHA-256.")
    if plan.need_assets_pak and plan.assets_pak_asset is not None and not is_valid_sha256(plan.assets_pak_sha256):
        raise ValueError(f"Refusing to install {PAK_FILENAME} without a valid expected SHA-256.")

    staging = install_root / ".update-staging"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)

    total_expected = max(1, plan.estimated_download_bytes)
    completed_bytes = 0

    def _emit(label: str, dl: int, file_total: int):
        if on_status is None:
            return
        cur = completed_bytes + dl
        pct = min(99.0, cur * 100.0 / max(total_expected, cur, 1))
        if file_total > 0:
            on_status(f"Downloading {label} ({dl / 1_048_576:.1f} / {file_total / 1_048_576:.1f} MB)...", pct)
        else:
            on_status(f"Downloading {label} ({dl / 1_048_576:.1f} MB)...", pct)

    code_tar = staging / plan.code_asset.name
    download_file_verified(
        plan.code_asset.download_url,
        code_tar,
        expected_sha256=plan.code_sha256,
        on_progress=lambda dl, tot: _emit(plan.code_asset.name, dl, tot),
        cancel_event=cancel_event,
    )
    completed_bytes += code_tar.stat().st_size

    if on_status:
        on_status("Extracting compiled VaalAuras update...", 85.0 if plan.need_assets_pak else 95.0)
    _safe_extract_code_tar(code_tar, staging / "code")
    code_tar.unlink(missing_ok=True)

    if plan.need_assets_pak and plan.assets_pak_asset is not None:
        pak_dest = staging / PAK_FILENAME
        download_file_verified(
            plan.assets_pak_asset.download_url,
            pak_dest,
            expected_sha256=plan.assets_pak_sha256,
            on_progress=lambda dl, tot: _emit(PAK_FILENAME, dl, tot),
            cancel_event=cancel_event,
        )

    if on_status:
        on_status("Update verified and ready to apply.", 100.0)
    return staging


def launch_staged_update_and_relaunch(
    plan: DeltaUpdatePlan,
    staging_dir: Path,
    *,
    app_dir: str | Path = APP_DIR,
) -> None:
    """Spawn a detached helper that waits for this process to exit, swaps binaries, and relaunches."""
    install_root = resolve_install_root(app_dir)
    if install_root is None:
        raise RuntimeError("Cannot apply update outside an installed VaalAuras directory.")

    if sys.platform == "win32":
        relaunch_exe = install_root / "venv" / "Scripts" / "pythonw.exe"
        if not relaunch_exe.is_file():
            relaunch_exe = Path(sys.executable)
    else:
        relaunch_exe = install_root / "venv" / "bin" / "python"
        if not relaunch_exe.is_file():
            relaunch_exe = Path(sys.executable)

    b64 = base64.b64encode(_APPLY_HELPER_SCRIPT.encode("utf-8")).decode("ascii")
    cmd = [
        str(relaunch_exe),
        "-c",
        f"import base64; exec(compile(base64.b64decode('{b64}').decode('utf-8'), '<updater>', 'exec'))",
        str(os.getpid()),
        str(install_root),
        str(staging_dir),
        plan.release.version,
        plan.assets_pak_sha256 if plan.need_assets_pak else "",
        plan.deps_fingerprint,
        str(relaunch_exe),
    ]
    kwargs: dict = {"cwd": str(install_root)}
    if sys.platform == "win32":
        kwargs["creationflags"] = (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen(cmd, **kwargs)
