"""Build the Linux x86-64 installer with native extensions and signed assets.

Setup supports terminal and desktop dialogs and reuses an existing runtime when possible.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tarfile
import tempfile

from build_native import (
    LINUX_NATIVE_DIR,
    RELEASE_DIR,
    build_all_native_artifacts,
)
from va_config import APP_VERSION
from va_manifest_sig import MANIFEST_PUBLIC_KEY_SPKI_B64
from va_updater import DEPS_FINGERPRINT

ROOT = Path(__file__).resolve().parents[1]
DIST_LINUX_SH = ROOT / "dist" / "VaalAurasSetup-linux-x86_64.sh"
LOGO_PATH = ROOT / "va_assets/va_artwork" / "vaalauras_logo.png"

_PAYLOAD_MARKER = "__VAALAURAS_TAR_GZ_PAYLOAD_BELOW__"

_LINUX_INSTALLER_SCRIPT = r"""#!/usr/bin/env bash
set -euo pipefail

APP_NAME="VaalAuras"
APP_VERSION="__APP_VERSION__"
DEPS_FINGERPRINT="__DEPS_FINGERPRINT__"
MANIFEST_PUBLIC_KEY_SPKI_B64="__MANIFEST_PUBLIC_KEY_SPKI_B64__"
PYTHON_VERSION="3.12"
UV_URL="https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz"
UPDATE_API_URL="${VAALAURAS_UPDATE_URL:-https://vaalauras.com/api/releases/latest}"
PYTORCH_CUDA_INDEX="https://download.pytorch.org/whl/cu128"
PYTORCH_ROCM_INDEX="https://download.pytorch.org/whl/rocm6.2.4"
PYTORCH_CPU_INDEX="https://download.pytorch.org/whl/cpu"

INSTALL_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/VaalAuras"
BACKEND=""
UNATTENDED=0
UPDATE_MODE=0
UNINSTALL_MODE=0
KEEP_SETTINGS=1
NO_SHORTCUTS=0
SKIP_OCR_MODELS=0
USE_GUI=0

usage() {
    cat <<'EOF'
VaalAuras Linux Installer (__APP_VERSION__)

Usage:
  ./VaalAurasSetup-linux-x86_64.sh [options]

Options:
  --install-dir PATH     Installation directory (default: ~/.local/share/VaalAuras)
  --backend MODE         GPU backend: cuda | rocm | cpu (default: auto-detect)
  --unattended           Run non-interactively using detected/specified options
  --update               Fetch latest delta update from vaalauras.com (reuses runtime)
  --uninstall            Uninstall VaalAuras
  --purge-settings       Remove saved settings during uninstall
  --no-shortcuts         Skip ~/.local/bin and .desktop menu entry creation
  --skip-ocr-models      Skip pre-downloading EasyOCR English weights
  --help, -h             Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --install-dir) INSTALL_DIR="$2"; shift 2 ;;
        --install-dir=*) INSTALL_DIR="${1#*=}"; shift ;;
        --backend) BACKEND="$(printf '%s' "$2" | tr '[:upper:]' '[:lower:]')"; shift 2 ;;
        --backend=*) BACKEND="$(printf '%s' "${1#*=}" | tr '[:upper:]' '[:lower:]')"; shift ;;
        --unattended) UNATTENDED=1; shift ;;
        --update) UPDATE_MODE=1; UNATTENDED=1; shift ;;
        --uninstall) UNINSTALL_MODE=1; shift ;;
        --keep-settings) KEEP_SETTINGS=1; shift ;;
        --purge-settings) KEEP_SETTINGS=0; shift ;;
        --no-shortcuts) NO_SHORTCUTS=1; shift ;;
        --skip-ocr-models) SKIP_OCR_MODELS=1; shift ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

# Detect desktop GUI dialog helper when interactive.
if [[ $UNATTENDED -eq 0 && ( -n "${DISPLAY:-}" || -n "${WAYLAND_DISPLAY:-}" ) ]]; then
    if command -v zenity >/dev/null 2>&1; then
        USE_GUI=1
    elif command -v kdialog >/dev/null 2>&1; then
        USE_GUI=2
    fi
fi

log_step() {
    printf '\033[1;33m==>\033[0m %s\n' "$1"
}

log_dl() {
    printf '  \033[0;36m[DOWNLOADING]\033[0m %s\n' "$1"
}

log_skip() {
    printf '  \033[0;32m[REUSED]\033[0m %s\n' "$1"
}

log_info() {
    printf '  %s\n' "$1"
}

die() {
    printf '\033[1;31mERROR:\033[0m %s\n' "$1" >&2
    if [[ $USE_GUI -eq 1 ]]; then
        zenity --error --title="VaalAuras Setup" --text="$1" 2>/dev/null || true
    elif [[ $USE_GUI -eq 2 ]]; then
        kdialog --error "$1" --title "VaalAuras Setup" 2>/dev/null || true
    fi
    exit 1
}

download_file() {
    local url="$1"
    local dest="$2"
    local label="${3:-$(basename "$dest")}"
    log_dl "$label"
    if command -v curl >/dev/null 2>&1; then
        curl -fL --progress-bar --retry 3 -A "VaalAurasSetup/$APP_VERSION" -o "$dest" "$url"
    elif command -v wget >/dev/null 2>&1; then
        wget -q --show-progress -U "VaalAurasSetup/$APP_VERSION" -O "$dest" "$url"
    else
        die "Either curl or wget is required to download runtime components."
    fi
}

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

detect_linux_gpu() {
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        DETECTED_GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
        RECOMMENDED_BACKEND="cuda"
        return
    fi
    if [[ -e /dev/nvidiactl ]]; then
        DETECTED_GPU="NVIDIA GPU"
        RECOMMENDED_BACKEND="cuda"
        return
    fi
    if [[ -e /dev/kfd ]] || (command -v rocminfo >/dev/null 2>&1 && rocminfo >/dev/null 2>&1); then
        DETECTED_GPU="AMD Radeon GPU (ROCm)"
        RECOMMENDED_BACKEND="rocm"
        return
    fi
    if command -v lspci >/dev/null 2>&1; then
        local vga
        vga="$(lspci | grep -iE 'vga|3d|display' | head -n 1 || true)"
        if printf '%s' "$vga" | grep -qi 'nvidia'; then
            DETECTED_GPU="$vga"
            RECOMMENDED_BACKEND="cuda"
            return
        elif printf '%s' "$vga" | grep -qiE 'amd|ati|radeon'; then
            DETECTED_GPU="$vga"
            RECOMMENDED_BACKEND="rocm"
            return
        elif [[ -n "$vga" ]]; then
            DETECTED_GPU="$vga"
            RECOMMENDED_BACKEND="cpu"
            return
        fi
    fi
    DETECTED_GPU="CPU (no supported GPU detected)"
    RECOMMENDED_BACKEND="cpu"
}

SETTINGS_NAME="va_settings.json"
LEGACY_SETTINGS_NAME="poe_bars_settings.json"

find_settings_file() {
    local dir name
    for dir in "$INSTALL_DIR/app" "$INSTALL_DIR"; do
        for name in "$SETTINGS_NAME" "$LEGACY_SETTINGS_NAME"; do
            if [[ -f "$dir/$name" ]]; then
                printf '%s\n' "$dir/$name"
                return 0
            fi
        done
    done
    return 1
}

run_uninstall() {
    log_step "Uninstalling VaalAuras from $INSTALL_DIR"
    local saved="" settings_src
    if [[ $KEEP_SETTINGS -eq 1 ]] && settings_src="$(find_settings_file)"; then
        saved="$(mktemp)"
        cp "$settings_src" "$saved"
    fi
    if [[ $NO_SHORTCUTS -eq 0 ]]; then
        rm -f "$HOME/.local/bin/vaalauras" \
              "${XDG_DATA_HOME:-$HOME/.local/share}/applications/vaalauras.desktop" \
              "${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/256x256/apps/vaalauras.png"
    fi
    rm -rf "$INSTALL_DIR/venv" "$INSTALL_DIR/python" "$INSTALL_DIR/tools" \
           "$INSTALL_DIR/.uv-cache" "$INSTALL_DIR/.app-stage-tmp" "$INSTALL_DIR/.update-staging" \
           "$INSTALL_DIR/app" "$INSTALL_DIR/install_manifest.json" "$INSTALL_DIR/vaalauras.png"
    rm -f "$INSTALL_DIR/LICENSE" "$INSTALL_DIR/THIRD_PARTY_NOTICES"
    if [[ -n "$saved" ]]; then
        mkdir -p "$INSTALL_DIR"
        mv "$saved" "$INSTALL_DIR/$SETTINGS_NAME"
        log_info "Preserved saved settings at $INSTALL_DIR/$SETTINGS_NAME"
    else
        [[ $KEEP_SETTINGS -eq 0 ]] && rm -f "$INSTALL_DIR/$SETTINGS_NAME" "$INSTALL_DIR/$LEGACY_SETTINGS_NAME"
        rmdir "$INSTALL_DIR" 2>/dev/null || true
    fi
    log_step "VaalAuras uninstalled cleanly."
    exit 0
}

if [[ $UNINSTALL_MODE -eq 1 ]]; then
    run_uninstall
fi

if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
    die "VaalAuras Linux installer requires Linux x86_64 (detected $(uname -s) $(uname -m))."
fi

detect_linux_gpu
if [[ -z "$BACKEND" ]]; then
    BACKEND="$RECOMMENDED_BACKEND"
fi

# Interactive configuration when not unattended
if [[ $UNATTENDED -eq 0 ]]; then
    local_existing=""
    if [[ -f "$INSTALL_DIR/app/va_bars.cpython-312-x86_64-linux-gnu.so" ||
          -f "$INSTALL_DIR/app/poe2_bars.cpython-312-x86_64-linux-gnu.so" ||
          -f "$INSTALL_DIR/app/va_bars.py" || -f "$INSTALL_DIR/app/poe2_bars.py" ]]; then
        local_existing="The update will reuse Python, GPU packages, and unchanged assets."
    fi
    if [[ $USE_GUI -eq 1 ]]; then
        chosen="$(zenity --list --radiolist \
            --title="VaalAuras Setup v$APP_VERSION" \
            --text="Detected GPU: $DETECTED_GPU\nInstall folder: $INSTALL_DIR\n$local_existing\n\nSelect GPU Acceleration Engine:" \
            --column="" --column="Engine" --column="Notes" \
            "$([[ "$BACKEND" == "cuda" ]] && echo TRUE || echo FALSE)" "cuda" "NVIDIA RTX/GTX GPUs (Fastest OCR)" \
            "$([[ "$BACKEND" == "rocm" ]] && echo TRUE || echo FALSE)" "rocm" "AMD Radeon GPUs (ROCm)" \
            "$([[ "$BACKEND" == "cpu" ]] && echo TRUE || echo FALSE)" "cpu" "Universal CPU fallback" \
            --width=560 --height=320 2>/dev/null || true)"
        [[ -n "$chosen" ]] || exit 0
        BACKEND="$chosen"
    else
        printf '\n\033[1;33mVaalAuras v%s — Linux x86_64 Setup\033[0m\n' "$APP_VERSION"
        printf 'Detected GPU : %s (recommended: %s)\n' "$DETECTED_GPU" "$RECOMMENDED_BACKEND"
        printf 'Install dir  : %s\n' "$INSTALL_DIR"
        [[ -n "$local_existing" ]] && printf '%s\n' "$local_existing"
        printf 'Press Enter to continue with [%s] or type cuda/rocm/cpu: ' "$BACKEND"
        read -r reply || true
        if [[ -n "${reply:-}" ]]; then
            BACKEND="$(printf '%s' "$reply" | tr '[:upper:]' '[:lower:]')"
        fi
    fi
fi

case "$BACKEND" in
    cuda|rocm|cpu) ;;
    *) die "Unsupported backend '$BACKEND'. Choose cuda, rocm, or cpu." ;;
esac

mkdir -p "$INSTALL_DIR" "$INSTALL_DIR/tools"
APP_DIR="$INSTALL_DIR/app"
TOOLS_DIR="$INSTALL_DIR/tools"
PYTHON_DIR="$INSTALL_DIR/python"
VENV_DIR="$INSTALL_DIR/venv"
UV_CACHE_DIR="$INSTALL_DIR/.uv-cache"
STAGE_DIR="$INSTALL_DIR/.app-stage-tmp"
UV_BIN="$TOOLS_DIR/uv"
VENV_PY="$VENV_DIR/bin/python"

cleanup_stage() {
    rm -rf "$STAGE_DIR" "$UV_CACHE_DIR"
}
trap cleanup_stage EXIT

# Preserve user's saved layouts & settings.
SAVED_SETTINGS=""
if SETTINGS_SRC="$(find_settings_file)"; then
    SAVED_SETTINGS="$(mktemp)"
    cp "$SETTINGS_SRC" "$SAVED_SETTINGS"
fi

EXISTING_PAK_SHA=""
if [[ -f "$APP_DIR/vaalauras.pak" ]]; then
    EXISTING_PAK_SHA="$(sha256_of "$APP_DIR/vaalauras.pak")"
fi

# Extract bundled native binaries (or fetch remote delta)
log_step "[1/5] Preparing compiled VaalAuras native binaries"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"

if [[ $UPDATE_MODE -eq 1 ]]; then
    command -v python3 >/dev/null 2>&1 || die "python3 is required to verify signed remote updates."
    log_dl "Checking $UPDATE_API_URL for latest Linux delta update..."
    download_file "$UPDATE_API_URL" "$STAGE_DIR/release.json" "release metadata"
    REL_FIELDS_OUT="$(python3 - "$STAGE_DIR/release.json" <<'PY'
import json, sys
from urllib.parse import urlparse

def check_url(raw, label):
    u = str(raw or "").strip()
    if not u:
        return ""
    p = urlparse(u)
    if p.scheme == "https" and p.netloc:
        return u
    if p.scheme == "http" and p.hostname in ("127.0.0.1", "localhost", "::1"):
        return u
    print(f"ERROR: Unsafe download URL for {label}: {u}", file=sys.stderr)
    sys.exit(1)

with open(sys.argv[1], encoding="utf-8") as fh:
    d = json.load(fh)
by_name = {
    a.get("name", ""): (a.get("downloadUrl") or a.get("browser_download_url") or "")
    for a in (d.get("assets") or [])
    if isinstance(a, dict)
}
ver = str(d.get("version") or d.get("tag_name") or "").strip().lstrip("vV")
print(ver)
print(check_url(by_name.get("vaalauras-code-linux-x64.tar.gz", ""), "code archive"))
print(check_url(by_name.get("vaalauras-assets.pak", ""), "assets pack"))
print(check_url(by_name.get("vaalauras-update-manifest.json", ""), "update manifest"))
PY
    )" || die "Failed to parse release metadata from $UPDATE_API_URL."
    {
        IFS= read -r REMOTE_VER || true
        IFS= read -r CODE_URL || true
        IFS= read -r PAK_URL || true
        IFS= read -r MANIFEST_URL || true
    } <<< "$REL_FIELDS_OUT"
    rm -f "$STAGE_DIR/release.json"
    [[ -n "$CODE_URL" ]] || die "Latest release does not contain vaalauras-code-linux-x64.tar.gz."
    [[ -n "$MANIFEST_URL" ]] || die "Latest release is missing signed vaalauras-update-manifest.json."
    [[ -n "$REMOTE_VER" ]] && APP_VERSION="$REMOTE_VER"
    download_file "$MANIFEST_URL" "$STAGE_DIR/vaalauras-update-manifest.json" "vaalauras-update-manifest.json"
    VERIFY_OUT="$(python3 - "$STAGE_DIR/vaalauras-update-manifest.json" "$REMOTE_VER" "$MANIFEST_PUBLIC_KEY_SPKI_B64" "$PAK_URL" <<'PY'
import base64, hashlib, json, re, sys
manifest_path, exp_ver, pub_b64, pak_url = sys.argv[1:5]
P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
A = P - 3
B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
G = (0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
     0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5)
PREFIX = bytes.fromhex("3059301306072a8648ce3d020106082a8648ce3d030107034200")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
def on_curve(pt):
    return pt is not None and 0 <= pt[0] < P and 0 <= pt[1] < P and (pt[1]*pt[1] - (pt[0]**3 + A*pt[0] + B)) % P == 0
def padd(p1, p2):
    if p1 is None: return p2
    if p2 is None: return p1
    x1, y1 = p1; x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % P == 0: return None
        lam = ((3 * x1 * x1 + A) * pow(2 * y1, -1, P)) % P
    else:
        lam = ((y2 - y1) * pow(x2 - x1, -1, P)) % P
    x3 = (lam * lam - x1 - x2) % P
    return (x3, (lam * (x1 - x3) - y1) % P)
def smul(k, pt):
    res = None; add = pt; n = k % N
    while n:
        if n & 1: res = padd(res, add)
        add = padd(add, add); n >>= 1
    return res
def fail(msg):
    print(f"ERROR: {msg}", file=sys.stderr); sys.exit(1)
m = json.load(open(manifest_path, encoding="utf-8"))
if m.get("signature_alg") != "ecdsa-p256-sha256":
    fail("Unsupported or missing manifest signature algorithm.")
der = base64.b64decode(pub_b64.strip(), validate=True)
if len(der) != 91 or not der.startswith(PREFIX) or der[26] != 4:
    fail("Invalid embedded signing public key.")
Q = (int.from_bytes(der[27:59], "big"), int.from_bytes(der[59:91], "big"))
if not on_curve(Q): fail("Invalid signing public key point.")
sig = base64.b64decode(str(m.get("signature") or "").strip(), validate=True)
if len(sig) != 64: fail("Invalid manifest signature length.")
r = int.from_bytes(sig[:32], "big"); s = int.from_bytes(sig[32:], "big")
if not (1 <= r < N and 1 <= s < N): fail("Invalid manifest signature scalars.")
def ent(k):
    v = m.get(k)
    if not isinstance(v, dict): return ""
    return f"{str(v.get('file') or '').strip()}|{int(v.get('size') or 0)}|{str(v.get('sha256') or '').strip().lower()}"
payload = ("\n".join([
    "vaalauras-manifest-v1",
    f"version={str(m.get('version') or '').strip()}",
    f"deps_fingerprint={str(m.get('deps_fingerprint') or '').strip()}",
    f"python_abi={str(m.get('python_abi') or '').strip()}",
    f"assets_pak={ent('assets_pak')}",
    f"code_win_x64={ent('code_win_x64')}",
    f"code_linux_x64={ent('code_linux_x64')}",
]) + "\n").encode("utf-8")
z = int.from_bytes(hashlib.sha256(payload).digest(), "big")
w = pow(s, -1, N)
pt = padd(smul((z * w) % N, G), smul((r * w) % N, Q))
if pt is None or (pt[0] % N) != r:
    fail("Manifest cryptographic signature verification failed.")
got_ver = str(m.get("version") or "").strip().lstrip("vV")
if exp_ver and got_ver != exp_ver.strip().lstrip("vV"):
    fail(f"Signed manifest version '{got_ver}' does not match release '{exp_ver}'.")
code_sha = str((m.get("code_linux_x64") or {}).get("sha256") or "").strip().lower()
pak_sha = str((m.get("assets_pak") or {}).get("sha256") or "").strip().lower()
if not SHA_RE.match(code_sha):
    fail("Signed manifest is missing a valid SHA-256 for vaalauras-code-linux-x64.tar.gz.")
if pak_url and not SHA_RE.match(pak_sha):
    fail("Signed manifest is missing a valid SHA-256 for vaalauras-assets.pak.")
deps_fp = str(m.get("deps_fingerprint") or "").strip()
print(code_sha)
print(pak_sha)
print(deps_fp)
PY
    )" || die "Update manifest signature or checksum validation failed."
    {
        IFS= read -r REMOTE_CODE_SHA || true
        IFS= read -r REMOTE_PAK_SHA || true
        IFS= read -r REMOTE_DEPS_FP || true
    } <<< "$VERIFY_OUT"
    [[ -n "$REMOTE_DEPS_FP" ]] && DEPS_FINGERPRINT="$REMOTE_DEPS_FP"
    [[ -n "$REMOTE_CODE_SHA" ]] || die "Update manifest missing expected code archive SHA-256."
    download_file "$CODE_URL" "$STAGE_DIR/code.tar.gz" "vaalauras-code-linux-x64.tar.gz"
    ACTUAL_CODE_SHA="$(sha256_of "$STAGE_DIR/code.tar.gz" | tr '[:upper:]' '[:lower:]')"
    [[ "$ACTUAL_CODE_SHA" == "$REMOTE_CODE_SHA" ]] || die "SHA-256 mismatch for vaalauras-code-linux-x64.tar.gz (expected $REMOTE_CODE_SHA, got $ACTUAL_CODE_SHA)."
    tar -xzf "$STAGE_DIR/code.tar.gz" -C "$STAGE_DIR"
    rm -f "$STAGE_DIR/code.tar.gz"
    if [[ -n "$PAK_URL" && ( -z "$EXISTING_PAK_SHA" || "$EXISTING_PAK_SHA" != "$REMOTE_PAK_SHA" ) ]]; then
        [[ -n "$REMOTE_PAK_SHA" ]] || die "Update manifest missing expected vaalauras-assets.pak SHA-256."
        download_file "$PAK_URL" "$STAGE_DIR/vaalauras.pak" "vaalauras-assets.pak"
        ACTUAL_PAK_SHA="$(sha256_of "$STAGE_DIR/vaalauras.pak" | tr '[:upper:]' '[:lower:]')"
        [[ "$ACTUAL_PAK_SHA" == "$REMOTE_PAK_SHA" ]] || die "SHA-256 mismatch for vaalauras-assets.pak (expected $REMOTE_PAK_SHA, got $ACTUAL_PAK_SHA)."
    else
        log_skip "vaalauras.pak unchanged (skipped 32 MB download)"
    fi
fi

if [[ $UPDATE_MODE -eq 0 ]]; then
    PAYLOAD_LINE="$(awk '/^__VAALAURAS_TAR_GZ_PAYLOAD_BELOW__$/ {print NR + 1; exit 0;}' "$0")"
    [[ -n "$PAYLOAD_LINE" ]] || die "Corrupt installer: embedded payload marker missing."
    tail -n "+$PAYLOAD_LINE" "$0" | tar -xz -C "$STAGE_DIR"
    log_info "Extracted bundled native Linux x86_64 binaries."
fi

MODULE_PREFIX=va
if [[ ! -f "$STAGE_DIR/va_bars.cpython-312-x86_64-linux-gnu.so" ]]; then
    [[ -f "$STAGE_DIR/poe2_bars.cpython-312-x86_64-linux-gnu.so" ]] ||
        die "Staged package is missing the compiled VaalAuras entry module."
    MODULE_PREFIX=poe2
    SETTINGS_NAME="$LEGACY_SETTINGS_NAME"
fi

STAGED_PAK_SHA=""
if [[ -f "$STAGE_DIR/vaalauras.pak" ]]; then
    STAGED_PAK_SHA="$(sha256_of "$STAGE_DIR/vaalauras.pak")"
elif [[ -n "$EXISTING_PAK_SHA" ]]; then
    STAGED_PAK_SHA="$EXISTING_PAK_SHA"
fi

# Check or bootstrap isolated Python 3.12 via uv
log_step "[2/5] Checking portable Python $PYTHON_VERSION runtime"
export UV_PYTHON_INSTALL_DIR="$PYTHON_DIR"
export UV_PYTHON_PREFERENCE="only-managed"
export UV_CACHE_DIR="$UV_CACHE_DIR"
export UV_NO_PROGRESS="1"

REUSE_PYTHON=0
if [[ -x "$VENV_PY" ]] && "$VENV_PY" -c "import sys; assert sys.version_info[:2] == (3, 12)" >/dev/null 2>&1; then
    REUSE_PYTHON=1
    log_skip "Existing isolated Python $PYTHON_VERSION venv is healthy — skipped download."
else
    if [[ ! -x "$UV_BIN" ]]; then
        UV_TMP="$(mktemp)"
        download_file "$UV_URL" "$UV_TMP" "uv runtime manager"
        tar -xzf "$UV_TMP" -C "$TOOLS_DIR" --strip-components=1 --wildcards '*/uv' 2>/dev/null \
            || tar -xzf "$UV_TMP" -C "$TOOLS_DIR"
        rm -f "$UV_TMP"
        if [[ ! -x "$UV_BIN" ]]; then
            FOUND_UV="$(find "$TOOLS_DIR" -maxdepth 3 -name uv -type f | head -n 1)"
            [[ -n "$FOUND_UV" ]] && mv "$FOUND_UV" "$UV_BIN"
        fi
        chmod +x "$UV_BIN"
    fi

    log_dl "Python $PYTHON_VERSION standalone runtime"
    "$UV_BIN" python install "$PYTHON_VERSION"
    log_info "Creating isolated Python $PYTHON_VERSION virtual environment..."
    "$UV_BIN" venv "$VENV_DIR" --python "$PYTHON_VERSION" --clear
fi

# Check or install GPU-matched PyTorch & OCR packages
log_step "[3/5] Checking OCR & ${BACKEND^^} packages"
case "$BACKEND" in
    cuda) TORCH_INDEX="$PYTORCH_CUDA_INDEX" ;;
    rocm) TORCH_INDEX="$PYTORCH_ROCM_INDEX" ;;
    cpu)  TORCH_INDEX="$PYTORCH_CPU_INDEX" ;;
esac

PROBE_OUT="$("$VENV_PY" - "$BACKEND" <<'PY'
import importlib.util, json, sys
backend = sys.argv[1]
torch_ok = False
if importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"):
    try:
        import torch
        has_cuda = getattr(torch.version, "cuda", None) is not None
        has_hip = getattr(torch.version, "hip", None) is not None
        if backend == "cuda":
            torch_ok = has_cuda and not has_hip
        elif backend == "rocm":
            torch_ok = has_hip
        else:
            torch_ok = (not has_cuda) and (not has_hip)
    except Exception:
        torch_ok = False
req = {
    "easyocr": "easyocr",
    "opencv-python-headless": "cv2",
    "pillow": "PIL",
    "numpy": "numpy",
    "scipy": "scipy",
    "scikit-image": "skimage",
    "mss": "mss",
    "pygame-ce": "pygame",
}
missing = [pip for pip, mod in req.items() if importlib.util.find_spec(mod) is None]
print("1" if torch_ok else "0", " ".join(missing))
PY
)"
TORCH_OK="${PROBE_OUT%% *}"
MISSING_PKGS="${PROBE_OUT#* }"
[[ "$PROBE_OUT" == "$TORCH_OK" ]] && MISSING_PKGS=""

ensure_uv() {
    if [[ ! -x "$UV_BIN" ]]; then
        local uv_tmp
        uv_tmp="$(mktemp)"
        download_file "$UV_URL" "$uv_tmp" "uv runtime manager"
        tar -xzf "$uv_tmp" -C "$TOOLS_DIR" --strip-components=1 --wildcards '*/uv' 2>/dev/null || tar -xzf "$uv_tmp" -C "$TOOLS_DIR"
        rm -f "$uv_tmp"
        chmod +x "$UV_BIN"
    fi
}

run_uv_pip() {
    local err_log
    err_log="$(mktemp)"
    if ! "$UV_BIN" pip install -v "$@" 2>&1 | tee "$err_log" \
        | awk '/Downloading |Resolved |Prepared |Installed |^\+ / {print "  " $0; fflush()}'; then
        echo "  uv pip install failed; last 40 lines:" >&2
        tail -n 40 "$err_log" >&2 || true
        rm -f "$err_log"
        die "Package installation failed."
    fi
    rm -f "$err_log"
}

if [[ "$TORCH_OK" == "1" && -z "$MISSING_PKGS" ]]; then
    log_skip "All ${BACKEND^^} PyTorch & OCR packages already installed — skipped download."
else
    ensure_uv
    if [[ "$TORCH_OK" == "1" ]]; then
        log_skip "PyTorch (${BACKEND^^}) already installed — skipping download."
    else
        log_dl "PyTorch & TorchVision (${BACKEND^^}) from $TORCH_INDEX"
        run_uv_pip --python "$VENV_PY" --index-url "$TORCH_INDEX" \
            --reinstall-package torch --reinstall-package torchvision torch torchvision
    fi
    if [[ -n "$MISSING_PKGS" ]]; then
        log_dl "Packages: $MISSING_PKGS"
        # shellcheck disable=SC2086
        run_uv_pip --python "$VENV_PY" --extra-index-url "$TORCH_INDEX" $MISSING_PKGS
    fi
fi

# Check or download EasyOCR English models
log_step "[4/5] Checking EasyOCR English models"
if [[ $SKIP_OCR_MODELS -eq 1 ]]; then
    log_skip "OCR model pre-download skipped per flag."
elif [[ -s "$HOME/.EasyOCR/model/craft_mlt_25k.pth" && -s "$HOME/.EasyOCR/model/english_g2.pth" ]]; then
    log_skip "EasyOCR English models already cached — skipped 98 MB download."
else
    "$VENV_PY" -u - <<'PY'
import os, urllib.request, zipfile
import easyocr, easyocr.utils, easyocr.easyocr as eo

def _dl(url, filename, model_dir, verbose=True):
    print(f"  [DOWNLOADING] EasyOCR model: {filename}", flush=True)
    zip_path = os.path.join(model_dir, "temp.zip")
    last = [-1]
    def hook(blocks, bsize, total):
        dl = blocks * bsize
        if total > 0:
            pct = min(100, int(dl * 100 / total))
            if pct != last[0] and (pct % 10 == 0 or pct == 100):
                last[0] = pct
                print(f"    {filename}: {dl / 1048576:.1f} / {total / 1048576:.1f} MB ({pct}%)", flush=True)
    urllib.request.urlretrieve(url, zip_path, reporthook=hook)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extract(filename, model_dir)
    os.remove(zip_path)

easyocr.utils.download_and_unzip = _dl
eo.download_and_unzip = _dl
easyocr.Reader(["en"], gpu=False, verbose=False)
print("  EasyOCR English models ready.", flush=True)
PY
fi

# Deploy native .so binaries, verify & register launcher
log_step "[5/5] Deploying compiled native binaries & registering launcher"
mkdir -p "$APP_DIR"

KEPT_PAK=""
if [[ -n "$EXISTING_PAK_SHA" && -n "$STAGED_PAK_SHA" && "$EXISTING_PAK_SHA" == "$STAGED_PAK_SHA" && -f "$APP_DIR/vaalauras.pak" ]]; then
    KEPT_PAK="$INSTALL_DIR/.vaalauras.pak.keep"
    mv "$APP_DIR/vaalauras.pak" "$KEPT_PAK"
fi

# Wipe any legacy .py/.pyc/.pyz/stray directories in app/, keeping only settings.
find "$APP_DIR" -mindepth 1 -maxdepth 1 ! -name "$SETTINGS_NAME" -exec rm -rf {} +

cp "$STAGE_DIR"/"${MODULE_PREFIX}_"*.cpython-312-x86_64-linux-gnu.so "$APP_DIR/"
if [[ -n "$KEPT_PAK" && -f "$KEPT_PAK" ]]; then
    mv "$KEPT_PAK" "$APP_DIR/vaalauras.pak"
    log_skip "Reused unchanged vaalauras.pak"
elif [[ -f "$STAGE_DIR/vaalauras.pak" ]]; then
    cp "$STAGE_DIR/vaalauras.pak" "$APP_DIR/vaalauras.pak"
fi
if [[ -f "$STAGE_DIR/vaalauras.png" ]]; then
    cp "$STAGE_DIR/vaalauras.png" "$INSTALL_DIR/vaalauras.png"
fi

if [[ -n "$SAVED_SETTINGS" && -f "$SAVED_SETTINGS" ]]; then
    mv "$SAVED_SETTINGS" "$APP_DIR/$SETTINGS_NAME"
    log_info "Preserved existing settings in $SETTINGS_NAME."
fi

# Verify native .so imports, VAALPAK1 assets, and ZERO .py/.pyc/.pyz files in app/.
"$VENV_PY" - "$APP_DIR" "$MODULE_PREFIX" <<'PY'
import importlib, pathlib, sys
app_dir = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(app_dir))
import tkinter, cv2, PIL, torch, easyocr, mss, pygame
bars = importlib.import_module(sys.argv[2] + "_bars")
assets = importlib.import_module(sys.argv[2] + "_assets")
assert str(getattr(bars, "__file__", "")).endswith(".so"), getattr(bars, "__file__", "")
assert assets.has_packed_assets(), "VAALPAK1 assets failed to load"
bad = [str(p) for p in app_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".py", ".pyc", ".pyo", ".pyz")]
assert not bad, f"Unexpected source/bytecode files in app dir: {bad}"
print("  Verified native ELF .so binaries & VAALPAK1 assets (0 .py/.pyc files).")
PY

FINAL_PAK_SHA="$(sha256_of "$APP_DIR/vaalauras.pak")"
cat > "$INSTALL_DIR/LICENSE" <<'VAALAURAS_LICENSE_EOF'
__LICENSE_TEXT__
VAALAURAS_LICENSE_EOF
cat > "$INSTALL_DIR/THIRD_PARTY_NOTICES" <<'VAALAURAS_NOTICES_EOF'
__THIRD_PARTY_NOTICES_TEXT__
VAALAURAS_NOTICES_EOF

"$VENV_PY" - "$INSTALL_DIR/install_manifest.json" "$APP_VERSION" "$BACKEND" "$DETECTED_GPU" "$PYTHON_VERSION" "$DEPS_FINGERPRINT" "$FINAL_PAK_SHA" <<'PY'
import json, pathlib, sys
out, ver, backend, gpu, pyver, deps_fp, pak_sha = sys.argv[1:8]
pathlib.Path(out).write_text(json.dumps({
    "version": ver,
    "backend": backend,
    "gpu": gpu,
    "python": pyver,
    "nativeCompiled": True,
    "depsFingerprint": deps_fp,
    "assetsSha256": pak_sha,
}, indent=2) + "\n", encoding="utf-8")
PY

if [[ $NO_SHORTCUTS -eq 0 ]]; then
    mkdir -p "$HOME/.local/bin" \
             "${XDG_DATA_HOME:-$HOME/.local/share}/applications" \
             "${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/256x256/apps"
    cat > "$HOME/.local/bin/vaalauras" <<EOF
#!/usr/bin/env bash
cd "$APP_DIR"
exec "$VENV_PY" -c "import ${MODULE_PREFIX}_bars; ${MODULE_PREFIX}_bars.main()" "\$@"
EOF
    chmod +x "$HOME/.local/bin/vaalauras"
    if [[ -f "$INSTALL_DIR/vaalauras.png" ]]; then
        cp "$INSTALL_DIR/vaalauras.png" "${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/256x256/apps/vaalauras.png"
    fi
    cat > "${XDG_DATA_HOME:-$HOME/.local/share}/applications/vaalauras.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=VaalAuras
Comment=Path of Exile 2 Overlay
Exec=$HOME/.local/bin/vaalauras
Icon=vaalauras
Categories=Game;Utility;
Terminal=false
StartupWMClass=VaalAuras
EOF
    log_info "Created launcher ~/.local/bin/vaalauras and desktop menu entry."
fi

log_step "VaalAuras v$APP_VERSION installed cleanly!"
log_info "Run 'vaalauras' (or launch VaalAuras from your applications menu)."
if [[ $USE_GUI -eq 1 ]]; then
    zenity --info --title="VaalAuras Setup" --text="VaalAuras v$APP_VERSION is installed and ready to launch!" 2>/dev/null || true
elif [[ $USE_GUI -eq 2 ]]; then
    kdialog --msgbox "VaalAuras v$APP_VERSION is installed and ready to launch!" --title "VaalAuras Setup" 2>/dev/null || true
fi
exit 0
__VAALAURAS_TAR_GZ_PAYLOAD_BELOW__
"""


def build_linux_installer(
    *,
    native_dir: Path = LINUX_NATIVE_DIR,
    pak_path: Path = RELEASE_DIR / "vaalauras-assets.pak",
    manifest_path: Path = RELEASE_DIR / "vaalauras-update-manifest.json",
    output_path: Path = DIST_LINUX_SH,
    skip_native: bool = False,
) -> Path:
    """Assemble the self-contained single-file Linux x86_64 installer (.sh with embedded tar.gz)."""
    if not skip_native:
        build_all_native_artifacts(targets=("linux",))

    so_files = sorted(native_dir.glob("va_*.cpython-312-x86_64-linux-gnu.so"), key=lambda p: p.name.casefold())
    if not any(p.name == "va_bars.cpython-312-x86_64-linux-gnu.so" for p in so_files):
        raise FileNotFoundError(f"Missing compiled Linux va_bars .so binary in {native_dir}")
    if not pak_path.is_file():
        raise FileNotFoundError(f"Missing VAALPAK1 asset archive: {pak_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing update manifest: {manifest_path}")

    entries: list[tuple[str, Path]] = [(p.name, p) for p in so_files]
    entries.append(("vaalauras.pak", pak_path))
    entries.append(("vaalauras-update-manifest.json", manifest_path))
    if LOGO_PATH.is_file():
        entries.append(("vaalauras.png", LOGO_PATH))

    header = (
        _LINUX_INSTALLER_SCRIPT
        .replace("__APP_VERSION__", APP_VERSION)
        .replace("__DEPS_FINGERPRINT__", DEPS_FINGERPRINT)
        .replace("__MANIFEST_PUBLIC_KEY_SPKI_B64__", MANIFEST_PUBLIC_KEY_SPKI_B64)
        .replace("\r\n", "\n")
        .replace("__LICENSE_TEXT__", (ROOT / "LICENSE").read_text(encoding="utf-8").rstrip("\n"))
        .replace("__THIRD_PARTY_NOTICES_TEXT__", (ROOT / "THIRD_PARTY_NOTICES").read_text(encoding="utf-8").rstrip("\n"))
    )
    if _PAYLOAD_MARKER not in header:
        raise RuntimeError("Linux installer header missing payload marker.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vaalauras_linux_pkg_") as tmp:
        payload_tgz = Path(tmp) / "payload.tar.gz"
        with tarfile.open(payload_tgz, "w:gz", compresslevel=6) as tf:
            for arcname, src in entries:
                if not (
                    arcname in ("vaalauras.pak", "vaalauras-update-manifest.json", "vaalauras.png")
                    or (arcname.startswith("va_") and arcname.endswith(".so") and "/" not in arcname)
                ):
                    raise ValueError(f"Refusing to pack non-whitelisted file into Linux installer: {arcname}")
                tf.add(src, arcname=arcname, recursive=False)

        with open(output_path, "wb") as out:
            out.write(header.encode("utf-8"))
            with open(payload_tgz, "rb") as src_tar:
                while True:
                    chunk = src_tar.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)

    print(
        f"Built single-file Linux x86_64 installer: {output_path} "
        f"({output_path.stat().st_size / 1_048_576:.1f} MB, {len(so_files)} native ELF .so binaries).",
        flush=True,
    )
    return output_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build single-file Linux x86_64 VaalAuras installer.")
    parser.add_argument("--skip-native", action="store_true", help="Reuse existing build/native/linux-x64 binaries.")
    args = parser.parse_args(argv)
    build_linux_installer(skip_native=args.skip_native)


if __name__ == "__main__":
    main()
