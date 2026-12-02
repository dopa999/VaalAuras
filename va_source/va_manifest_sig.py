"""ECDSA P-256 (SHA-256, RFC 6979) manifest signing and verification using Python stdlib only.

Zero third-party dependencies so verification runs inside the compiled app, build scripts,
and bare Linux python3 installers without changing runtime dependencies, while staying 100%
wire-compatible with .NET 10 `System.Security.Cryptography.ECDsa` (SPKI DER public key +
IEEE P1363 64-byte `r || s` signature over SHA-256).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
from pathlib import Path
import re
import secrets

MANIFEST_SIG_ALG = "ecdsa-p256-sha256"

# Trusted VaalAuras release manifest signing public key (X.509 SPKI DER, NIST P-256, base64).
# Private key is stored strictly outside this repository (~/.vaalauras-signing/manifest-p256.key).
MANIFEST_PUBLIC_KEY_SPKI_B64 = "MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAETQU2OBSWO6bJBfVggg1XwJ4A2wsJBFYarLAr3h7pfNrwWWNwwZLSr3kZIJFicfDB1TkxKveHMtUY5KHklV/GNQ=="

DEFAULT_SIGNING_KEY_PATH = Path.home() / ".vaalauras-signing" / "manifest-p256.key"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# NIST P-256 (secp256r1) domain parameters.
_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
_A = _P - 3
_B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
_GX = 0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296
_GY = 0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5
_G = (_GX, _GY)

# ASN.1 DER prefix for X.509 SubjectPublicKeyInfo wrapping an uncompressed 65-byte P-256 point.
_P256_SPKI_PREFIX = bytes.fromhex("3059301306072a8648ce3d020106082a8648ce3d030107034200")


def is_valid_sha256(value: str | None) -> bool:
    """Return True iff value is a valid 64-character hexadecimal SHA-256 digest."""
    if not isinstance(value, str):
        return False
    return bool(_SHA256_RE.match(value.strip().lower()))


def _is_on_curve(point: tuple[int, int] | None) -> bool:
    if point is None:
        return False
    x, y = point
    if not (0 <= x < _P and 0 <= y < _P):
        return False
    return (y * y - (x * x * x + _A * x + _B)) % _P == 0


def _point_add(p1: tuple[int, int] | None, p2: tuple[int, int] | None) -> tuple[int, int] | None:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % _P == 0:
            return None
        lam = ((3 * x1 * x1 + _A) * pow(2 * y1, -1, _P)) % _P
    else:
        lam = ((y2 - y1) * pow(x2 - x1, -1, _P)) % _P
    x3 = (lam * lam - x1 - x2) % _P
    y3 = (lam * (x1 - x3) - y1) % _P
    return (x3, y3)


def _scalar_mul(k: int, point: tuple[int, int]) -> tuple[int, int] | None:
    if k % _N == 0 or point is None:
        return None
    result: tuple[int, int] | None = None
    addend: tuple[int, int] | None = point
    n = k % _N
    while n:
        if n & 1:
            result = _point_add(result, addend)
        addend = _point_add(addend, addend)
        n >>= 1
    return result


def encode_public_key_spki_b64(point: tuple[int, int]) -> str:
    if not _is_on_curve(point):
        raise ValueError("Public key point is not on NIST P-256.")
    x, y = point
    der = _P256_SPKI_PREFIX + b"\x04" + x.to_bytes(32, "big") + y.to_bytes(32, "big")
    return base64.b64encode(der).decode("ascii")


def decode_public_key_spki_b64(spki_b64: str) -> tuple[int, int]:
    if not isinstance(spki_b64, str) or not spki_b64.strip():
        raise ValueError("Missing manifest signing public key.")
    try:
        der = base64.b64decode(spki_b64.strip(), validate=True)
    except Exception as err:
        raise ValueError(f"Invalid base64 public key: {err}") from err
    if len(der) != 91 or not der.startswith(_P256_SPKI_PREFIX) or der[26] != 0x04:
        raise ValueError("Public key is not an uncompressed NIST P-256 SPKI DER key.")
    x = int.from_bytes(der[27:59], "big")
    y = int.from_bytes(der[59:91], "big")
    point = (x, y)
    if not _is_on_curve(point):
        raise ValueError("Decoded public key point is not on NIST P-256.")
    return point


def generate_keypair() -> tuple[int, str]:
    """Generate a random NIST P-256 signing scalar and its SPKI DER base64 public key."""
    d = 1 + secrets.randbelow(_N - 1)
    pub = _scalar_mul(d, _G)
    if pub is None:
        raise RuntimeError("Failed to derive P-256 public key.")
    return d, encode_public_key_spki_b64(pub)


def canonical_manifest_payload(manifest: dict) -> bytes:
    """Produce the exact cross-language canonical UTF-8 payload signed in update manifests."""
    if not isinstance(manifest, dict):
        raise ValueError("Update manifest must be a JSON object.")

    def _entry(key: str) -> str:
        val = manifest.get(key)
        if not isinstance(val, dict):
            return ""
        fname = str(val.get("file") or "").strip()
        try:
            size = int(val.get("size") or 0)
        except (TypeError, ValueError) as err:
            raise ValueError(f"Invalid size for manifest entry '{key}'.") from err
        sha = str(val.get("sha256") or "").strip().lower()
        return f"{fname}|{size}|{sha}"

    lines = [
        "vaalauras-manifest-v1",
        f"version={str(manifest.get('version') or '').strip()}",
        f"deps_fingerprint={str(manifest.get('deps_fingerprint') or '').strip()}",
        f"python_abi={str(manifest.get('python_abi') or '').strip()}",
        f"assets_pak={_entry('assets_pak')}",
        f"code_win_x64={_entry('code_win_x64')}",
        f"code_linux_x64={_entry('code_linux_x64')}",
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _rfc6979_k(private_scalar: int, h1: bytes) -> int:
    """RFC 6979 Section 3.2 deterministic nonce generation for P-256 / SHA-256."""
    x_octets = private_scalar.to_bytes(32, "big")
    z = int.from_bytes(h1, "big") % _N
    h_octets = z.to_bytes(32, "big")
    v = b"\x01" * 32
    k = b"\x00" * 32
    k = hmac.new(k, v + b"\x00" + x_octets + h_octets, hashlib.sha256).digest()
    v = hmac.new(k, v, hashlib.sha256).digest()
    k = hmac.new(k, v + b"\x01" + x_octets + h_octets, hashlib.sha256).digest()
    v = hmac.new(k, v, hashlib.sha256).digest()
    while True:
        v = hmac.new(k, v, hashlib.sha256).digest()
        cand = int.from_bytes(v, "big")
        if 1 <= cand < _N:
            return cand
        k = hmac.new(k, v + b"\x00", hashlib.sha256).digest()
        v = hmac.new(k, v, hashlib.sha256).digest()


def sign_bytes_p256(payload: bytes, private_scalar: int) -> str:
    """Sign payload with ECDSA P-256 + SHA-256, returning base64 IEEE P1363 64-byte (r || s)."""
    if not (1 <= private_scalar < _N):
        raise ValueError("Invalid P-256 private scalar.")
    h1 = hashlib.sha256(payload).digest()
    z = int.from_bytes(h1, "big")
    k = _rfc6979_k(private_scalar, h1)
    r_point = _scalar_mul(k, _G)
    if r_point is None:
        raise RuntimeError("Degenerate ECDSA nonce.")
    r = r_point[0] % _N
    if r == 0:
        raise RuntimeError("Degenerate ECDSA r == 0.")
    s = (pow(k, -1, _N) * (z + r * private_scalar)) % _N
    if s == 0:
        raise RuntimeError("Degenerate ECDSA s == 0.")
    # Low-S canonical form.
    if s > _N // 2:
        s = _N - s
    sig = r.to_bytes(32, "big") + s.to_bytes(32, "big")
    return base64.b64encode(sig).decode("ascii")


def verify_bytes_p256(
    payload: bytes,
    signature_b64: str,
    public_key_spki_b64: str | None = None,
) -> bool:
    """Verify a base64 IEEE P1363 64-byte ECDSA P-256 SHA-256 signature over payload."""
    if public_key_spki_b64 is None:
        public_key_spki_b64 = MANIFEST_PUBLIC_KEY_SPKI_B64
    if not isinstance(signature_b64, str) or not signature_b64.strip():
        return False
    try:
        pub = decode_public_key_spki_b64(public_key_spki_b64)
        sig = base64.b64decode(signature_b64.strip(), validate=True)
    except Exception:
        return False
    if len(sig) != 64:
        return False
    r = int.from_bytes(sig[:32], "big")
    s = int.from_bytes(sig[32:], "big")
    if not (1 <= r < _N and 1 <= s < _N):
        return False
    z = int.from_bytes(hashlib.sha256(payload).digest(), "big")
    w = pow(s, -1, _N)
    u1 = (z * w) % _N
    u2 = (r * w) % _N
    pt = _point_add(_scalar_mul(u1, _G), _scalar_mul(u2, pub))
    if pt is None:
        return False
    return (pt[0] % _N) == r


def sign_manifest(manifest: dict, private_scalar: int) -> dict:
    """Return a copy of manifest with `signature_alg` and `signature` populated."""
    signed = dict(manifest)
    payload = canonical_manifest_payload(signed)
    signed["signature_alg"] = MANIFEST_SIG_ALG
    signed["signature"] = sign_bytes_p256(payload, private_scalar)
    return signed


def verify_manifest_signature(
    manifest: dict,
    *,
    expected_version: str | None = None,
    public_key_spki_b64: str | None = None,
) -> None:
    """Verify manifest ECDSA P-256 signature and version binding; raise ValueError on any failure."""
    if public_key_spki_b64 is None:
        public_key_spki_b64 = MANIFEST_PUBLIC_KEY_SPKI_B64
    if not isinstance(manifest, dict):
        raise ValueError("Update manifest is missing or malformed.")
    alg = str(manifest.get("signature_alg") or "").strip()
    if alg != MANIFEST_SIG_ALG:
        raise ValueError(f"Unsupported or missing manifest signature algorithm: {alg!r}.")
    sig_b64 = str(manifest.get("signature") or "").strip()
    if not sig_b64:
        raise ValueError("Update manifest is missing its cryptographic signature.")
    payload = canonical_manifest_payload(manifest)
    if not verify_bytes_p256(payload, sig_b64, public_key_spki_b64=public_key_spki_b64):
        raise ValueError("Update manifest signature verification failed.")

    if expected_version is not None:
        got_ver = str(manifest.get("version") or "").strip().lstrip("vV")
        exp_ver = str(expected_version).strip().lstrip("vV")
        if not got_ver or got_ver != exp_ver:
            raise ValueError(
                f"Signed manifest version '{got_ver}' does not match release version '{exp_ver}'."
            )


def load_signing_key(key_path: Path | None = None) -> int:
    """Load the 32-byte hex P-256 private scalar from env or key file outside the repo."""
    raw = os.environ.get("VAALAURAS_SIGNING_KEY", "").strip()
    if not raw:
        env_path = os.environ.get("VAALAURAS_SIGNING_KEY_PATH", "").strip()
        path = key_path or (Path(env_path) if env_path else DEFAULT_SIGNING_KEY_PATH)
        if not path.is_file():
            raise FileNotFoundError(
                f"Manifest signing private key not found at {path}. "
                "Set VAALAURAS_SIGNING_KEY or VAALAURAS_SIGNING_KEY_PATH, or run `python va_manifest_sig.py --init-key`."
            )
        raw = path.read_text(encoding="utf-8").strip()
    raw = raw.removeprefix("0x").removeprefix("0X")
    if len(raw) != 64 or not _SHA256_RE.match(raw.lower()):
        raise ValueError("Signing key must be a 64-character hex NIST P-256 private scalar.")
    scalar = int(raw, 16)
    if not (1 <= scalar < _N):
        raise ValueError("Signing key scalar out of NIST P-256 range.")
    return scalar


def ensure_local_signing_key(key_path: Path = DEFAULT_SIGNING_KEY_PATH) -> tuple[int, str]:
    """Load existing local signing key or create one once outside the git repo."""
    if key_path.is_file():
        d = load_signing_key(key_path)
        pub = _scalar_mul(d, _G)
        assert pub is not None
        return d, encode_public_key_spki_b64(pub)
    d, pub_b64 = generate_keypair()
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(f"{d:064x}\n", encoding="utf-8")
    try:
        os.chmod(key_path, 0o600)
    except OSError:
        pass
    return d, pub_b64


if __name__ == "__main__":
    import sys

    if "--init-key" in sys.argv:
        _, pub = ensure_local_signing_key()
        print(f"Key path: {DEFAULT_SIGNING_KEY_PATH}")
        print(f"Public key (SPKI base64): {pub}")
