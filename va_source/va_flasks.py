"""Read the two native PoE2 flask slots (Life and Mana) and their liquid fill levels."""

import json
from functools import lru_cache
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image

from va_assets import (
    asset_exists,
    asset_join,
    clear_asset_cache,
    open_asset_image,
    read_asset_text,
    resolve_asset_dir,
)
from va_config import APP_DIR, DATA_DIR, FLASK_SLOT_COUNT, REFERENCE_SIZE


FLASK_SCAN_INTERVAL = 0.10
FLASK_SLOT_KINDS = ("life", "mana")

# Native HUD coordinates at 1920x1080. The flask alcove is anchored to the
# bottom-left interface beside the Life globe, so its offsets scale with height.
# Life flask sprite occupies (239, 975, 282, 1062); Mana occupies (288, 975, 331, 1062).
# Add a 4 px margin around the pair so slight scaling/FSR shifts stay aligned.
_NATIVE_BOX = (235, 971, 335, 1066)
_SLOT_W = 43
_SLOT_H = 87
_SLOT_PATCH_X = ((0, 51), (49, 100))
_NOMINAL_OFFSET = (4, 4)

# Empirically calibrated PoE2 vertical liquid bounds in 43x87 sprite space.
# Matches in-game charge fraction linearly to < 1% across visible glass rows.
_FILL_BOTTOM_Y = 81.2
_FILL_TOP_Y = 17.5
_FILL_SPAN = _FILL_BOTTOM_Y - _FILL_TOP_Y

_HORIZ_KERNEL = np.ones((1, 3), dtype=np.uint8)
_CURSOR_KERNEL = np.ones((3, 3), dtype=np.uint8)


class FlaskView(NamedTuple):
    name: str
    fill: float
    usable: bool = True


class _FlaskTemplate(NamedTuple):
    name: str
    kind: str
    mode: str
    bgr: np.ndarray
    gray: np.ndarray
    hw_mask: np.ndarray
    full_mask: np.ndarray
    hw_pixels: int
    row_ref: tuple[tuple[int, np.ndarray, float], ...]
    vis_top: int
    vis_bot: int
    valid_rows: np.ndarray
    row_mask: np.ndarray
    row_inv_scale: np.ndarray


def flask_capture_box(height):
    scale = height / REFERENCE_SIZE[1]
    return tuple(round(edge * scale) for edge in _NATIVE_BOX)


def sample_flasks():
    return (
        FlaskView("Ultimate Life Flask", 0.78, True),
        FlaskView("Ultimate Mana Flask", 0.54, True),
    )


def _liquid_signal(bgr, mode):
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    if mode == "red":
        return np.maximum(0.0, r - np.maximum(g, b))
    if mode == "blue":
        return np.maximum(0.0, b - np.maximum(r, g))
    if mode == "cyan":
        return np.maximum(0.0, 0.55 * b + 0.45 * g - r)
    if mode == "purple":
        return np.maximum(0.0, 0.65 * b + 0.35 * r - g)
    if mode == "amber":
        return np.maximum(0.0, (0.60 * r + 0.40 * g - b) * np.clip((r - 90.0) / 80.0, 0.0, 1.0))
    if mode == "silver":
        return np.maximum(0.0, np.minimum(np.minimum(r, g), b) - 55.0)
    return np.maximum(0.0, np.maximum(r, b) - g)


def _cursor_mask(bgr):
    """Identify bright neutral mouse-cursor pixels hovering over a chromatic flask."""
    min_c = bgr.min(axis=2)
    max_c = bgr.max(axis=2)
    mask = (min_c >= 120) & ((max_c - min_c) <= 45)
    if mask.any():
        return cv2.dilate(mask.astype(np.uint8), _CURSOR_KERNEL).astype(bool)
    return None


def _build_template(name, kind, mode, path):
    with open_asset_image(path) as source:
        rgba = np.asarray(source.convert("RGBA").resize((_SLOT_W, _SLOT_H), Image.Resampling.LANCZOS))
    bgr = np.ascontiguousarray(rgba[:, :, 2::-1])
    alpha = rgba[:, :, 3] > 180

    # Keybind badges ("1" / "2") sit centered across the bottom rim of each flask.
    badge = np.zeros((_SLOT_H, _SLOT_W), dtype=bool)
    badge[78:, 13:31] = True

    sig = _liquid_signal(bgr, mode)
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    xs = np.arange(_SLOT_W)[None, :]

    if mode == "red":
        # Reject warm brown corks and brass frames (where R/G < 1.85).
        liq = alpha & (~badge) & (sig > 45.0) & (r > 1.85 * g + 8.0)
    elif mode == "blue":
        liq = alpha & (~badge) & (sig > 25.0)
    elif mode == "cyan":
        liq = alpha & (~badge) & (sig > 28.0) & (b > r + 20.0)
    elif mode == "purple":
        liq = alpha & (~badge) & (sig > 24.0) & (b > g + 18.0)
    elif mode == "amber":
        liq = alpha & (~badge) & (sig > 55.0) & (r > 145.0) & (xs >= 15) & (xs <= 36)
    elif mode == "silver":
        liq = alpha & (~badge) & (sig > 45.0) & (xs >= 15) & (xs <= 27)
    else:
        liq = alpha & (~badge) & (sig > 30.0)

    # Erode 1 px horizontally away from opaque metallic frames/collars so 4:2:0
    # subsampling or scaling blur along metal borders does not corrupt top rows.
    hardware = alpha & (~liq)
    hw_dilated = cv2.dilate(hardware.astype(np.uint8), _HORIZ_KERNEL).astype(bool)
    interior = liq & (~hw_dilated)
    clean_src = interior if (mode != "cyan" and interior.sum() >= 150) else liq

    row_counts = clean_src.sum(axis=1)
    min_px = 2 if (mode in ("cyan", "silver") or clean_src.sum() < 250) else 3
    valid_rows = np.where(row_counts >= min_px)[0]
    if len(valid_rows) > 4:
        runs = np.split(valid_rows, np.where(np.diff(valid_rows) > 4)[0] + 1)
        main_run = max(runs, key=lambda arr: row_counts[arr].sum())
        kept = [
            run for run in runs
            if run is main_run or (run[-1] >= main_run[0] - 8 and row_counts[run].sum() >= 12)
        ]
        valid_rows = np.concatenate(kept)

    row_ref = tuple(
        (int(ry), np.ascontiguousarray(clean_src[ry]), float(sig[ry, clean_src[ry]].mean()))
        for ry in valid_rows
    )
    hw_mask = np.ascontiguousarray((alpha & (~badge) & (~liq)).astype(np.uint8))
    full_mask = np.ascontiguousarray((alpha & (~badge)).astype(np.uint8))
    gray = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    vis_top = int(valid_rows[0]) if len(valid_rows) else 18
    vis_bot = int(valid_rows[-1]) if len(valid_rows) else 80

    valid_rows_arr = np.asarray([r[0] for r in row_ref], dtype=np.intp)
    row_mask = (
        np.ascontiguousarray(clean_src[valid_rows_arr])
        if valid_rows_arr.size
        else np.empty((0, _SLOT_W), dtype=bool)
    )
    row_inv_scale = np.asarray(
        [1.0 / max(10.0, r[2] * 0.80) for r in row_ref], dtype=np.float32
    )

    return _FlaskTemplate(
        name=name, kind=kind, mode=mode, bgr=bgr, gray=gray,
        hw_mask=hw_mask, full_mask=full_mask, hw_pixels=int(hw_mask.sum()),
        row_ref=row_ref, vis_top=vis_top, vis_bot=vis_bot,
        valid_rows=valid_rows_arr, row_mask=row_mask, row_inv_scale=row_inv_scale,
    )


@lru_cache(maxsize=1)
def _flask_catalog():
    root = resolve_asset_dir("va_assets/va_flasks", APP_DIR, DATA_DIR)
    manifest = asset_join(root, "flasks.json")
    if not asset_exists(manifest):
        return {"life": (), "mana": ()}
    entries = json.loads(read_asset_text(manifest, encoding="utf-8"))
    grouped = {"life": [], "mana": []}
    for entry in entries:
        kind = entry["kind"]
        if kind in grouped:
            grouped[kind].append(_build_template(entry["name"], kind, entry["mode"], asset_join(root, entry["icon"])))
    clear_asset_cache()
    return {kind: tuple(items) for kind, items in grouped.items()}


def _fit_step_fill(rows):
    """Fit a maximum-likelihood 1D vertical step function (empty above, filled below)."""
    if not rows:
        return 0.0
    n = len(rows)
    ratios = np.fromiter((row[1] for row in rows), dtype=np.float32, count=n)
    weights = np.fromiter((row[2] for row in rows), dtype=np.float32, count=n)

    err0 = weights * (ratios * ratios)
    err1 = weights * ((1.0 - ratios) ** 2)
    prefix0 = np.empty(n + 1, dtype=np.float32)
    prefix0[0] = 0.0
    np.cumsum(err0, out=prefix0[1:])
    suffix1 = np.empty(n + 1, dtype=np.float32)
    suffix1[n] = 0.0
    np.cumsum(err1[::-1], out=suffix1[:-1])
    suffix1[:-1] = suffix1[:-1][::-1]
    best_k = int(np.argmin(prefix0 + suffix1))

    if best_k == n:
        tail = min(3, n)
        bot_r = float(np.average(ratios[-tail:], weights=weights[-tail:]))
        if bot_r < 0.22:
            return 0.0
        sub_ry = rows[-1][0] + (1.0 - bot_r) * 3.0
        return float(np.clip((_FILL_BOTTOM_Y - sub_ry) / _FILL_SPAN, 0.0, 1.0))

    if best_k == 0 or (best_k == 1 and n >= 3 and weights[0] <= 4.0 and ratios[0] >= 0.28 and ratios[1] >= 0.85):
        if best_k == 1 or ratios[0] >= 0.45:
            return 1.0
        sub_ry = rows[0][0] + (1.0 - ratios[0])
        return float(np.clip((_FILL_BOTTOM_Y - sub_ry) / _FILL_SPAN, 0.0, 1.0))

    r0, p0, _ = rows[best_k - 1]
    r1, p1, _ = rows[best_k]
    t = float(np.clip((0.5 - p0) / (p1 - p0), 0.0, 1.0)) if p1 > p0 + 0.05 else 0.5
    sub_ry = r0 + t * (r1 - r0)
    return float(np.clip((_FILL_BOTTOM_Y - sub_ry) / _FILL_SPAN, 0.0, 1.0))


def _measure_template_fill(aligned_bgr, template):
    valid_rows = template.valid_rows
    if valid_rows.size == 0:
        return 0.0
    mode = template.mode
    sig = _liquid_signal(aligned_bgr, mode)
    cursor = _cursor_mask(aligned_bgr) if mode != "silver" else None
    mask = template.row_mask & (~cursor[valid_rows]) if cursor is not None else template.row_mask
    counts = mask.sum(axis=1)
    keep = counts >= 2
    if not keep.any():
        return 0.0
    kept_rows = valid_rows[keep]
    kept_mask = mask[keep]
    kept_counts = counts[keep].astype(np.float32)
    live_means = (sig[kept_rows] * kept_mask).sum(axis=1, dtype=np.float32) / kept_counts
    ratios = np.clip(live_means * template.row_inv_scale[keep], 0.0, 1.0)
    if mode != "silver":
        ratios = np.where(live_means < 12.0, 0.0, ratios)
    rows = list(zip(kept_rows.tolist(), ratios.tolist(), kept_counts.tolist()))
    return _fit_step_fill(rows)


def _measure_generic_fallback(slot_bgr, kind):
    """Fallback chromatic fill detector for unrecognized/future PoE2 flask models."""
    modes = ("red", "amber") if kind == "life" else ("blue", "cyan", "purple")
    cursor = _cursor_mask(slot_bgr)
    badge = np.zeros((_SLOT_H, _SLOT_W), dtype=bool)
    badge[78:, 13:31] = True
    body = np.zeros((_SLOT_H, _SLOT_W), dtype=bool)
    body[16:80, 6:37] = True
    body &= ~badge
    if cursor is not None:
        body &= ~cursor

    best_mode = None
    best_sig = None
    best_count = 0
    for mode in modes:
        sig = _liquid_signal(slot_bgr, mode)
        floor = 32.0 if mode == "red" else 22.0
        count = int(np.count_nonzero((sig >= floor) & body))
        if count > best_count:
            best_count = count
            best_mode = mode
            best_sig = sig

    if best_mode is None or best_count < 45:
        return None

    ref_peak = float(np.percentile(best_sig[body & (best_sig >= 20.0)], 80))
    rows = []
    for ry in range(18, 79):
        valid = body[ry]
        if not valid.any():
            continue
        # Sample the stronger half of the bottle interior so side margins don't dilute thin flasks.
        row_vals = best_sig[ry, valid]
        top_k = max(3, len(row_vals) // 3)
        strength = float(np.partition(row_vals, -top_k)[-top_k:].mean())
        ratio = 0.0 if strength < 14.0 else float(np.clip(strength / max(18.0, ref_peak * 0.72), 0.0, 1.0))
        rows.append((ry, ratio, 1.0))
    fill = _fit_step_fill(rows)
    label = "Life Flask" if kind == "life" else "Mana Flask"
    return FlaskView(label, round(fill, 2), fill > 0.0)


def _hardware_intact(crop, template):
    """Return False when a tooltip or popup box covers the flask's metal frame/cap."""
    if template.hw_pixels < 180:
        return True
    mask = template.hw_mask > 0
    live = crop[mask].astype(np.float32)
    ref = template.bgr[mask].astype(np.float32)
    # Exclude bright mouse-cursor pixels from the hardware visibility check.
    cursor = (live.min(axis=1) >= 120.0) & ((live.max(axis=1) - live.min(axis=1)) <= 45.0)
    if cursor.any():
        keep = ~cursor
        if int(keep.sum()) < 80:
            return True
        live, ref = live[keep], ref[keep]
    # A dark tooltip overlay lowers both brightness and correlation on the cap/collar.
    live_norm = float(np.linalg.norm(live))
    ref_norm = float(np.linalg.norm(ref))
    if live_norm < ref_norm * 0.48 or ref_norm <= 1.0:
        return False
    cosine = float(np.sum(live * ref)) / (live_norm * ref_norm)
    return cosine >= 0.84


def _has_slot_structure(slot_patch):
    """Reject empty dark stone alcoves before template matching."""
    interior = slot_patch[8:82, 8:43]
    gray = cv2.cvtColor(interior, cv2.COLOR_BGR2GRAY)
    p10, p95 = np.percentile(gray, (10, 95))
    return (p95 - p10) >= 26.0


def _identify_flask(slot_patch, kind):
    """Identify the equipped flask model and its sub-box alignment offset."""
    if not _has_slot_structure(slot_patch):
        return None, _NOMINAL_OFFSET
    gray = cv2.cvtColor(slot_patch, cv2.COLOR_BGR2GRAY)
    best = None
    for template in _flask_catalog()[kind]:
        if template.hw_pixels >= 180:
            res_hw = cv2.matchTemplate(slot_patch, template.bgr, cv2.TM_CCORR_NORMED, mask=template.hw_mask)
            res_hw[~np.isfinite(res_hw)] = 0.0
            _, sc_hw, _, loc_hw = cv2.minMaxLoc(res_hw)
        else:
            sc_hw, loc_hw = 0.0, _NOMINAL_OFFSET
        res_g = cv2.matchTemplate(gray, template.gray, cv2.TM_CCOEFF_NORMED, mask=template.full_mask)
        res_g[~np.isfinite(res_g)] = 0.0
        _, sc_g, _, loc_g = cv2.minMaxLoc(res_g)
        score = 0.65 * sc_hw + 0.35 * max(0.0, sc_g)
        loc = loc_hw if template.hw_pixels >= 250 else loc_g
        if best is None or score > best[0]:
            best = (score, sc_g, loc, template)
    if best is None:
        return None, _NOMINAL_OFFSET
    score, sc_g, loc, template = best
    # Zero-mean grayscale correlation (sc_g) guards against flat uniform regions
    # where TM_CCORR_NORMED alone can stay high.
    if score >= 0.72 and sc_g >= 0.32:
        return template, loc
    return None, _NOMINAL_OFFSET


class FlaskDetector:
    """Identify equipped Life/Mana flasks once per swap and track fill at low CPU cost."""

    def __init__(self):
        self.clear()

    def clear(self):
        self._hw_signatures = [None] * FLASK_SLOT_COUNT
        self._templates = [None] * FLASK_SLOT_COUNT
        self._offsets = [_NOMINAL_OFFSET] * FLASK_SLOT_COUNT
        self._miss_counts = [0] * FLASK_SLOT_COUNT
        self._views = [None] * FLASK_SLOT_COUNT
        self._last_bgr = None

    def detect(self, frame):
        width, height = _NATIVE_BOX[2] - _NATIVE_BOX[0], _NATIVE_BOX[3] - _NATIVE_BOX[1]
        bgr = frame[:, :, :3]
        if bgr.shape[:2] != (height, width):
            bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)
        if self._last_bgr is not None and not any(self._miss_counts) and np.array_equal(bgr, self._last_bgr):
            return tuple(self._views)

        for slot, kind in enumerate(FLASK_SLOT_KINDS):
            x0, x1 = _SLOT_PATCH_X[slot]
            patch = bgr[:, x0:x1]
            cursor = _cursor_mask(patch[4:4 + _SLOT_H, 4:4 + _SLOT_W])
            cursor_fraction = float(cursor.mean()) if cursor is not None else 0.0

            # Upper-cap/collar thumbnail changes when the player swaps or unequips a flask.
            hw_sig = cv2.resize(patch[6:38, 6:45], (14, 10), interpolation=cv2.INTER_AREA)
            previous_sig = self._hw_signatures[slot]
            template = self._templates[slot]
            sig_changed = previous_sig is None or cv2.absdiff(hw_sig, previous_sig).mean() >= 6.0

            if (template is None and sig_changed) or (sig_changed and cursor_fraction < 0.05):
                matched, offset = _identify_flask(patch, kind)
                if matched is not None:
                    self._templates[slot] = matched
                    self._offsets[slot] = offset
                    self._hw_signatures[slot] = hw_sig
                    self._miss_counts[slot] = 0
                    template = matched
                elif template is not None:
                    # Wait for two clean consecutive misses before unequipping to ignore transient VFX.
                    self._miss_counts[slot] += 1
                    if self._miss_counts[slot] >= 2:
                        self._templates[slot] = None
                        self._hw_signatures[slot] = None
                        template = None
                else:
                    self._hw_signatures[slot] = hw_sig

            if template is not None:
                ox, oy = self._offsets[slot]
                crop = patch[oy:oy + _SLOT_H, ox:ox + _SLOT_W]
                if self._views[slot] is not None and not _hardware_intact(crop, template):
                    # Hold the last reading while an item tooltip or popup covers the flask.
                    continue
                fill = round(_measure_template_fill(crop, template), 2)
                self._views[slot] = FlaskView(template.name, fill, fill > 0.0)
            else:
                ox, oy = _NOMINAL_OFFSET
                crop = patch[oy:oy + _SLOT_H, ox:ox + _SLOT_W]
                self._views[slot] = _measure_generic_fallback(crop, kind)

        self._last_bgr = bgr.copy()
        return tuple(self._views)
