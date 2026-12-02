"""Skill icon identification, native skill-row detection, and cooldown tracking."""

import math
import os
from pathlib import Path
import re
import sys
import time
from collections import deque
from functools import lru_cache
from itertools import accumulate
from statistics import median
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image

from va_assets import (
    asset_join,
    clear_asset_cache,
    is_asset_uri,
    list_packed_dir,
    open_asset_image,
    read_asset_text,
)
from va_capture_backend import _clamp_box, scaled_box
from va_config import (
    CD_BRIGHTNESS_CAP,
    CD_FALLBACK_THRESHOLD,
    CD_GLOW_SECONDS,
    CD_MIN_READY_BRIGHTNESS,
    CD_SAMPLE_RADII,
    CD_SCAN_SECTORS,
    REFERENCE_SIZE,
    SKILL_REGION_ROWS,
)
from va_resources import _channel_bounds
from va_watchdog import STALL_SECONDS


class _DynamicCooldown(NamedTuple):
    started_at: float
    remaining: float
    rate: float

    def remaining_at(self, now):
        return max(0.0, self.remaining - max(0.0, now - self.started_at) * self.rate)


class _SkillCooldownState(NamedTuple):
    fraction: float = 0.0
    glow_until: float = 0.0
    timer_end: float = 0.0
    swipe_until: float = 0.0
    swipe_duration: float = 0.0
    dynamic_timer: _DynamicCooldown | None = None
    dynamic_swipe: _DynamicCooldown | None = None
    swipe_limit: float = 1 / CD_SCAN_SECTORS

    def swipe_fraction_at(self, now):
        swipe = self.dynamic_swipe
        if swipe is None:
            return self.fraction
        return min(self.fraction, max(swipe.remaining - self.swipe_limit, swipe.remaining_at(now)))


def _skill_row_bounds(boxes):
    return (min(box[0] for box in boxes), min(box[1] for box in boxes),
            max(box[2] for box in boxes), max(box[3] for box in boxes))


def _resize_skill_row(boxes, right, bottom, screen_size):
    left, top, _, old_bottom = _skill_row_bounds(boxes)
    count = len(boxes)
    available_width, available_height = screen_size[0] - left, screen_size[1] - top
    height = min(available_height, max(20, bottom - top))
    mean_width = sum(x1 - x0 for x0, _, x1, _ in boxes) / count
    slot_width = min(available_width / count, mean_width * height / max(1, old_bottom - top))
    row_width = min(available_width, max(count * slot_width, right - left))
    pitch = (row_width - slot_width) / (count - 1) if count > 1 else 0
    return [(left + i * pitch, top, left + i * pitch + slot_width, top + height) for i in range(count)]


def _skill_artwork_roi(box):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    left, right = x0 + max(2, w // 10), min(x1, x0 + max(4, w // 2))
    top, bottom = y0 + max(2, h // 8), min(y1, y0 + max(4, (h * 3) // 4))
    if bottom <= top or right <= left:
        return box
    return left, top, right, bottom


def _skill_artwork_values(icon):
    height, width = icon.shape[:2]
    left, top, right, bottom = _skill_artwork_roi((0, 0, width, height))
    return icon[top:bottom, left:right, :3].max(axis=2)


def _skill_name_key(name):
    return " ".join(name.replace("_", " ").split()).casefold()


# Built-in requirements from the game's skill descriptions (PoE2DB Glory).
_GLORY_SKILLS = frozenset({
    "ancestral cry", "apocalypse", "archon of chayula", "defiance banner",
    "dread banner", "hammer of the gods", "skyfall", "spear of solaris",
    "starborn onslaught", "walking calamity", "war banner",
})


def _skill_artwork_brightness(icon):
    height, width = icon.shape[:2]
    if min(height, width) < 12:
        return None
    x, y = round(width * 0.23), round(height * 0.23)
    inner = icon[y:height - y, x:width - x, :3]
    flat = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY).ravel()
    n = flat.size
    if n == 0:
        return None
    pos = 0.85 * (n - 1)
    lo = int(pos)
    hi = min(n - 1, lo + 1)
    if lo == hi:
        return float(np.partition(flat, lo)[lo])
    part = np.partition(flat, (lo, hi))
    frac = pos - lo
    return float(part[lo]) * (1.0 - frac) + float(part[hi]) * frac


@lru_cache(maxsize=32)
def _skill_ready_brightness(path):
    if path is None:
        return None
    try:
        with open_asset_image(path) as source:
            return _skill_artwork_brightness(np.asarray(source.convert("RGB"))[:, :, ::-1])
    except (OSError, ValueError):
        return None


def _skill_glory_dimmed(icon, ready_brightness):
    brightness = _skill_artwork_brightness(icon)
    if brightness is None or not ready_brightness:
        return None
    return brightness < ready_brightness * 0.78


def _glory_became_full(percent, previous_percent):
    return percent == 100 and previous_percent is not None and previous_percent < 100


def _glory_ready_glow(percent, previous_percent, previous_state, now):
    if percent != 100:
        return None
    if _glory_became_full(percent, previous_percent):
        return _SkillCooldownState(glow_until=now + CD_GLOW_SECONDS)
    if previous_state is not None and previous_state.glow_until > now:
        return previous_state
    return None


def _skill_glory_box(box, width, height):
    """Expand a skill slot box enough to guarantee the outer 1px Glory border fits inside."""
    x0, y0, x1, y1 = box
    edge = max(1, min(x1 - x0, y1 - y0))
    pad = max(8, round(edge * 0.25))
    return _clamp_box((x0 - pad, y0 - pad, x1 + pad, y1 + pad), width, height)


def _glory_bright_yellow(bgr, *, small=False):
    """Match the pale bright-yellow Glory border color set (RGB ~204,194,120).

    Tolerates slight H.264/subpixel chroma bleed next to a bright blue skill border
    while rejecting blue borders, white/gray highlights, dark grooves, bronze bevels,
    and warm orange/red skill artwork.
    """
    b = bgr[..., 0].astype(np.int16)
    g = bgr[..., 1].astype(np.int16)
    r = bgr[..., 2].astype(np.int16)
    r_lo, g_lo = (115, 122) if small else (140, 150)
    return (
        (r >= r_lo) & (g >= g_lo) & (b <= 208)
        & ((g - b >= 14) | ((r - b >= 18) & (g - b >= 8)))
        & (r - b >= -22)
        & (r - g <= 28)
        & (g - r <= 62)
    )


def _glory_dim_yellow(bgr, *, small=False):
    """Match dimmed Glory border yellow pixels (e.g. uncastable/weapon-swapped slot) while rejecting bronze bezels."""
    b = bgr[..., 0].astype(np.int16)
    g = bgr[..., 1].astype(np.int16)
    r = bgr[..., 2].astype(np.int16)
    return (
        (r >= (78 if small else 86)) & (g >= (88 if small else 96)) & (b <= 136)
        & (np.maximum(r - b, g - b) >= 8)
        & (g - b >= 4)
        & (r - b >= -20)
        & (r - g <= 18)
        & (g - r <= 42)
    )


def _glory_track_lit(pix_bgr, out_bgr, in_bgr, *, small=False):
    """Classify pixels on the locked 1px Glory border track as lit yellow or unlit."""
    b = pix_bgr[:, 0].astype(np.int16)
    g = pix_bgr[:, 1].astype(np.int16)
    r = pix_bgr[:, 2].astype(np.int16)
    og = out_bgr[:, 1].astype(np.int16)
    or_ = out_bgr[:, 2].astype(np.int16)
    ig = in_bgr[:, 1].astype(np.int16)

    r_lo, g_lo = (98, 104) if small else (118, 126)
    bright = (
        (r >= r_lo) & (g >= g_lo) & (b <= 212)
        & (np.maximum(r - b, g - b) >= 8)
        & ((g - b >= 2) | (r - b >= 9))
        & (r - b >= -24)
        & (r - g <= 36)
        & (g - r <= 64)
        & ((g >= (135 if small else 158)) | (g - og >= 18))
        & ~((b >= 205) & (g - b < 16) & (r - b < 22))
    )
    if small:
        # Downscaled 720p borders (~0.67px effective width) blend slightly darker with adjacent seams
        # at rounded corners while retaining strong yellow hue (G - B >= 14, R - B >= 14).
        bright = bright | (
            (r >= 82) & (g >= 86) & (b <= 120)
            & (g - b >= 14) & (r - b >= 14)
            & (r - g <= 28) & (g - r <= 44)
            & (g - og >= 18)
        )
    # On blue-bordered skills, H.264/subpixel chroma bleed can pull B up near G/R on the 1px
    # yellow border (especially near corners/tips) while the dark outer groove stays <= 75 and
    # pure blue borders remain far lower in R (b - r >= 45).
    bleed = (
        (r >= (98 if small else 112)) & (g >= (102 if small else 110)) & (b <= 212)
        & (b - g <= 8)
        & (b - r <= 36)
        & (r - g <= 30)
        & (g - r <= 56)
        & (og <= 75)
        & (g - og >= (42 if small else 58))
        & (r - or_ >= (30 if small else 45))
        & ~((b >= 200) & (g - b < 14) & (r - b < 18))
    )
    # When a Glory skill is uncastable (e.g. insufficient mana / weapon swap) while holding Glory,
    # the entire slot including its yellow border dims together over the dark seams.
    dim = (
        (r >= (56 if small else 76)) & (g >= (62 if small else 86)) & (b <= 136)
        & (np.maximum(r - b, g - b) >= (6 if small else 8))
        & (g - b >= (1 if small else 3))
        & (r - b >= -22)
        & (r - g <= 22)
        & (g - r <= 42)
        & (og <= (75 if small else 60))
        & (g - og >= (18 if small else 28))
        & (g - ig >= (10 if small else 18))
    )
    return bright | bleed | dim


def _build_glory_perimeter(x0, y0, x1, y1):
    """Build clockwise rounded-corner Glory border samples starting at 12 o'clock."""
    side = max(1, min(x1 - x0, y1 - y0))
    rad = max(1, round(side * 0.065))
    out_step = 1 if side < 48 else max(2, round(side / 41.0))
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    mid_x = int(math.ceil(cx))

    pts = []
    # (x, y, out_dx, out_dy, in_dx, in_dy, is_corner)
    for x in range(mid_x, x1 - rad + 1):
        pts.append((x, y0, 0, -1, 0, 1, 0))
    for k in range(1, rad):
        pts.append((x1 - rad + k, y0 + k, 1, -1, -1, 1, 1))
    for y in range(y0 + rad, y1 - rad + 1):
        pts.append((x1, y, 1, 0, -1, 0, 0))
    for k in range(1, rad):
        pts.append((x1 - k, y1 - rad + k, 1, 1, -1, -1, 1))
    for x in range(x1 - rad, x0 + rad - 1, -1):
        pts.append((x, y1, 0, 1, 0, -1, 0))
    for k in range(1, rad):
        pts.append((x0 + rad - k, y1 - k, -1, 1, 1, -1, 1))
    for y in range(y1 - rad, y0 + rad - 1, -1):
        pts.append((x0, y, -1, 0, 1, 0, 0))
    for k in range(1, rad):
        pts.append((x0 + k, y0 + rad - k, -1, -1, 1, 1, 1))
    for x in range(x0 + rad, mid_x):
        pts.append((x, y0, 0, -1, 0, 1, 0))

    arr = np.asarray(pts, dtype=np.int32)
    xs, ys = arr[:, 0], arr[:, 1]
    oxs, oys = xs + arr[:, 2] * out_step, ys + arr[:, 3] * out_step
    ixs, iys = xs + arr[:, 4] * out_step, ys + arr[:, 5] * out_step
    if side >= 48:
        # At 1440p / 4K the yellow border spans ~2px; also sample 1px inward along the track.
        mxs = xs + arr[:, 4]
        mys = ys + arr[:, 5]
    else:
        # At 720p / 1080p keep straight edges strictly 1px-thin, while catching curved bevel pixels at corners.
        corner = arr[:, 6] != 0
        mxs = np.where(corner, xs + arr[:, 4], xs)
        mys = np.where(corner, ys + arr[:, 5], ys)
    angs = (np.degrees(np.arctan2(xs - cx, -(ys - cy))) % 360.0) / 360.0 * 100.0
    if len(angs) and angs[0] > 50.0:
        angs[0] = 0.0
    return xs, ys, oxs, oys, ixs, iys, mxs, mys, angs


def _glory_groove_samples(crop, xs, ys, oxs, oys, ixs, iys, side):
    """Sample outer and inner dark seams cleanly across 1px (720p/1080p) and 2px (1440p/4K) borders."""
    out_pix = crop[oys, oxs, :3]
    in_pix = crop[iys, ixs, :3]
    if side >= 48:
        # At 1440p/4K (out_step >= 2), the dark groove can sit at either 1px or 2px from the border
        # depending on subpixel alignment; taking the min hits the dark seam without hitting the bezel.
        h, w = crop.shape[:2]
        ox1 = np.clip(xs + np.sign(oxs - xs), 0, w - 1)
        oy1 = np.clip(ys + np.sign(oys - ys), 0, h - 1)
        ix1 = np.clip(xs + np.sign(ixs - xs), 0, w - 1)
        iy1 = np.clip(ys + np.sign(iys - ys), 0, h - 1)
        out_pix = np.minimum(out_pix, crop[oy1, ox1, :3])
        in_pix = np.minimum(in_pix, crop[iy1, ix1, :3])
    return out_pix, in_pix


def _top_edge_peaks(proj, offset, thresh, min_sep=3, limit=2):
    """Return up to `limit` separated local-max indices above `thresh` sorted by strength."""
    if proj.size == 0:
        return []
    order = np.argsort(proj)[::-1]
    peaks = []
    for idx in order:
        val = int(proj[idx])
        if val < thresh:
            break
        pos = offset + int(idx)
        if all(abs(pos - prev) >= min_sep for prev in peaks):
            peaks.append(pos)
            if len(peaks) >= limit:
                break
    return peaks


def _detect_glory_yellow_edges(crop, nom_box, *, expected_side=None):
    """Locate candidate yellow Glory border edges (up to 2 peaks/side) via outer-ridge projections."""
    h, w = crop.shape[:2]
    nx0, ny0, nx1, ny1 = nom_box
    nom_s = max(12, round(((nx1 - nx0) + (ny1 - ny0)) / 2.0))
    ref_s = max(12, round(expected_side)) if expected_side else nom_s
    step = 1 if ref_s < 48 else max(2, round(ref_s / 41.0))
    margin = max(6, round(max(nom_s, ref_s) * 0.35))
    yt0, yt1 = max(step + 1, ny0 - margin), min(h - max(12, ref_s // 2), ny0 + margin)
    yb0, yb1 = max(max(12, ref_s // 2), ny1 - margin), min(h - step - 2, ny1 + margin)
    xl0, xl1 = max(step + 1, nx0 - margin), min(w - max(12, ref_s // 2), nx0 + margin)
    xr0, xr1 = max(max(12, ref_s // 2), nx1 - margin), min(w - step - 2, nx1 + margin)

    sx0, sx1 = max(0, xl0), min(w, xr1 + 1)
    sy0, sy1 = max(0, yt0), min(h, yb1 + 1)

    small = ref_s < 34
    g = crop[:, :, 1].astype(np.int16)
    min_edge = max(5, round(ref_s * 0.20))
    min_top = max(3, round(ref_s * 0.08))
    min_sep = max(2, step + 1)

    def project_edges(ym, ridge, max_out_g=255):
        in_drop = 10 if small else 15
        if yt1 >= yt0:
            g_t = g[yt0:yt1 + 1, sx0:sx1]
            out_t = g[yt0 - step:yt1 + 1 - step, sx0:sx1]
            in_t = g[yt0 + step:yt1 + 1 + step, sx0:sx1]
            if step >= 2:
                out_t = np.minimum(out_t, g[yt0 - 1:yt1, sx0:sx1])
                in_t = np.minimum(in_t, g[yt0 + 1:yt1 + 2, sx0:sx1])
            top_m = ym[yt0:yt1 + 1, sx0:sx1] & (out_t <= max_out_g) & (g_t - out_t >= ridge) & (g_t - in_t >= in_drop)
        else:
            top_m = np.empty((0, 0), dtype=bool)
        if yb1 >= yb0:
            g_b = g[yb0:yb1 + 1, sx0:sx1]
            out_b = g[yb0 + step:yb1 + 1 + step, sx0:sx1]
            in_b = g[yb0 - step:yb1 + 1 - step, sx0:sx1]
            if step >= 2:
                out_b = np.minimum(out_b, g[yb0 + 1:yb1 + 2, sx0:sx1])
                in_b = np.minimum(in_b, g[yb0 - 1:yb1, sx0:sx1])
            bot_m = ym[yb0:yb1 + 1, sx0:sx1] & (out_b <= max_out_g) & (g_b - out_b >= ridge) & (g_b - in_b >= in_drop)
        else:
            bot_m = np.empty((0, 0), dtype=bool)
        if xl1 >= xl0:
            g_l = g[sy0:sy1, xl0:xl1 + 1]
            out_l = g[sy0:sy1, xl0 - step:xl1 + 1 - step]
            in_l = g[sy0:sy1, xl0 + step:xl1 + 1 + step]
            if step >= 2:
                out_l = np.minimum(out_l, g[sy0:sy1, xl0 - 1:xl1])
                in_l = np.minimum(in_l, g[sy0:sy1, xl0 + 1:xl1 + 2])
            lft_m = ym[sy0:sy1, xl0:xl1 + 1] & (out_l <= max_out_g) & (g_l - out_l >= ridge) & (g_l - in_l >= in_drop)
        else:
            lft_m = np.empty((0, 0), dtype=bool)
        if xr1 >= xr0:
            g_r = g[sy0:sy1, xr0:xr1 + 1]
            out_r = g[sy0:sy1, xr0 + step:xr1 + 1 + step]
            in_r = g[sy0:sy1, xr0 - step:xr1 + 1 - step]
            if step >= 2:
                out_r = np.minimum(out_r, g[sy0:sy1, xr0 + 1:xr1 + 2])
                in_r = np.minimum(in_r, g[sy0:sy1, xr0 - 1:xr1])
            rgt_m = ym[sy0:sy1, xr0:xr1 + 1] & (out_r <= max_out_g) & (g_r - out_r >= ridge) & (g_r - in_r >= in_drop)
        else:
            rgt_m = np.empty((0, 0), dtype=bool)
        return (
            _top_edge_peaks(top_m.sum(axis=1), yt0, min_top, min_sep=min_sep),
            _top_edge_peaks(rgt_m.sum(axis=0), xr0, min_edge, min_sep=min_sep),
            _top_edge_peaks(bot_m.sum(axis=1), yb0, min_edge, min_sep=min_sep),
            _top_edge_peaks(lft_m.sum(axis=0), xl0, min_edge, min_sep=min_sep),
        )

    # First search strictly for bright yellow border edges (100% immune to bronze stone bezels).
    tops, rgts, bots, lfts = project_edges(_glory_bright_yellow(crop[:, :, :3], small=small), 28 if small else 45, 90)
    if not tops and not rgts and not bots and not lfts:
        # Fallback for starting cold on a dimmed (uncastable/weapon-swapped) Glory border over a dark groove.
        tops, rgts, bots, lfts = project_edges(_glory_dim_yellow(crop[:, :, :3], small=small), 24 if small else 35, 55)
    return tops, rgts, bots, lfts


def _verify_glory_rect(crop, rect):
    """Evaluate a candidate border rect directly on its perimeter and return (quality, score)."""
    h, w = crop.shape[:2]
    x0, y0, x1, y1 = rect
    side = min(x1 - x0, y1 - y0)
    if side < 14 or x0 < 1 or y0 < 1 or x1 >= w - 1 or y1 >= h - 1:
        return 0, -1.0
    xs, ys, oxs, oys, ixs, iys, mxs, mys, angs = _build_glory_perimeter(x0, y0, x1, y1)
    xs = np.clip(xs, 0, w - 1)
    ys = np.clip(ys, 0, h - 1)
    oxs = np.clip(oxs, 0, w - 1)
    oys = np.clip(oys, 0, h - 1)
    ixs = np.clip(ixs, 0, w - 1)
    iys = np.clip(iys, 0, h - 1)
    mxs = np.clip(mxs, 0, w - 1)
    mys = np.clip(mys, 0, h - 1)

    small = side < 34
    pix = crop[ys, xs, :3]
    out_pix, in_pix = _glory_groove_samples(crop, xs, ys, oxs, oys, ixs, iys, side)
    lit = _glory_track_lit(pix, out_pix, in_pix, small=small) | _glory_track_lit(crop[mys, mxs, :3], out_pix, in_pix, small=small)
    if not lit.any():
        return 0, 0.0

    # Verify the lit border actually sits right inside a dark outer groove (rejects both
    # solid yellow artwork inside the icon and the outer bronze stone bezel 2px outside).
    out_g_lit = out_pix[lit, 1].astype(np.int16)
    g_contrast = np.maximum(
        pix[lit, 1].astype(np.int16) - out_g_lit,
        crop[mys[lit], mxs[lit], 1].astype(np.int16) - out_g_lit,
    )
    med_contrast = float(np.median(g_contrast))
    med_out_g = float(np.median(out_g_lit))
    min_contrast = 20.0 if small else 32.0
    if med_contrast < min_contrast or med_out_g > 68.0:
        return 0, 0.0

    non_kc = (angs < 42.0) | (angs > 58.0)
    q0 = angs < 25.0
    q1 = (angs >= 25.0) & (angs < 42.0)
    q2 = (angs > 58.0) & (angs < 75.0)
    q3 = angs >= 75.0
    top_r = angs < 12.5
    rgt_e = (angs >= 12.5) & (angs < 37.5)
    bot_r = (angs >= 37.5) & (angs < 43.0)
    bot_l = (angs > 57.0) & (angs < 62.5)

    r_non_kc = float(lit[non_kc].mean()) if non_kc.any() else 0.0
    rq = [float(lit[q].mean()) for q in (q0, q1, q2, q3) if q.any()]
    r_tr = float(lit[top_r].mean()) if top_r.any() else 0.0
    r_rgt = float(lit[rgt_e].mean()) if rgt_e.any() else 0.0
    r_br = float(lit[bot_r].mean()) if bot_r.any() else 0.0
    r_bl = float(lit[bot_l].mean()) if bot_l.any() else 0.0
    contrast_bonus = min(0.25, med_contrast / 400.0)

    if len(rq) == 4 and r_non_kc >= 0.76 and all(v >= 0.56 for v in rq):
        return 4, r_non_kc + contrast_bonus
    if r_tr >= 0.62 and r_rgt >= 0.62 and (r_br >= 0.50 or r_bl >= 0.50):
        return 3, 0.4 * r_tr + 0.4 * r_rgt + 0.2 * max(r_br, r_bl) + contrast_bonus
    if r_tr >= 0.58 and r_rgt >= 0.50:
        return 2, 0.5 * r_tr + 0.5 * r_rgt + contrast_bonus
    return 1, r_tr + contrast_bonus


def _localize_glory_border(crop, nom_box, *, expected_side=None):
    """Locate the 1px Glory border square (x0, y0, x1, y1) inside a padded slot crop.

    Returns (rect, quality, score) where quality is:
      4: all four yellow border edges verified around the square perimeter,
      3: top, right, and bottom yellow border edges verified,
      2: top and right yellow edges verified plus dark-groove frame geometry,
      1: dark-groove frame geometry.
    """
    h, w = crop.shape[:2]
    nx0, ny0, nx1, ny1 = nom_box
    nom_s = max(12, round(((nx1 - nx0) + (ny1 - ny0)) / 2.0))
    ref_s = max(12, round(expected_side)) if expected_side else nom_s
    step = 1 if ref_s < 48 else max(2, round(ref_s / 41.0))
    groove_step = max(1, round(ref_s / 41.0))
    lo_s = max(14, round(min(nom_s, ref_s) * 0.68))
    hi_s = min(min(w, h) - 2 * groove_step - 3, round(max(nom_s, ref_s) * 1.35))
    if hi_s < lo_s:
        fallback = (max(1, nx0), max(1, ny0), min(w - 2, nx1), min(h - 2, ny1))
        return fallback, 1, 0.0

    # Precompute dark-groove frame edge scores using min(G, R) so neutral/bronze stone bezels and
    # yellow borders stand out cleanly while both blue rims (low R) and red/orange fire (low G) fade out.
    gray = np.minimum(crop[:, :, 1], crop[:, :, 2]).astype(np.float32)
    margin = max(6, round(max(nom_s, ref_s) * 0.35))
    d1, d2 = groove_step, 2 * groove_step
    ix0 = max(d2, min(w - d2 - 5, nx0 + round(nom_s * 0.16)))
    ix1 = min(w - d2, max(ix0 + 5, nx1 - round(nom_s * 0.16)))
    iy0 = max(d2, min(h - d2 - 5, ny0 + round(nom_s * 0.16)))
    iy1 = min(h - d2, max(iy0 + 5, ny1 - round(nom_s * 0.16)))
    has_groove = (ix1 > ix0 + 4) and (iy1 > iy0 + 4) and (min(h, w) > 2 * d2 + lo_s + 2)
    if has_groove:
        row_mean = gray[:, ix0:ix1].mean(axis=1)
        bx_mid_l = max(ix0 + 2, nx0 + round(nom_s * 0.34))
        bx_mid_r = min(ix1 - 2, nx1 - round(nom_s * 0.34))
        if bx_mid_l > ix0 and ix1 > bx_mid_r:
            bot_mean = 0.5 * (gray[:, ix0:bx_mid_l].mean(axis=1) + gray[:, bx_mid_r:ix1].mean(axis=1))
        else:
            bot_mean = row_mean
        col_mean = gray[iy0:iy1, :].mean(axis=0)

        ys_g = np.arange(d2, h - d2)
        top_s = np.full(h, -1e6, dtype=np.float32)
        top_s[ys_g] = ((row_mean[ys_g - d2] - row_mean[ys_g - d1]) + 0.5 * (60.0 - row_mean[ys_g - d1])
                       + 0.4 * (row_mean[ys_g + d2] - row_mean[ys_g + d1]))
        bot_s = np.full(h, -1e6, dtype=np.float32)
        bot_s[ys_g] = ((bot_mean[ys_g + d2] - bot_mean[ys_g + d1]) + 0.5 * (60.0 - bot_mean[ys_g + d1])
                       + 0.4 * (bot_mean[ys_g - d2] - bot_mean[ys_g - d1]))

        xs_g = np.arange(d2, w - d2)
        lft_s = np.full(w, -1e6, dtype=np.float32)
        lft_s[xs_g] = ((col_mean[xs_g - d2] - col_mean[xs_g - d1]) + 0.5 * (60.0 - col_mean[xs_g - d1])
                       + 0.4 * (col_mean[xs_g + d2] - col_mean[xs_g + d1]))
        rgt_s = np.full(w, -1e6, dtype=np.float32)
        rgt_s[xs_g] = ((col_mean[xs_g + d2] - col_mean[xs_g + d1]) + 0.5 * (60.0 - col_mean[xs_g + d1])
                       + 0.4 * (col_mean[xs_g - d2] - col_mean[xs_g - d1]))

    def groove_score(rect):
        if not has_groove:
            return 0.0
        gx0, gy0, gx1, gy1 = rect
        return float(top_s[gy0] + bot_s[gy1] + lft_s[gx0] + rgt_s[gx1])

    tops, rgts, bots, lfts = _detect_glory_yellow_edges(crop, nom_box, expected_side=expected_side)
    sq_tol = max(1, step)
    ncx, ncy = nx0 + nx1, ny0 + ny1

    # 1) Try verified 4-edge yellow squares first.
    best_q4 = None
    best_q4_sc = -1e9
    for t in tops:
        for b in bots:
            sh = b - t
            if not (lo_s <= sh <= hi_s):
                continue
            for l in lfts:
                for r in rgts:
                    sw = r - l
                    if abs(sw - sh) > sq_tol:
                        continue
                    rect = (l, t, r, b)
                    vq, vsc = _verify_glory_rect(crop, rect)
                    if vq == 4:
                        total_sc = vsc - 0.005 * (abs((l + r) - ncx) + abs((t + b) - ncy))
                        if total_sc > best_q4_sc:
                            best_q4_sc = total_sc
                            best_q4 = rect
    if best_q4 is not None:
        return best_q4, 4, best_q4_sc

    # 2) Try verified 3-edge yellow squares (top+right+bottom or top+left+right).
    best_q3 = None
    best_q3_sc = -1e9
    q3_cands = []
    for t in tops:
        for r in rgts:
            for b in bots:
                side = b - t
                if lo_s <= side <= hi_s and r - side >= d1:
                    q3_cands.append((r - side, t, r, b))
        for l in lfts:
            for r in rgts:
                side = r - l
                if lo_s <= side <= hi_s and t + side <= h - d1 - 1:
                    q3_cands.append((l, t, r, t + side))
    for rect in dict.fromkeys(q3_cands):
        vq, vsc = _verify_glory_rect(crop, rect)
        if vq >= 3:
            gs = groove_score(rect) * 0.001
            total_sc = vsc + gs - 0.005 * (abs((rect[0] + rect[2]) - ncx) + abs((rect[1] + rect[3]) - ncy))
            if vq == 4:
                return rect, 4, total_sc
            if total_sc > best_q3_sc:
                best_q3_sc = total_sc
                best_q3 = rect
    if best_q3 is not None:
        return best_q3, 3, best_q3_sc

    # 3) Dark-groove frame geometry constrained by any detected yellow edges across full [lo_s, hi_s].
    if not has_groove:
        fallback = (max(1, nx0), max(1, ny0), min(w - 2, nx1), min(h - 2, ny1))
        return fallback, 1, 0.0

    yt_lo, yt_hi = max(d2, ny0 - margin), min(h - lo_s - d2 - 1, ny0 + margin)
    xl_lo, xl_hi = max(d2, nx0 - margin), min(w - lo_s - d2 - 1, nx0 + margin)
    use_yellow_pair = bool(tops and rgts)
    top_set = set(tops)
    rgt_set = set(rgts)
    t_cands = tops if use_yellow_pair else list(range(yt_lo, yt_hi + 1))
    s_cands = list(range(lo_s, hi_s + 1))
    size_weight = 4.0 if expected_side is not None else 0.15

    best_score = -1e9
    best_rect = (max(1, nx0), max(1, ny0), min(w - 2, nx1), min(h - 2, ny1))
    if not use_yellow_pair:
        # Separable exact maximization over (y0, x0) for each candidate side:
        # score(y0, x0, side) = y_term(y0, side) + x_term(x0, side).
        top_bonus = np.zeros(h, dtype=np.float32)
        for t in top_set:
            if 0 <= t < h:
                top_bonus[t] = 80.0
        rgt_bonus = np.zeros(w, dtype=np.float32)
        for r in rgt_set:
            if 0 <= r < w:
                rgt_bonus[r] = 80.0
        top_eff = top_s + top_bonus
        rgt_eff = rgt_s + rgt_bonus
        max_y1 = h - d2 - 1
        max_x1 = w - d2 - 1
        for side in s_cands:
            y_hi = min(yt_hi, max_y1 - side)
            x_hi = min(xl_hi, max_x1 - side)
            if y_hi < yt_lo or x_hi < xl_lo:
                continue
            ys_arr = np.arange(yt_lo, y_hi + 1, dtype=np.int32)
            y_scores = (
                top_eff[ys_arr] + bot_s[ys_arr + side]
                - 0.25 * np.abs((2 * ys_arr + side) - ncy)
                - size_weight * abs(side - ref_s)
            )
            by_idx = int(np.argmax(y_scores))
            xs_arr = np.arange(xl_lo, x_hi + 1, dtype=np.int32)
            x_scores = (
                lft_s[xs_arr] + rgt_eff[xs_arr + side]
                - 0.25 * np.abs((2 * xs_arr + side) - ncx)
            )
            bx_idx = int(np.argmax(x_scores))
            score = float(y_scores[by_idx]) + float(x_scores[bx_idx])
            if score > best_score:
                best_score = score
                best_y0 = int(ys_arr[by_idx])
                best_x0 = int(xs_arr[bx_idx])
                best_rect = (best_x0, best_y0, best_x0 + side, best_y0 + side)
    else:
        for y0 in t_cands:
            ts = float(top_s[y0]) + (80.0 if y0 in top_set else 0.0)
            for side in s_cands:
                y1 = y0 + side
                if y1 > h - d2 - 1:
                    continue
                if bots and all(abs(y1 - b) > step for b in bots):
                    continue
                y_score = ts + float(bot_s[y1]) - 0.25 * abs((y0 + y1) - ncy) - size_weight * abs(side - ref_s)
                for r in rgts:
                    x0 = r - side
                    x1 = r
                    if x0 < d2 or x1 > w - d2 - 1:
                        continue
                    score = (y_score + float(lft_s[x0]) + float(rgt_s[x1])
                             + (80.0 if x1 in rgt_set else 0.0)
                             - 0.25 * abs((x0 + x1) - ncx))
                    if score > best_score:
                        best_score = score
                        best_rect = (x0, y0, x1, y1)

    vq, vsc = _verify_glory_rect(crop, best_rect)
    quality = min(vq, 2) if (tops and rgts and vq >= 2) else 1
    return best_rect, quality, (vsc if quality >= 2 else best_score)


class _SkillGloryTracker:
    """Tracks clockwise bright-yellow Glory border progress (0..100%) around a Glory skill slot."""

    def __init__(self, nom_box, *, expected_side=None):
        self.nom_box = tuple(nom_box)
        self.expected_side = expected_side
        self.reset()

    def reset(self):
        self.rect = None
        self.quality = 0
        self._lock_score = -1e9
        self._miss_streak = 0
        self._perim = None
        self._perim_key = None
        self._last_crop = None
        self._last_pct = None
        self._dim_check_stride = 0
        self._last_loc_bm = -1
        self._last_loc_pct = -1
        self._loc_stride = 0

    def _perimeter(self, rect, h, w):
        key = (rect, h, w)
        if self._perim_key != key:
            xs, ys, oxs, oys, ixs, iys, mxs, mys, angs = _build_glory_perimeter(*rect)
            xs = np.clip(xs, 0, w - 1)
            ys = np.clip(ys, 0, h - 1)
            oxs = np.clip(oxs, 0, w - 1)
            oys = np.clip(oys, 0, h - 1)
            ixs = np.clip(ixs, 0, w - 1)
            iys = np.clip(iys, 0, h - 1)
            if mxs is not None:
                mxs = np.clip(mxs, 0, w - 1)
                mys = np.clip(mys, 0, h - 1)
            non_kc = (angs < 42.0) | (angs > 58.0)
            quads = (
                angs < 25.0,
                (angs >= 25.0) & (angs < 42.0),
                (angs > 58.0) & (angs < 75.0),
                angs >= 75.0,
            )
            self._perim = (xs, ys, oxs, oys, ixs, iys, mxs, mys, angs, non_kc, quads)
            self._perim_key = key
        return self._perim

    def _measure_percent(self, crop, rect):
        h, w = crop.shape[:2]
        xs, ys, oxs, oys, ixs, iys, mxs, mys, angs, non_kc, quads = self._perimeter(rect, h, w)
        side = min(rect[2] - rect[0], rect[3] - rect[1])
        small = side < 34
        out_pix, in_pix = _glory_groove_samples(crop, xs, ys, oxs, oys, ixs, iys, side)
        lit = _glory_track_lit(crop[ys, xs, :3], out_pix, in_pix, small=small)
        if mxs is not None:
            lit = lit | _glory_track_lit(crop[mys, mxs, :3], out_pix, in_pix, small=small)
        n = len(lit)
        if n == 0:
            return 0

        non_kc_ratio = float(lit[non_kc].mean()) if non_kc.any() else 0.0
        k_end = max(4, round(n * 0.035))
        start_cnt = int(lit[:k_end].sum())
        # Partial Glory leaves the end of the track unlit just before 12 o'clock.
        if lit[-1] and start_cnt >= 2 and non_kc_ratio >= 0.78:
            closed = True
            if small:
                # At small sizes, antialiasing can light the last pixel before the track closes.
                end, previous = crop[ys[-1:-3:-1], xs[-1:-3:-1], :3].astype(int)
                closed = (end[2] - end[0]) >= 0.9 * (previous[2] - previous[0])
            if closed and (non_kc_ratio >= 0.88 or all(float(lit[q].mean()) >= 0.56 for q in quads if q.any())):
                return 100

        if int(lit[:max(4, round(n * 0.04))].sum()) < 1:
            return 0

        max_gap = max(3, round(n * 0.055))
        tip = -1
        i = 0
        while i < n:
            if lit[i]:
                tip = i
                i += 1
                continue
            j = i
            while j < n and not lit[j]:
                j += 1
            gap_len = j - i
            # Bridge the bottom keybind badge even for wide bindings (e.g. RMB, SPACE, CTRL+R).
            in_keycap = (36.5 <= angs[i] <= 63.5) and (j < n) and (angs[j] <= 65.5)
            resume_ok = j < n and int(lit[j:min(n, j + 5)].sum()) >= 2
            if resume_ok and (gap_len <= max_gap or in_keycap):
                i = j
            else:
                break

        if tip < 0:
            return 0
        prefix_non_kc = non_kc[:tip + 1]
        if prefix_non_kc.sum() >= 6 and float(lit[:tip + 1][prefix_non_kc].mean()) < 0.62:
            return 0

        step_pct = 100.0 / n
        pct = round(angs[tip] + 0.5 * step_pct)
        return max(1, min(99, pct))

    def observe(self, crop):
        if crop is None or crop.ndim < 3 or min(crop.shape[:2]) < 16 or crop.shape[2] < 3:
            return None
        bgr = crop[:, :, :3]
        if (self._miss_streak == 0 and self._last_crop is not None and self.rect is not None
                and bgr.shape == self._last_crop.shape and np.array_equal(bgr, self._last_crop)):
            return self._last_pct
        pct = None
        if self.quality < 4:
            need_localize = self.rect is None
            bm_count = 0
            min_px = 0
            if not need_localize:
                ref_s = self.expected_side or min(self.rect[2] - self.rect[0], self.rect[3] - self.rect[1])
                small = ref_s < 34
                # Ignore interior icon artwork (e.g. golden hammers/flames) and far outer bezels
                # when checking whether a yellow Glory border has appeared around a locked slot.
                rx0, ry0, rx1, ry1 = self.rect
                inset = max(3, round(min(rx1 - rx0, ry1 - ry0) * 0.14))
                pad = max(3, round(ref_s * 0.10))
                h, w = bgr.shape[:2]
                ox0, oy0 = max(0, rx0 - pad), max(0, ry0 - pad)
                ox1, oy1 = min(w, rx1 + pad + 1), min(h, ry1 + pad + 1)
                ix0, iy0 = max(ox0, rx0 + inset), max(oy0, ry0 + inset)
                ix1, iy1 = min(ox1, rx1 - inset), min(oy1, ry1 - inset)
                band = bgr[oy0:oy1, ox0:ox1]
                bm = _glory_bright_yellow(band, small=small)
                if ix1 > ix0 and iy1 > iy0:
                    bm[iy0 - oy0:iy1 - oy0, ix0 - ox0:ix1 - ox0] = False
                min_px = max(4, round(ref_s * 0.15))
                bm_count = int(bm.sum())
                if bm_count >= min_px:
                    if self.quality >= 2:
                        # Measure on the verified yellow-border rect first (~0.04 ms) so steady 25-99%
                        # charging frames don't re-run full border localization 50 times/sec when the
                        # lit arc hasn't grown or crossed a new quality milestone.
                        pct = self._measure_percent(crop, self.rect)
                        growth_step = max(6, round(ref_s * 0.20))
                        milestone = (
                            (self.quality == 2 and pct >= 38 and self._last_loc_pct < 38)
                            or (self.quality == 3 and pct >= 85 and self._last_loc_pct < 85)
                        )
                        if (pct == 0
                                or self._last_loc_bm < 0
                                or bm_count >= self._last_loc_bm + growth_step
                                or milestone):
                            need_localize = True
                        else:
                            if bm_count < self._last_loc_bm:
                                self._last_loc_bm = bm_count
                            self._loc_stride += 1
                            retry_every = 24 if (self.quality == 3 and pct < 82) else 12
                            if self._loc_stride >= retry_every:
                                need_localize = True
                    else:
                        need_localize = True
                else:
                    self._last_loc_bm = -1
                    self._last_loc_pct = -1
                    self._loc_stride = 0
                    # Probe dimmed-border candidates periodically (not every frame) so warm
                    # bronze stone bezels at 0% Glory don't re-run full localization at 10 Hz.
                    self._dim_check_stride += 1
                    if self._dim_check_stride >= 8:
                        self._dim_check_stride = 0
                        dm = _glory_dim_yellow(band, small=small)
                        if ix1 > ix0 and iy1 > iy0:
                            dm[iy0 - oy0:iy1 - oy0, ix0 - ox0:ix1 - ox0] = False
                        need_localize = int(dm.sum()) >= min_px
            if need_localize:
                prev_rect = self.rect
                cand_rect, cand_q, cand_sc = _localize_glory_border(crop, self.nom_box, expected_side=self.expected_side)
                if (self.rect is None
                        or cand_q > self.quality
                        or (cand_q == self.quality and self.quality <= 2)
                        or (cand_q == self.quality == 3 and cand_sc > self._lock_score + 0.05)):
                    self.rect = cand_rect
                    self.quality = cand_q
                    self._lock_score = cand_sc
                    self._miss_streak = 0
                    if self.rect != prev_rect:
                        pct = None
                if bm_count >= min_px and min_px > 0:
                    self._last_loc_bm = bm_count
                    self._loc_stride = 0
                    if pct is None:
                        pct = self._measure_percent(crop, self.rect)
                    self._last_loc_pct = pct

        if pct is None:
            pct = self._measure_percent(crop, self.rect)
        # Self-healing guard: if a locked rect reads 0% while strong yellow border pixels exist
        # elsewhere in the crop (e.g. HUD shifted or transient bad lock), unlock and re-localize.
        if self.quality >= 3 and pct == 0:
            small = min(self.rect[2] - self.rect[0], self.rect[3] - self.rect[1]) < 34
            if int(_glory_bright_yellow(bgr, small=small).sum()) >= 30:
                self._miss_streak += 1
                if self._miss_streak >= 3:
                    cand_rect, cand_q, cand_sc = _localize_glory_border(
                        crop, self.nom_box, expected_side=self.expected_side
                    )
                    if cand_q >= 3 and cand_rect != self.rect:
                        self.rect = cand_rect
                        self.quality = cand_q
                        self._lock_score = cand_sc
                        self._miss_streak = 0
                        self._last_loc_bm = -1
                        self._last_loc_pct = -1
                        self._loc_stride = 0
                        pct = self._measure_percent(crop, self.rect)
            else:
                self._miss_streak = 0
        else:
            self._miss_streak = 0
        self._last_crop = bgr.copy()
        self._last_pct = pct
        return pct


def _has_blue_skill_rim(icon):
    """Require blue along more than one edge before preferring inner art."""
    height, width = icon.shape[:2]
    x, y = max(2, round(width * 0.18)), max(2, round(height * 0.18))
    b, g, r = np.moveaxis(icon[:, :, :3].astype(np.int16), 2, 0)
    blue = (b >= 53) & (b - r >= 26) & (b - g >= -12) & (g - r >= 9)
    bands = (blue[:y], blue[-y:], blue[y:-y, :x], blue[y:-y, -x:])
    interior = blue[y:-y, x:-x].mean()
    return sum(band.mean() >= max(0.10, interior + 0.07) for band in bands) >= 2


# Ignore the top-left count and the central interaction indicator when matching artwork.
_SKILL_TILE_PIXELS = tuple(
    tuple((row, col) for row in range(y, y + 5) for col in range(x, x + 5)
          if 0 < row < 14 and 0 < col < 14
          and (row - 7) ** 2 + (col - 7) ** 2 >= 21 and not (row < 4 and col < 5))
    for y in range(0, 15, 5) for x in range(0, 15, 5) if (x, y) != (5, 5)
)
# Include the central artwork (still skipping the top-left count) for dimmed or dark-bordered icons
# such as Convalescence or Despair whose identifying sigil sits in the middle.
_FULL_SKILL_TILE_PIXELS = tuple(
    tuple((row, col) for row in range(y, y + 5) for col in range(x, x + 5)
          if 0 < row < 14 and 0 < col < 14 and not (row < 4 and col < 5))
    for y in range(0, 15, 5) for x in range(0, 15, 5)
)
_NEUTRAL_CHROMA = np.array((1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), dtype=np.float32)


def _compile_tile_index_tables(tile_pixels):
    """Precompute dense (T, 25) index and mask arrays for vectorized batch skill signatures."""
    n_tiles = len(tile_pixels)
    rows = np.zeros((n_tiles, 25), dtype=np.intp)
    cols = np.zeros((n_tiles, 25), dtype=np.intp)
    mask = np.zeros((n_tiles, 25), dtype=np.float32)
    counts = np.empty(n_tiles, dtype=np.float32)
    for i, pixels in enumerate(tile_pixels):
        n_px = len(pixels)
        counts[i] = float(n_px)
        for j, (r, c) in enumerate(pixels):
            rows[i, j] = r
            cols[i, j] = c
            mask[i, j] = 1.0
    return rows, cols, mask, counts


_SKILL_TILE_ROWS, _SKILL_TILE_COLS, _SKILL_TILE_MASK, _SKILL_TILE_COUNTS = (
    _compile_tile_index_tables(_SKILL_TILE_PIXELS)
)
_FULL_TILE_ROWS, _FULL_TILE_COLS, _FULL_TILE_MASK, _FULL_TILE_COUNTS = (
    _compile_tile_index_tables(_FULL_SKILL_TILE_PIXELS)
)


def _resize_15x15_rgb(image):
    if isinstance(image, np.ndarray):
        return np.asarray(Image.fromarray(image).resize((15, 15), Image.Resampling.BOX), dtype=np.float32)
    return np.asarray(image.resize((15, 15), Image.Resampling.BOX), dtype=np.float32)


def _skill_icon_signatures_batch(grids):
    """Vectorized batch signature over (B, 15, 15, 3) float32 RGB grids."""
    rgb = grids[:, _SKILL_TILE_ROWS, _SKILL_TILE_COLS] * _SKILL_TILE_MASK[None, :, :, None]
    light = (rgb[:, :, :, 0] + 2.0 * rgb[:, :, :, 1] + rgb[:, :, :, 2]) * 0.25
    lights = light.sum(axis=2) / _SKILL_TILE_COUNTS[None, :]
    centered = (light - lights[:, :, None]) * _SKILL_TILE_MASK[None, :, :]
    norms = np.linalg.norm(centered, axis=2)
    shapes = centered / np.maximum(4.0, norms)[:, :, None]
    totals = rgb.sum(axis=2)
    colors = totals / np.maximum(1.0, totals.sum(axis=2, keepdims=True))
    return shapes, colors, np.log(lights + 8.0)


def _dimmed_skill_icon_signatures_batch(grids):
    """Vectorized dimmed batch signature over (B, 15, 15, 3) float32 RGB grids."""
    rgb = grids[:, _FULL_TILE_ROWS, _FULL_TILE_COLS] * _FULL_TILE_MASK[None, :, :, None]
    light = (rgb[:, :, :, 0] + 2.0 * rgb[:, :, :, 1] + rgb[:, :, :, 2]) * 0.25
    lights = light.sum(axis=2) / _FULL_TILE_COUNTS[None, :]
    centered = (light - lights[:, :, None]) * _FULL_TILE_MASK[None, :, :]
    norms = np.linalg.norm(centered, axis=2)
    floor = np.clip(lights * 0.08, 1.5, 4.0)
    shapes = centered / np.maximum(floor, norms)[:, :, None]
    totals = rgb.sum(axis=2)
    colors = totals / np.maximum(1.0, totals.sum(axis=2, keepdims=True))
    log_lights = np.log(lights + 6.0)
    return shapes, colors, log_lights - log_lights.mean(axis=1, keepdims=True)


def _skill_icon_signature(image):
    grid = _resize_15x15_rgb(image)
    shapes, colors, lights = _skill_icon_signatures_batch(grid[None])
    return shapes[0], colors[0], lights[0]


def _dimmed_skill_icon_signature(image):
    grid = _resize_15x15_rgb(image)
    shapes, colors, rel_lights = _dimmed_skill_icon_signatures_batch(grid[None])
    return shapes[0], colors[0], rel_lights[0]


def _inner_skill_crop_rgb(crop_rgb):
    height, width = crop_rgb.shape[:2]
    dx, dy = round(width * 0.19), round(height * 0.19)
    return crop_rgb[dy:height - dy, dx:width - dx]


def _has_skill_artwork_detail(crop):
    """Reject empty dark slot recesses while keeping dimmed or dark-background skill artwork."""
    h, w = crop.shape[:2]
    if min(h, w) < 15:
        return False
    dx, dy = max(2, round(w * 0.22)), max(2, round(h * 0.22))
    inner = crop[dy:h - dy, dx:w - dx, :3]
    if inner.size == 0:
        return False
    lum = (inner[:, :, 0].astype(np.float32) + 2.0 * inner[:, :, 1] + inner[:, :, 2]) / 4.0
    if float(lum.std()) >= 9.0:
        return True
    p15, p95 = np.percentile(lum, (15, 95))
    return float(p95 - p15) >= 22.0


def _is_empty_skill_slot(crop):
    return (min(crop.shape[:2]) >= 15 and float(_inner_skill_crop_rgb(crop).mean()) <= 64
            and not _has_skill_artwork_detail(crop))


def _inner_skill_icon_signature(image):
    # Blue skill effects can cover the outer artwork and the slot frame.
    width, height = image.size
    dx, dy = round(width * 0.19), round(height * 0.19)
    return _skill_icon_signature(image.crop((dx, dy, width - dx, height - dy)))


class _SkillCatalog:
    def __init__(self, abilities_path, icon_dirs, legacy_dir=None):
        self.icons = {}
        self.bundled = {}
        for directory in (*icon_dirs, legacy_dir):
            if not directory:
                continue
            if is_asset_uri(directory):
                for name in list_packed_dir(directory):
                    if name.casefold().endswith(".png"):
                        key = _skill_name_key(name[:-4])
                        uri = asset_join(directory, name)
                        self.icons.setdefault(key, uri)
                        if directory != legacy_dir:
                            self.bundled.setdefault(key, uri)
                continue
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        if entry.is_file() and entry.name.casefold().endswith(".png"):
                            key = _skill_name_key(entry.name[:-4])
                            self.icons.setdefault(key, entry.path)
                            if directory != legacy_dir:
                                self.bundled.setdefault(key, entry.path)
            except OSError:
                continue

        self.names = {}
        try:
            for line in read_asset_text(abilities_path, encoding="utf-8-sig").splitlines():
                display = " ".join(line.rstrip().replace("_", " ").split())
                if display:
                    self.names.setdefault(_skill_name_key(display), display)
        except (OSError, UnicodeError):
            for key, path in self.bundled.items():
                self.names[key] = os.path.basename(path)[:-4].replace("_", " ")
        self._templates = None
        self._inner_templates = None
        self._dimmed_templates = None
        self._templates_t = None
        self._inner_templates_t = None
        self._dimmed_templates_t = None
        self._dimmed_desat_colors = None
        self._template_names = ()
        self._torch_device = None
        self._gpu_cache = None

    def set_device(self, device):
        """Attach an optional CUDA/ROCm torch.device for batched GPU icon scoring."""
        if device is not None and getattr(device, "type", None) == "cuda":
            if self._torch_device != device:
                self._torch_device = device
                self._gpu_cache = None
        else:
            self.release_gpu()

    def release_gpu(self):
        self._torch_device = None
        self._gpu_cache = None

    def icon_path(self, name, saved_icon=""):
        path = self.icons.get(_skill_name_key(name))
        if path is not None:
            return path
        filename = os.path.basename(saved_icon)
        if filename.casefold().endswith(".png"):
            return self.icons.get(_skill_name_key(filename[:-4]))
        return None

    def suggestions(self, query=""):
        key = _skill_name_key(query)
        if key in self.names:
            key = ""
        return tuple(name for match, name in self.names.items() if key in match)

    def _load_templates(self):
        if self._templates is None:
            templates = []
            inner_templates = []
            dimmed_templates = []
            names = []
            for key, path in self.bundled.items():
                if key not in self.names:
                    continue
                try:
                    with open_asset_image(path) as source:
                        image = source.convert("RGB")
                        if min(image.size) >= 15:
                            templates.append(_skill_icon_signature(image))
                            inner_templates.append(_inner_skill_icon_signature(image))
                            dimmed_templates.append(_dimmed_skill_icon_signature(image))
                            names.append(self.names[key])
                except (OSError, ValueError):
                    continue
            clear_asset_cache()
            self._templates = tuple(np.stack(values) for values in zip(*templates))
            self._inner_templates = tuple(np.stack(values) for values in zip(*inner_templates))
            self._dimmed_templates = tuple(np.stack(values) for values in zip(*dimmed_templates))
            self._template_names = tuple(names)
            if self._templates:
                self._templates_t = np.ascontiguousarray(self._templates[0].transpose(1, 2, 0))
                self._inner_templates_t = np.ascontiguousarray(self._inner_templates[0].transpose(1, 2, 0))
                self._dimmed_templates_t = np.ascontiguousarray(self._dimmed_templates[0].transpose(1, 2, 0))
                d_colors = self._dimmed_templates[1]
                self._dimmed_desat_colors = tuple(
                    (desat, d_colors if desat == 0.0 else d_colors * (1.0 - desat) + _NEUTRAL_CHROMA * desat)
                    for desat in (0.0, 0.35, 0.65)
                )
            self._gpu_cache = None
        return self._templates

    def _ensure_gpu_templates(self):
        if self._torch_device is None or not self._templates:
            return None
        if self._gpu_cache is not None:
            return self._gpu_cache
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            return None
        try:
            dev = self._torch_device
            main_s = torch_mod.from_numpy(self._templates_t).to(dev)
            main_c = torch_mod.from_numpy(self._templates[1]).to(dev)
            main_l = torch_mod.from_numpy(self._templates[2]).to(dev)
            inner_s = torch_mod.from_numpy(self._inner_templates_t).to(dev)
            inner_c = torch_mod.from_numpy(self._inner_templates[1]).to(dev)
            dim_s = torch_mod.from_numpy(self._dimmed_templates_t).to(dev)
            dim_l = torch_mod.from_numpy(self._dimmed_templates[2]).to(dev)
            dim_desat = tuple(
                (desat, torch_mod.from_numpy(c_arr).to(dev))
                for desat, c_arr in self._dimmed_desat_colors
            )
            self._gpu_cache = (torch_mod, dev, main_s, main_c, main_l, inner_s, inner_c, dim_s, dim_l, dim_desat)
            return self._gpu_cache
        except Exception:
            self._gpu_cache = None
            return None

    def _batch_main_scores(self, grids):
        """Return min-over-batch (N,) template scores for (B, 15, 15, 3) float32 grids."""
        q_shapes, q_colors, q_lights = _skill_icon_signatures_batch(grids)
        gpu = self._ensure_gpu_templates()
        if gpu is not None:
            torch_mod, dev, main_s, main_c, main_l, *_ = gpu
            perf_mod = sys.modules.get("va_perf_monitor")
            track_gpu = perf_mod is not None and perf_mod.is_perf_tracking_active()
            t0 = time.perf_counter() if track_gpu else 0.0
            with torch_mod.inference_mode():
                qs = torch_mod.from_numpy(np.ascontiguousarray(q_shapes.transpose(1, 0, 2))).to(dev)
                qc = torch_mod.from_numpy(q_colors).to(dev)
                ql = torch_mod.from_numpy(q_lights).to(dev)
                # (T, B, P) @ (T, P, N) -> (T, B, N) -> (B, N, T)
                corr = torch_mod.bmm(qs, main_s).permute(1, 2, 0).clamp_(max=1.0)
                c_err = (main_c.unsqueeze(0) - qc.unsqueeze(1)).abs_().sum(dim=3)
                l_err = (main_l.unsqueeze(0) - ql.unsqueeze(1)).abs_().sub_(0.22).clamp_(min=0.0)
                dist = 0.36 * (1.0 - corr) + 0.64 * c_err + 0.18 * l_err
                top6 = torch_mod.topk(dist, 6, dim=2, largest=False).values.mean(dim=2)
                result = top6.amin(dim=0).cpu().numpy()
            if track_gpu:
                perf_mod.add_thread_gpu_ms((time.perf_counter() - t0) * 1000.0)
            return result
        _, colors, lights = self._templates
        qt = np.ascontiguousarray(q_shapes.transpose(1, 0, 2))
        corr = np.matmul(qt, self._templates_t).transpose(1, 2, 0)  # (B, N, T)
        color_err = np.abs(colors[None, :, :, 0] - q_colors[:, None, :, 0])
        color_err += np.abs(colors[None, :, :, 1] - q_colors[:, None, :, 1])
        color_err += np.abs(colors[None, :, :, 2] - q_colors[:, None, :, 2])
        light_err = np.maximum(0.0, np.abs(lights[None, :, :] - q_lights[:, None, :]) - 0.22)
        dist = 0.36 * (1.0 - np.minimum(1.0, corr)) + 0.64 * color_err + 0.18 * light_err
        return np.partition(dist, 5, axis=2)[:, :, :6].mean(axis=2).min(axis=0)

    def _batch_inner_scores(self, crops_rgb):
        """Return min-over-batch (N,) inner-artwork scores for a list of RGB crop arrays."""
        grids = np.stack([_resize_15x15_rgb(_inner_skill_crop_rgb(crop)) for crop in crops_rgb])
        q_shapes, q_colors, _ = _skill_icon_signatures_batch(grids)
        gpu = self._ensure_gpu_templates()
        if gpu is not None:
            torch_mod, dev, _, _, _, inner_s, inner_c, *_ = gpu
            perf_mod = sys.modules.get("va_perf_monitor")
            track_gpu = perf_mod is not None and perf_mod.is_perf_tracking_active()
            t0 = time.perf_counter() if track_gpu else 0.0
            with torch_mod.inference_mode():
                qs = torch_mod.from_numpy(np.ascontiguousarray(q_shapes.transpose(1, 0, 2))).to(dev)
                qc = torch_mod.from_numpy(q_colors).to(dev)
                corr = torch_mod.bmm(qs, inner_s).permute(1, 2, 0).clamp_(max=1.0)
                c_err = (inner_c.unsqueeze(0) - qc.unsqueeze(1)).abs_().sum(dim=3)
                dist = 0.52 * (1.0 - corr) + 0.40 * c_err
                top6 = torch_mod.topk(dist, 6, dim=2, largest=False).values.mean(dim=2)
                result = top6.amin(dim=0).cpu().numpy()
            if track_gpu:
                perf_mod.add_thread_gpu_ms((time.perf_counter() - t0) * 1000.0)
            return result
        _, colors, _ = self._inner_templates
        qt = np.ascontiguousarray(q_shapes.transpose(1, 0, 2))
        corr = np.matmul(qt, self._inner_templates_t).transpose(1, 2, 0)
        color_err = np.abs(colors[None, :, :, 0] - q_colors[:, None, :, 0])
        color_err += np.abs(colors[None, :, :, 1] - q_colors[:, None, :, 1])
        color_err += np.abs(colors[None, :, :, 2] - q_colors[:, None, :, 2])
        dist = 0.52 * (1.0 - np.minimum(1.0, corr)) + 0.40 * color_err
        return np.partition(dist, 5, axis=2)[:, :, :6].mean(axis=2).min(axis=0)

    def _batch_dimmed_scores(self, grids):
        """Return min-over-batch (N,) dimmed/desaturated scores for (B, 15, 15, 3) float32 grids."""
        q_shapes, q_colors, q_rel_lights = _dimmed_skill_icon_signatures_batch(grids)
        gpu = self._ensure_gpu_templates()
        if gpu is not None:
            torch_mod, dev, _, _, _, _, _, dim_s, dim_l, dim_desat = gpu
            perf_mod = sys.modules.get("va_perf_monitor")
            track_gpu = perf_mod is not None and perf_mod.is_perf_tracking_active()
            t0 = time.perf_counter() if track_gpu else 0.0
            with torch_mod.inference_mode():
                qs = torch_mod.from_numpy(np.ascontiguousarray(q_shapes.transpose(1, 0, 2))).to(dev)
                qc = torch_mod.from_numpy(q_colors).to(dev)
                ql = torch_mod.from_numpy(q_rel_lights).to(dev)
                corr = torch_mod.bmm(qs, dim_s).permute(1, 2, 0).clamp_(max=1.0)
                base_term = (
                    0.44 * (1.0 - corr)
                    + 0.16 * (dim_l.unsqueeze(0) - ql.unsqueeze(1)).abs_().sub_(0.16).clamp_(min=0.0)
                )
                best = None
                for desat, tc in dim_desat:
                    c_err = (tc.unsqueeze(0) - qc.unsqueeze(1)).abs_().sum(dim=3)
                    dist = base_term + 0.44 * c_err + (0.015 * desat)
                    sc = torch_mod.topk(dist, 7, dim=2, largest=False).values.mean(dim=2).amin(dim=0)
                    best = sc if best is None else torch_mod.minimum(best, sc)
                result = best.cpu().numpy()
            if track_gpu:
                perf_mod.add_thread_gpu_ms((time.perf_counter() - t0) * 1000.0)
            return result
        _, _, rel_lights = self._dimmed_templates
        qt = np.ascontiguousarray(q_shapes.transpose(1, 0, 2))
        corr = np.matmul(qt, self._dimmed_templates_t).transpose(1, 2, 0)
        base_term = (
            0.44 * (1.0 - np.minimum(1.0, corr))
            + 0.16 * np.maximum(0.0, np.abs(rel_lights[None, :, :] - q_rel_lights[:, None, :]) - 0.16)
        )
        best = None
        for desat, tmpl_colors in self._dimmed_desat_colors:
            color_err = np.abs(tmpl_colors[None, :, :, 0] - q_colors[:, None, :, 0])
            color_err += np.abs(tmpl_colors[None, :, :, 1] - q_colors[:, None, :, 1])
            color_err += np.abs(tmpl_colors[None, :, :, 2] - q_colors[:, None, :, 2])
            dist = base_term + 0.44 * color_err + (0.015 * desat)
            score = np.partition(dist, 6, axis=2)[:, :, :7].mean(axis=2).min(axis=0)
            best = score if best is None else np.minimum(best, score)
        return best

    def recognize(self, frame, box, matched_names=()):
        templates = self._load_templates()
        if not templates:
            return None
        height, width, _ = frame.shape
        x0, y0, x1, y1 = box
        edge = min(x1 - x0, y1 - y0)
        if edge < 15:
            return None
        delta = max(1, round(edge * 0.06))
        left, top, right, bottom = _clamp_box(box, width, height)
        rim_crop = frame[top:bottom, left:right]
        blue_rim = min(rim_crop.shape[:2]) >= 15 and _has_blue_skill_rim(rim_crop)
        scores = np.full(len(self._template_names), np.inf, dtype=np.float32)
        candidate_crops = []
        candidate_grids = []
        shifts = ((0, 0), (delta, 0), (-delta, 0), (0, delta), (0, -delta))
        corners = ((delta, delta), (delta, -delta), (-delta, delta), (-delta, -delta))
        wider = tuple((dx * 2, dy * 2) for dx, dy in (*shifts[1:], *corners))
        wider += tuple((dx * sx, dy * sy) for dx, dy in corners for sx, sy in ((2, 1), (1, 2)))
        seen = set()
        for offsets, insets, final_pass in (
            (shifts, (0, delta, -delta), False),
            (corners, (0, delta, -delta), False),
            (wider, (0, delta), True),
        ):
            stage_crops = []
            stage_grids = []
            for dx, dy in offsets:
                for inset in insets:
                    cbox = _clamp_box((x0 + inset + dx, y0 + inset + dy, x1 - inset + dx, y1 - inset + dy),
                                      width, height)
                    if cbox in seen:
                        continue
                    seen.add(cbox)
                    c_left, c_top, c_right, c_bottom = cbox
                    crop = frame[c_top:c_bottom, c_left:c_right]
                    ch, cw, channels = crop.shape
                    if min(cw, ch) < 15 or channels < 3:
                        continue
                    rgb_crop = np.ascontiguousarray(crop[:, :, 2::-1])
                    stage_crops.append(rgb_crop)
                    if not blue_rim:
                        stage_grids.append(_resize_15x15_rgb(rgb_crop))
            if stage_crops:
                if blue_rim:
                    scores = np.minimum(scores, self._batch_inner_scores(stage_crops))
                else:
                    candidate_crops.extend(stage_crops)
                    candidate_grids.extend(stage_grids)
                    scores = np.minimum(scores, self._batch_main_scores(np.stack(stage_grids)))
            ranked = np.argsort(scores)
            best = ranked[0]
            runner_up = scores[ranked[1]] if len(ranked) > 1 else math.inf
            ceiling, margin = (0.13, 0.035) if blue_rim else (0.16, 0.022)
            # A misplaced crop can give a similar icon a large lead before the
            # diagonal alignments put the real artwork back in the box.
            if not final_pass and scores[best] > 0.075:
                continue
            if scores[best] <= ceiling and runner_up - scores[best] >= margin:
                if not blue_rim and scores[best] > 0.075 and candidate_grids and _has_skill_artwork_detail(rim_crop):
                    dimmed_scores = self._batch_dimmed_scores(np.stack(candidate_grids))
                    dim_ranked = np.argsort(dimmed_scores)
                    dim_best = dim_ranked[0]
                    dim_runner_up = dimmed_scores[dim_ranked[1]] if len(dim_ranked) > 1 else math.inf
                    if (dimmed_scores[dim_best] <= 0.12
                            and dim_runner_up - dimmed_scores[dim_best] >= 0.035
                            and dimmed_scores[dim_best] + 0.03 < scores[best]):
                        return self._template_names[dim_best]
                return self._template_names[best]
        if blue_rim:
            # Augmentation can tint the inner artwork too. Allow a weaker score
            # after checking every alignment if the next skill is clearly farther away.
            if scores[best] <= 0.16 and runner_up - scores[best] >= 0.06:
                return self._template_names[best]
            return None
        name = self._template_names[best]
        counted_icon = scores[best] <= 0.215 and runner_up - scores[best] >= 0.020
        duplicate_icon = scores[best] <= 0.16 and name in matched_names and runner_up - scores[best] > 1e-6
        if (counted_icon or duplicate_icon) and _skill_count_glyphs(frame, (x0, y0, x1, y1)) is not None:
            return name
        if candidate_crops:
            inner_scores = self._batch_inner_scores(candidate_crops)
            ranked = np.argsort(inner_scores)
            best = ranked[0]
            runner_up = inner_scores[ranked[1]] if len(ranked) > 1 else math.inf
            if inner_scores[best] <= 0.13 and runner_up - inner_scores[best] >= 0.035:
                return self._template_names[best]
        # Compare relative lightness and color to match dimmed or desaturated icons.
        if candidate_grids and _has_skill_artwork_detail(rim_crop):
            dimmed_scores = self._batch_dimmed_scores(np.stack(candidate_grids))
            ranked = np.argsort(dimmed_scores)
            best = ranked[0]
            runner_up = dimmed_scores[ranked[1]] if len(ranked) > 1 else math.inf
            if dimmed_scores[best] <= 0.165 and runner_up - dimmed_scores[best] >= 0.030:
                return self._template_names[best]
        return None

    def _inner_skill_scores(self, image):
        rgb = np.asarray(image) if not isinstance(image, np.ndarray) else image
        return self._batch_inner_scores([rgb])

    def _dimmed_skill_scores(self, image):
        grid = _resize_15x15_rgb(image)
        return self._batch_dimmed_scores(grid[None])

    def recognize_hud(self, frame, regions, origin, monitor_size, known, *, include_empty=False):
        """Return an empty string for visible empty slots when requested and omit unreadable slots."""
        sx, sy = monitor_size[0] / REFERENCE_SIZE[0], monitor_size[1] / REFERENCE_SIZE[1]
        ox, oy = origin
        matches = {}
        matched_names = set(known.values())
        patches = {}
        empty_slots = []
        for key, bounds in regions.items():
            x0, y0, x1, y1 = scaled_box(bounds, sx, sy)
            box = (x0 - ox, y0 - oy, x1 - ox, y1 - oy)
            if key not in known:
                name = self.recognize(frame, box, matched_names)
                if name:
                    matches[key] = name
                    matched_names.add(name)
            left, top, right, bottom = box
            if 0 <= left < right <= frame.shape[1] and 0 <= top < bottom <= frame.shape[0]:
                crop = frame[top:bottom, left:right, :3]
                if _skill_count_glyphs(frame, box) is not None:
                    patches[key] = cv2.resize(crop, (24, 24), interpolation=cv2.INTER_AREA)
                elif include_empty and key not in known and key not in matches and _is_empty_skill_slot(crop):
                    empty_slots.append(key)

        # Multiple bindings can show the same loaded ammo. Match unresolved
        # slots to a confirmed slot in this capture, allowing for bevel alignment.
        names = {**known, **matches}
        for key in patches.keys() - names.keys():
            candidates = {}
            source = patches[key][4:20, 4:20]
            for peer in patches.keys() & names.keys():
                scores = cv2.matchTemplate(patches[peer], source, cv2.TM_SQDIFF_NORMED)
                score = float(scores.min())
                name = names[peer]
                candidates[name] = min(score, candidates.get(name, math.inf))
            ranked = sorted(candidates, key=candidates.get)
            if (ranked and candidates[ranked[0]] < 0.075
                    and (len(ranked) == 1 or candidates[ranked[1]] - candidates[ranked[0]] > 0.035)):
                matches[key] = ranked[0]
        if empty_slots:
            visible = empty_slots if known or matches else _auto_skill_regions(frame, origin, monitor_size)
            matches.update({key: "" for key in empty_slots if key in visible})
        return matches


def _find_skill_rows(gray, unit, *, bevelled=False, varied_edges=False):
    """Find the HUD's repeating five-slot frame and the three-slot frame above it."""
    height, width = len(gray), len(gray[0])
    horizontal = [[0] * (width + 1)]
    vertical = [[0] * width]
    for y, row in enumerate(gray):
        edges = [0] + [(right - left >= 17) - (left - right >= 17) for left, right in zip(row, row[1:])]
        vertical.append([total + edge for total, edge in zip(vertical[-1], edges)])
        if y:
            horizontal.append(list(accumulate(
                ((current - prev >= 17) - (prev - current >= 17) for current, prev in zip(row, gray[y - 1])),
                initial=0,
            )))

    right_start = width // 3
    counts = [max(abs(row[-1]), abs(row[-1] - row[right_start])) for row in horizontal]
    min_line_sep = 0 if varied_edges else 1
    max_lines = 72 if varied_edges else 48
    lines = []
    for y in sorted(range(2, height - 2), key=lambda y: 1.4 * counts[y] - 0.5 * (
            counts[y - 2] + counts[y + 2]), reverse=True):
        if counts[y] >= 12 and all(abs(y - other) > min_line_sep for other in lines):
            lines.append(y)
        if len(lines) == max_lines:
            break
    lines.sort()
    min_side, max_side = max(13, round(27 * unit)), max(20, round(72 * unit))
    rows = {3: [], 5: []}
    for t, top in enumerate(lines):
        for bottom in lines[t + 1:]:
            side = bottom - top
            if side < min_side:
                continue
            if side > max_side:
                break

            # Each candidate needs a continuous edge on all four sides.
            inset = max(2, side // 7)
            inner = side - 2 * inset
            left_right = [high - low for low, high in zip(vertical[top + inset], vertical[bottom - inset])]
            min_vertical = (0.42 if varied_edges else 0.50 if bevelled else 0.60) * inner
            slots = {}
            min_width, max_width = round(side * 0.88), round(side * 1.12)
            for x, support in enumerate(left_right):
                if abs(support) < min_vertical:
                    continue
                for end in range(x + min_width, min(width, x + max_width + 1)):
                    if abs(left_right[end]) < min_vertical or (not bevelled and support * left_right[end] >= 0):
                        continue
                    a, b = x + inset, end - inset
                    top_edge = (horizontal[top][b] - horizontal[top][a]) / (b - a)
                    bottom_edge = (horizontal[bottom][b] - horizontal[bottom][a]) / (b - a)
                    min_horizontal = 0.37 if varied_edges else 0.44 if bevelled else 0.58
                    if min(abs(top_edge), abs(bottom_edge)) < min_horizontal or top_edge * bottom_edge >= 0:
                        continue
                    if not bevelled and (support * top_edge <= 0 or left_right[end] * bottom_edge <= 0):
                        continue
                    slot_width = end - x
                    quality = (abs(top_edge) + abs(bottom_edge) + (abs(support) + abs(left_right[end])) / inner) / 4
                    quality -= 0.15 * abs(slot_width - side) / side
                    if quality > slots.get(x, (0.0, 0))[0]:
                        slots[x] = quality, slot_width
            if len(slots) < 3:
                continue

            # Rank equally spaced frames above isolated edges and long inventory grids.
            position_error = max(1, round(2 * unit))
            width_error = max(position_error, round(side * 0.16)) if varied_edges else position_error
            min_gap = max(1, round(2 * unit))
            max_gap = max(4, min(round(18 * unit), round(side * 0.33)))
            for x, (score, w) in slots.items():
                def match(target):
                    matches = []
                    for left in range(target - position_error, target + position_error + 1):
                        slot = slots.get(left)
                        if slot and abs(slot[1] - w) <= width_error:
                            matches.append((slot[0], left, slot[1]))
                    return max(matches, default=None)

                for next_x in range(x + w + min_gap, min(width, x + w + max_gap + 1)):
                    second = slots.get(next_x)
                    if second is None or abs(second[1] - w) > width_error:
                        continue
                    pitch = next_x - x
                    if match(x - pitch):
                        continue
                    grid = [(x, top, x + w, bottom), (next_x, top, next_x + second[1], bottom)]
                    strength = score + second[0]
                    for i in range(2, 5):
                        result = match(x + i * pitch)
                        if result is None:
                            break
                        quality, left, slot_width = result
                        if left - grid[-1][2] < min_gap:
                            break
                        grid.append((left, top, left + slot_width, bottom))
                        strength += quality
                        if i in (2, 4) and not match(x + (i + 1) * pitch):
                            rank = strength / (i + 1) + 0.07 * (top / height)
                            rows[i + 1].append((rank, side, pitch, tuple(grid)))

    by_top = {}
    for candidate in rows[5]:
        by_top.setdefault(candidate[3][0][1], []).append(candidate)
    keyboard = []
    for candidate in sorted(rows[5], reverse=True):
        rank, side, pitch, boxes = candidate
        # Bevels can reverse a side's contrast, so that pass needs stronger row-wide evidence.
        if rank < (0.86 if varied_edges else 0.90 if bevelled else 0.73) or len(keyboard) == 80:
            break
        left, top, _, _ = boxes[0]
        if top < 0.48 * height:
            continue
        # An inventory typically repeats long rows directly above or below one another.
        repeated = any(
            other_rank >= rank - 0.12 and abs(other_side - side) <= side * 0.15
            and abs(other_pitch - pitch) <= pitch * 0.15 and abs(other_boxes[0][0] - left) <= side * 0.60
            for other_top, candidates in by_top.items()
            if 0.88 * side <= abs(other_top - top) <= 1.45 * side
            for other_rank, other_side, other_pitch, other_boxes in candidates
        )
        if not repeated:
            keyboard.append(candidate)
    if not keyboard:
        if varied_edges:
            return _infer_skill_rows(horizontal, vertical, rows[3])
        return ()
    mouse = sorted(rows[3], reverse=True)[:160]
    best_keyboard = keyboard[0][3]
    best_pair = None
    best_rank = 0.0
    for rank, side, pitch, boxes in keyboard:
        if rank < keyboard[0][0] - 0.14:
            break
        left, top, _, _ = boxes[0]
        right = boxes[-1][2]
        for mouse_rank, mouse_side, mouse_pitch, mouse_boxes in mouse:
            mouse_left, mouse_top, _, _ = mouse_boxes[0]
            mouse_right = mouse_boxes[-1][2]
            if (mouse_rank < 0.67 or abs(mouse_side - side) > 0.24 * side
                    or abs(mouse_pitch - pitch) > 0.23 * pitch
                    or not 0.85 * side <= top - mouse_top <= 1.95 * side
                    or mouse_left < left - 1.2 * side or mouse_right > right + 1.2 * side):
                continue
            pair_rank = rank + mouse_rank - 0.15 * (abs(mouse_side - side) / side + abs(mouse_pitch - pitch) / pitch)
            if pair_rank > best_rank:
                best_rank = pair_rank
                best_pair = (boxes, mouse_boxes)
    if best_pair:
        return best_pair
    mouse_boxes = _find_mouse_skill_row(horizontal, vertical, best_keyboard)
    return (best_keyboard, mouse_boxes) if mouse_boxes else (best_keyboard,)


def _infer_skill_rows(horizontal, vertical, triplets):
    """Recover an occupied keyboard row from a triplet and corroborate it with the mouse row."""
    height, width = len(horizontal), len(horizontal[0]) - 1
    candidates = []
    seen = set()
    for rank, side, pitch, triplet in sorted(triplets, reverse=True):
        if len(seen) >= 120 or rank < 0.72:
            break
        top = triplet[0][1]
        if top < 0.60 * height:
            continue
        size = round(min(side, np.median([right - left for left, _, right, _ in triplet])))
        pad = max(3, size // 6)
        for offset in range(3):
            left = triplet[0][0] - offset * pitch
            right = left + 4 * pitch + size
            if left < width * 0.12 or right > width - 2 or right < width * 0.64:
                continue
            signature = (round(left / 3), round(top / 3), round(pitch / 2))
            if signature in seen:
                continue
            seen.add(signature)
            boxes = tuple((left + i * pitch, top, left + i * pitch + size, top + side) for i in range(5))
            scores = []
            for x0, y0, x1, y1 in boxes:
                top_edge = max(abs(horizontal[y][x1 - pad] - horizontal[y][x0 + pad])
                               for y in range(y0 - 2, y0 + 3)) / (size - 2 * pad)
                sides = [max(abs(vertical[y1 - pad][x] - vertical[y0 + pad][x])
                             for x in range(max(0, edge - 3), min(width, edge + 4))) / (side - 2 * pad)
                         for edge in (x0, x1)]
                scores.append((top_edge + sum(sides)) / 3)
            if min(scores) >= 0.26 and sum(score >= 0.48 for score in scores) >= 4:
                # A bevel above the icon can outscore the real top edge while making the slot too tall.
                aspect_penalty = 0.20 * (side - size) / side
                candidates.append((sum(scores) / 5 + rank * 0.12 - aspect_penalty, boxes))
    for _, keyboard in sorted(candidates, reverse=True)[:4]:
        left, top, _, bottom = keyboard[0]
        pitch = (keyboard[-1][0] - left) / (len(keyboard) - 1)
        # Restore height clipped by keycaps before using the keyboard row to find the mouse row.
        side = max(bottom - top, round(pitch * 0.86))
        keyboard = tuple((x, y, min(width, x + side), min(height, y + side)) for x, y, _, _ in keyboard)
        mouse = _find_mouse_skill_row(horizontal, vertical, keyboard, relaxed=True)
        if mouse:
            return keyboard, mouse
    return ()


def _find_mouse_skill_row(horizontal, vertical, keyboard, *, relaxed=False):
    """Find the shorter row using keyboard pitch when key badges interrupt its bottom edge."""
    first, last = keyboard[0], keyboard[-1]
    pitch = round((last[0] - first[0]) / (len(keyboard) - 1))
    box_width = round(sum(x1 - x0 for x0, _, x1, _ in keyboard) / len(keyboard))
    box_height = first[3] - first[1]
    x_pad, y_pad = max(2, box_width // 7), max(2, box_height // 7)
    width_margin, height_margin = box_width - 2 * x_pad, box_height - 2 * y_pad
    tolerance = max(1, round(box_height * 0.055))

    def horizontal_support(row, left, right):
        return max(abs(horizontal[y][right] - horizontal[y][left])
                   for y in range(row - tolerance, row + tolerance + 1)) / width_margin

    def vertical_support(col, top, bottom):
        return max(abs(vertical[bottom][x] - vertical[top][x])
                   for x in range(col - tolerance, col + tolerance + 1)) / height_margin

    start_x = max(tolerance, first[0] - box_width)
    end_x = min(len(vertical[0]) - box_width - 2 * pitch - tolerance, last[2] - 2 * pitch)
    start_y = max(tolerance, first[1] - round(1.95 * box_height))
    end_y = min(len(horizontal) - box_height - tolerance, first[1] - round(1.05 * box_height))
    min_side, min_horizontal = (0.34, 0.46) if relaxed else (0.38, 0.50)
    best_score, best = (0.61 if relaxed else 0.75), ()
    for y in range(start_y, end_y):
        for x in range(start_x, end_x):
            score = 0.0
            for index in range(3):
                left, right = x + index * pitch, x + index * pitch + box_width
                side_a = vertical_support(left, y + y_pad, y + box_height - y_pad)
                side_b = vertical_support(right, y + y_pad, y + box_height - y_pad)
                top = horizontal_support(y, left + x_pad, right - x_pad)
                bottom = horizontal_support(y + box_height, left + x_pad, right - x_pad)
                if min(side_a, side_b) < min_side or max(top, bottom) < min_horizontal:
                    break
                score += side_a + side_b + 1.5 * max(top, bottom) + 0.45 * min(top, bottom)
            else:
                score /= 3 * 3.95
                if score > best_score:
                    best_score = score
                    best = (x, y)
    if not best:
        return ()
    x, y = best
    return tuple((x + i * pitch, y, x + i * pitch + box_width, y + box_height) for i in range(3))


def _auto_skill_regions(frame, origin, monitor_size):
    sw, sh = monitor_size
    step = max(1, round(sh / REFERENCE_SIZE[1]))
    sampled = frame[::step, ::step]
    height, width, channels = sampled.shape
    if min(width, height) < 20 or channels < 3:
        return {}
    pixels = sampled.tobytes()
    stride = width * channels
    gray = []
    for start in range(0, len(pixels), stride):
        row = pixels[start:start + stride]
        gray.append(bytes((b + 2 * g + r) // 4 for b, g, r in zip(row[::channels], row[1::channels], row[2::channels])))
    unit = sh / REFERENCE_SIZE[1] / step
    rows = _find_skill_rows(gray, unit)
    if len(rows) < len(SKILL_REGION_ROWS):
        alternative = _find_skill_rows(gray, unit, bevelled=True)
        if len(alternative) > len(rows):
            rows = alternative
    if len(rows) < len(SKILL_REGION_ROWS):
        # Bright or dark artwork can put the strongest detectable edge on different sides of a bevel.
        # Accept that variation only when the remaining geometry identifies both rows.
        alternative = _find_skill_rows(gray, unit, bevelled=True, varied_edges=True)
        if len(alternative) == len(SKILL_REGION_ROWS):
            rows = []
            for boxes in alternative:
                widths = sorted(right - left for left, _, right, _ in boxes)
                med_w = widths[len(widths) // 2]
                box_h = boxes[0][3] - boxes[0][1]
                pitch = (boxes[-1][0] - boxes[0][0]) / max(1, len(boxes) - 1)
                # Keycap badges at the bottom of PoE2 skill slots often create a horizontal
                # line ~4-6px above the true bottom bevel, clipping varied_edges boxes down
                # to ~0.78*pitch. Restore square outer slot bounds to standard PoE2 pitch ratio.
                min_frame = round(pitch * 0.86)
                max_frame = max(1, round(pitch * 0.90))
                target_side = min(max_frame, max(med_w, box_h, min_frame))
                rows.append(tuple(
                    (left, top, min(width, left + target_side), min(height, top + target_side))
                    for left, top, _right, _bottom in boxes
                ))
    ox, oy = origin
    inset = max(1, round(1.5 * unit))
    sx, sy = REFERENCE_SIZE[0] / sw, REFERENCE_SIZE[1] / sh
    regions = {}
    for keys, boxes in zip(SKILL_REGION_ROWS, rows):
        for key, (left, top, right, bottom) in zip(keys, boxes):
            rect = (ox + (left + inset) * step, oy + (top + inset) * step,
                    ox + (right - inset) * step, oy + (bottom - inset) * step)
            regions[key] = list(scaled_box(rect, sx, sy))
    return regions


def _skill_count_glyphs(frame, box, cache=None, slot=None):
    """Extract bright outlined digits from the upper-left of a native skill slot."""
    left, top, right, bottom = box
    size = min(right - left, bottom - top)
    if size < 18:
        return None
    pad = round(size * 0.13)
    x0, y0 = max(0, left - pad), max(0, top - pad)
    x1 = min(frame.shape[1], left + round(size * 0.72))
    y1 = min(frame.shape[0], top + round(size * 0.61))
    if x1 <= x0 or y1 <= y0:
        return None
    crop = frame[y0:y1, x0:x1, :3]
    if cache is not None:
        meta = (size, x0 - left, y0 - top, crop.shape)
        previous = cache.get(slot)
        if previous is not None and previous[0] == meta and np.array_equal(crop, previous[1]):
            return previous[2]
    result = _extract_skill_count(crop, size, x0 - left, y0 - top)
    if cache is not None:
        cache[slot] = (meta, crop.copy(), result)
    return result


def _extract_skill_count(crop, size, dx, dy):
    light, bright = _channel_bounds(crop)
    neutral = bright - light <= 48
    dark = light <= 63
    outline = np.zeros_like(dark)
    for offset in (1, 2):
        outline[:, offset:] |= dark[:, :-offset]
        outline[:, :-offset] |= dark[:, offset:]

    # Thin or antialiased digits can split at one threshold or join the icon
    # artwork at another. Keep the widest aligned run supported by the outline.
    runs = []
    middle = ((light >= 145) & neutral).astype(np.uint8)
    lower = ((light >= 125) & neutral).astype(np.uint8)
    upper = ((light >= 155) & neutral).astype(np.uint8)
    for mask in (middle, lower, upper):
        if mask is not middle and np.array_equal(mask, middle):
            continue
        if not cv2.countNonZero(mask):
            continue
        run = _skill_count_bounds(mask, outline, size, dx, dy)
        if run:
            runs.append(run)
    if not runs:
        return None
    _, a, b, c, d = max(runs, key=lambda run: (run[0], run[3] - run[1], run[4] - run[2]))
    a, b = max(0, a - 1), max(0, b - 1)
    c, d = min(light.shape[1], c + 1), min(light.shape[0], d + 1)
    # Mirror the native strokes, including counters the OCR model confuses.
    # Quantizing their opacity avoids redraws for imperceptible color changes.
    region = light[b:d, a:c]
    alpha = np.where(neutral[b:d, a:c], np.clip((region.astype(np.int16) - 70) * 2, 0, 255), 0)
    alpha = ((alpha + 8) // 17 * 17).astype(np.uint8)
    return (c - a, d - b, alpha.tobytes())


def _skill_count_bounds(mask, outline, size, dx, dy):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    digits = []
    for index, (a, b, width, height, area) in enumerate(stats[1:].tolist(), start=1):
        c, d = a + width, b + height
        if not (0.15 * size <= height <= 0.33 * size and 2 <= width <= 0.23 * size):
            continue
        # At small HUD scales a serif 1 can be a single stem with a two-pixel cap.
        thin_one = width <= max(2, round(height * 0.32)) and area >= height + 1
        if not -round(size * 0.13) <= b + dy <= size * 0.33 or (area < height * 1.25 and not thin_one):
            continue
        component = labels[b:d, a:c] == index
        if np.count_nonzero(component & outline[b:d, a:c]) >= area * 0.55:
            digits.append((a, b, c, d))
    if not digits:
        return None
    digits.sort()
    leftmost = digits[0]
    if leftmost[0] + dx > 0.23 * size:
        return None
    row = [leftmost]
    for digit in digits[1:]:
        if (digit[0] - row[-1][2] > size * 0.12
                or abs(digit[1] - leftmost[1]) > size * 0.09 or abs(digit[3] - leftmost[3]) > size * 0.09):
            break
        row.append(digit)
    return len(row), leftmost[0], min(d[1] for d in row), row[-1][2], max(d[3] for d in row)


def _skill_counts_in_frame(frame, boxes, origin, cache=None):
    ox, oy = origin
    counts = {}
    for slot, (left, top, right, bottom) in boxes.items():
        count = _skill_count_glyphs(frame, (left - ox, top - oy, right - ox, bottom - oy), cache, slot)
        if count is not None:
            counts[slot] = count
    return counts


# ---------------------------------------------------------------------------
# Warcry Exerted Attack Counter badge detector & Fontin-Regular numeral reader
# ---------------------------------------------------------------------------

def _exerted_badge_detect_pass(b, g, r, min_c, max_c, edge, h, w, *, dimmed=False, hint_frac=None):
    """Run one circular white-disc + fiery-orange-ring detection pass (normal or dimmed slot)."""
    if dimmed:
        white_px = (min_c >= 92) & (max_c >= 118) & ((max_c - min_c) <= 58)
        halo_px = (r >= 102) & ((r - b) >= 24) & (r >= g - 10)
        strict_halo = ((r >= 108) & ((r - b) >= 28) & (r >= g - 8)).astype(np.uint8)
        min_bg = 118.0
        max_chroma = 44.0
        min_w_frac = 0.28
        min_h_frac = 0.42
        min_h_min = 0.24
        min_w_secs = 7
        not_orange = ~((r >= 115) & ((r - b) >= 48) & (g < 130) & (((r - g) >= 16) | (b <= 75)))
    else:
        white_px = (min_c >= 145) & (max_c >= 195) & ((max_c - min_c) <= 95)
        halo_px = (r >= 155) & ((r - b) >= 42) & (r >= g - 16)
        strict_halo = ((r >= 158) & ((r - b) >= 52) & (r >= g - 14)).astype(np.uint8)
        min_bg = 190.0
        max_chroma = 58.0
        min_w_frac = 0.22
        min_h_frac = 0.36
        min_h_min = 0.20
        min_w_secs = 6
        not_orange = ~((r >= 155) & ((r - b) >= 78) & (g < 185) & (((r - g) >= 22) | (b <= 105)))

    if int(white_px.sum()) < max(10, round(edge * edge * 0.02)):
        return None
    if int(halo_px.sum()) < max(14, round(edge * edge * 0.035)):
        return None

    # Measure dark numeral ink via HSV Value (max RGB channel) rather than luma:
    # warm peach/orange inner-rim glow keeps high R (high Value -> zero fake rim ink),
    # while true black Fontin strokes attenuate all three channels equally.
    val_img = max_c.astype(np.float32)
    chroma = max_c - min_c
    xx1 = np.arange(w, dtype=np.float32)
    yy1 = np.arange(h, dtype=np.float32)

    def eval_circle(cx, cy, rad):
        if rad < max(4.5, edge * 0.14) or rad > edge * 0.36:
            return None
        r_lim = rad * 1.56 + 1.0
        x0 = max(0, int(math.floor(cx - r_lim)))
        x1 = min(w, int(math.ceil(cx + r_lim)) + 1)
        y0 = max(0, int(math.floor(cy - r_lim)))
        y1 = min(h, int(math.ceil(cy + r_lim)) + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        dx_v = xx1[x0:x1] - cx
        dy_v = yy1[y0:y1] - cy
        d2 = dy_v[:, None] * dy_v[:, None] + dx_v[None, :] * dx_v[None, :]
        w_sub = white_px[y0:y1, x0:x1]
        inner = d2 <= (rad * 1.00) ** 2
        inner_n = int(inner.sum())
        if inner_n < 16:
            return None
        white_in = inner & w_sub
        w_frac = float(white_in.sum()) / inner_n
        if w_frac < min_w_frac:
            return None

        h_sub = halo_px[y0:y1, x0:x1]
        ring = (d2 >= (rad * 0.88) ** 2) & (d2 <= (rad * 1.56) ** 2)
        ring_n = int(ring.sum())
        if ring_n < 16:
            return None
        h_frac = float((h_sub & ring).sum()) / ring_n
        if h_frac < min_h_frac:
            return None

        ry, rx = np.nonzero(ring)
        r_sec = np.clip(
            ((np.arctan2(dy_v[ry], dx_v[rx]) + np.pi) * (4.0 / np.pi)).astype(np.int32),
            0, 7,
        )
        r_tot = np.bincount(r_sec, minlength=8)
        if int(r_tot.min()) == 0:
            return None
        r_hit = np.bincount(r_sec, weights=h_sub[ry, rx], minlength=8)
        h_min = float((r_hit / r_tot).min())
        if h_min < min_h_min:
            return None

        rim = (d2 >= (rad * 0.45) ** 2) & (d2 <= (rad * 1.02) ** 2)
        my, mx = np.nonzero(rim)
        m_sec = np.clip(
            ((np.arctan2(dy_v[my], dx_v[mx]) + np.pi) * (4.0 / np.pi)).astype(np.int32),
            0, 7,
        )
        m_tot = np.bincount(m_sec, minlength=8)
        m_hit = np.bincount(m_sec, weights=w_sub[my, mx], minlength=8)
        w_secs = int(np.count_nonzero((m_tot > 0) & (m_hit >= 0.12 * m_tot)))
        if w_secs < min_w_secs:
            return None

        v_sub = val_img[y0:y1, x0:x1]
        w_vals = v_sub[white_in]
        k78 = min(w_vals.size - 1, int(round(0.78 * (w_vals.size - 1))))
        bg = float(np.partition(w_vals, k78)[k78])
        if bg < min_bg:
            return None
        c_vals = chroma[y0:y1, x0:x1][white_in]
        k50 = c_vals.size // 2
        chroma_med = float(np.partition(c_vals, k50)[k50])
        if chroma_med > max_chroma:
            return None
        core = d2 <= (rad * 0.94) ** 2
        contrast_floor = max(44.0, (bg - 20.0) * 0.36) if dimmed else max(52.0, (bg - 25.0) * 0.35)
        dark_in = core & not_orange[y0:y1, x0:x1] & ((bg - v_sub) >= contrast_floor)
        if int(dark_in.sum()) < max(4, round(rad * 0.42)):
            return None
        # Penalize white disc spilling outside `rad` so the fit snaps to the true disc boundary
        # instead of shrinking inside the core and clipping descending numerals (3, 5, 7, 9).
        outer_rim = (d2 > (rad * 1.02) ** 2) & (d2 <= (rad * 1.24) ** 2)
        outer_w = float((w_sub & outer_rim).sum()) / max(1, int(outer_rim.sum()))
        score = h_min + 0.60 * w_frac + 0.45 * h_frac + 0.04 * w_secs - 0.30 * outer_w
        return score, cx, cy, rad

    best = None
    # Fast-path: check previously locked badge circle before running floodFill / grid search.
    if hint_frac is not None:
        hcx, hcy, hrad = hint_frac[0] * w, hint_frac[1] * h, hint_frac[2] * edge
        cand = eval_circle(hcx, hcy, hrad)
        if cand is not None:
            best = cand
            for dx_c, dy_c in ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)):
                alt = eval_circle(hcx + dx_c, hcy + dy_c, hrad)
                if alt is not None and alt[0] > best[0]:
                    best = alt

    # Use the orange ring to isolate the disc over bright artwork.
    if best is None:
        seeds = []
        for close_k in (0, 3):
            bar = (
                cv2.morphologyEx(strict_halo, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
                if close_k
                else strict_halo
            )
            pad_bar = cv2.copyMakeBorder(bar, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
            ff = pad_bar.copy()
            cv2.floodFill(ff, None, (0, 0), 2)
            cavities = ((ff[1:-1, 1:-1] == 0) & (bar == 0)).astype(np.uint8)
            n, _labels, stats, centroids = cv2.connectedComponentsWithStats(cavities, connectivity=8)
            for cid in range(1, n):
                bw = int(stats[cid, cv2.CC_STAT_WIDTH])
                bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
                area = int(stats[cid, cv2.CC_STAT_AREA])
                if min(bw, bh) < max(5, round(edge * 0.14)):
                    continue
                if max(bw, bh) > round(edge * 0.72):
                    continue
                if not (0.68 <= bw / max(1, bh) <= 1.45):
                    continue
                r_cav = 0.25 * (bw + bh)
                circ = area / max(1.0, math.pi * r_cav * r_cav)
                if not (0.50 <= circ <= 1.25):
                    continue
                seeds.append((float(centroids[cid][0]), float(centroids[cid][1]), r_cav))

        seen = []
        for cx0, cy0, r_cav in seeds:
            if any(abs(cx0 - sx) < 1.2 and abs(cy0 - sy) < 1.2 and abs(r_cav - sr) < 1.2 for sx, sy, sr in seen):
                continue
            seen.append((cx0, cy0, r_cav))
            # Probe all four radii at the cavity centroid first, then refine (dx, dy) around the winner.
            seed_best = None
            for r_mul in (1.24, 1.38, 1.52, 1.66):
                cand = eval_circle(cx0, cy0, r_cav * r_mul)
                if cand is not None and (seed_best is None or cand[0] > seed_best[0]):
                    seed_best = cand
            if seed_best is not None:
                if best is None or seed_best[0] > best[0]:
                    best = seed_best
                win_rad = seed_best[3]
                for dx_c in (-1.0, 0.0, 1.0):
                    for dy_c in (-1.0, 0.0, 1.0):
                        if dx_c == 0.0 and dy_c == 0.0:
                            continue
                        cand = eval_circle(cx0 + dx_c, cy0 + dy_c, win_rad)
                        if cand is not None and cand[0] > best[0]:
                            best = cand
            else:
                for r_mul in (1.24, 1.38, 1.52, 1.66):
                    rad = r_cav * r_mul
                    for dx_c in (-1.0, 0.0, 1.0):
                        for dy_c in (-1.0, 0.0, 1.0):
                            if dx_c == 0.0 and dy_c == 0.0:
                                continue
                            cand = eval_circle(cx0 + dx_c, cy0 + dy_c, rad)
                            if cand is not None and (best is None or cand[0] > best[0]):
                                best = cand

    # Try multiple radii when the crop clips the outer ring.
    if best is None and not dimmed:
        # Skip the radius search if the center lacks enough white pixels.
        cx_lo, cx_hi = int(w * 0.14), min(w, int(math.ceil(w * 0.86)))
        cy_lo, cy_hi = int(h * 0.18), min(h, int(math.ceil(h * 0.88)))
        min_center_white = max(12, int(math.pi * (edge * 0.21) ** 2 * min_w_frac * 0.80))
        if int(white_px[cy_lo:cy_hi, cx_lo:cx_hi].sum()) >= min_center_white:
            for r_frac in (0.25, 0.21, 0.29):
                rad = edge * r_frac
                for cy_f in (0.44, 0.52, 0.60):
                    for cx_f in (0.40, 0.50, 0.60):
                        cand = eval_circle(w * cx_f, h * cy_f, rad)
                        if cand is not None and (best is None or cand[0] > best[0]):
                            best = cand
            if best is not None:
                _, bcx, bcy, brad = best
                for r_mul in (0.92, 1.00, 1.08):
                    for dx_c in (-1.5, 0.0, 1.5):
                        for dy_c in (-1.5, 0.0, 1.5):
                            cand = eval_circle(bcx + dx_c, bcy + dy_c, brad * r_mul)
                            if cand is not None and cand[0] > best[0]:
                                best = cand

    if best is None:
        return None

    _, cx, cy, rad = best
    dx_full = xx1 - cx
    dy_full = yy1 - cy
    d2 = dy_full[:, None] * dy_full[:, None] + dx_full[None, :] * dx_full[None, :]
    inner = d2 <= (rad * 1.00) ** 2
    white_in = inner & white_px
    if not white_in.any():
        return None

    disc_zone = d2 <= (rad * 1.12) ** 2
    if dimmed:
        white_ext = disc_zone & (min_c >= 88) & (max_c >= 112) & ((max_c - min_c) <= 65)
    else:
        white_ext = disc_zone & (min_c >= 135) & (max_c >= 188) & ((max_c - min_c) <= 105)
    k = max(3, int(round(rad * 0.56)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    disc_filled = cv2.morphologyEx(white_ext.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
    disc_filled &= disc_zone
    if int(disc_filled.sum()) < max(16, round(math.pi * rad * rad * 0.45)):
        return None

    # Allow core_zone up to rad*1.04 (bounded by disc_filled & not_orange) so descending
    # numerals (3, 5, 7, 9) never lose their bottom hook near the lower rim of the white disc.
    core_zone = d2 <= (rad * 1.04) ** 2
    w_vals = val_img[white_in]
    k78 = min(w_vals.size - 1, int(round(0.78 * (w_vals.size - 1))))
    bg_level = float(np.partition(w_vals, k78)[k78])
    if bg_level < min_bg - 2.0:
        return None
    denom = max(62.0, bg_level - 20.0) if dimmed else max(78.0, bg_level - 25.0)
    raw_ink = np.clip((bg_level - val_img) * (255.0 / denom), 0.0, 255.0).astype(np.uint8)
    ink = np.zeros((h, w), dtype=np.uint8)
    valid_ink = disc_filled & core_zone & not_orange
    ink[valid_ink] = raw_ink[valid_ink]

    # Hysteresis ink cleanup: keep weak curves connected to strong central strokes, drop rim noise.
    strong = (ink >= 88).astype(np.uint8)
    weak = (ink >= 45).astype(np.uint8)
    if int(strong.sum()) < max(4, round(rad * 0.42)):
        return None
    inner_seed_zone = d2 <= (rad * 0.85) ** 2
    n_w, lbl_w, _, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    clean_ink = np.zeros_like(ink)
    for cid in range(1, n_w):
        cmask = lbl_w == cid
        if np.any(cmask & (strong > 0) & inner_seed_zone):
            clean_ink[cmask] = ink[cmask]
    if int((clean_ink >= 80).sum()) < max(4, round(rad * 0.42)):
        return None
    return clean_ink, (cx, cy), rad * 4.0, (cx / float(w), cy / float(h), rad / float(edge))


def _exerted_badge_ink_and_center(crop, *, hint_frac=None):
    """Detect the centered white disc and fiery orange ring of an active PoE2 Warcry exerted badge."""
    if crop is None or crop.ndim != 3 or crop.shape[2] < 3:
        return None
    h, w = crop.shape[:2]
    edge = min(h, w)
    if edge < 16:
        return None
    # Normalize sub-1080p crops (e.g. 720p / 900p padded crops) up to ~1080p pixel scale so thin
    # Fontin strokes (like the waist of '3') never break into tiny fragments.
    if edge < 52:
        scale = 54.0 / float(edge)
        crop = cv2.resize(
            crop,
            (max(52, round(w * scale)), max(52, round(h * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
        h, w = crop.shape[:2]
        edge = min(h, w)

    bgr = crop[:, :, :3]
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)
    min_c = np.minimum(np.minimum(b, g), r)
    max_c = np.maximum(np.maximum(b, g), r)

    result = _exerted_badge_detect_pass(b, g, r, min_c, max_c, edge, h, w, dimmed=False, hint_frac=hint_frac)
    if result is not None:
        return result
    # Fast-path guard: only attempt the dimmed-badge pass when the slot itself is genuinely dimmed
    # (e.g. uncastable / low life / low mana), avoiding extra work on normal bright idle icons.
    if int((max_c >= 195).sum()) >= max(16, round(edge * edge * 0.12)):
        return None
    return _exerted_badge_detect_pass(b, g, r, min_c, max_c, edge, h, w, dimmed=True, hint_frac=hint_frac)


# Compact hex-encoded 12x18 Fontin-Regular digit templates (0-9) at PoE2 HUD sizes (15pt, 17pt, 21pt).
_EXERTED_FONTIN_SPECS = (
    (
        (0.800, '00026accc520001568aab741013d83049fa4036b62035eb706b840000edc17e530000bce28f4200009cf49f3100007bf4af2100006bf5af3200005af4af4200006af39f5300007ae29f7400008ac18ea50000ba806bd83012d84048fa4024e81012abc9994200008becba210'),
        (0.400, '000111666000222444888000999ffffff222777cccfff222555777fff222222666fff222000555fff222000555fff222000555fff222000555fff222000555fff222000555fff222000555fff222000555fff222000555fff222000555fff222000555fff333000555fff333'),
        (0.667, '33bbccbb330033bbccbb3300bb7700aaee00bb7700aaee0011000055ff2211000055ff2200000077ee0000000077ee00000000cc7700000000cc7700000066cc0000000066cc00000022dd2200000022dd22000011bb3300000011bb33000000bbddcccccc66bbddcccccc66'),
        (0.455, '559ccccbb8338899988aa977ee843008abee553110057aff2210000569ee00000009ca770001266ab84400114ccaa6110000155bdb990000022acccc000000057aff000000056aff0000000459ff000000089bcc00001229ba990012399de922778888866411ccccb8821100'),
        (0.636, '000000153100000003496100000008af921000023acf921000035bcf92100017c77f92100147a67f92100287756f921014c6246f921036c6046f92109883046f9210cba7589fb744edbaabcfdb873333368fa4211111157fa3100000046f92100000046fa3100000046fa310'),
        (0.545, '44ddcccccc8844ee8877775555ff2200000055ff2200000055ff3311000055ffbb770000339999bb4400002277ff9900000011aaee0000000099ff0000000066ff2200000066ff1100000066ff00000000aabb00000022cc8800002299ee220044888866110077bb88110000'),
        (0.700, '00023acdcc98001359aaa9870139e64000220269b420001103b98100000014da8668763115fb89adca4236f952248dba47f941027dcc58f8300037df47f8300037df47f9410025cf36fa610026ce15fb810036bd04cbb210499903acd3105b860127bbb987310016addc9620'),
        (0.600, '33aacccccccc33889999ccbb00000000cc8800000011dd6600000033ff2200000077cc1100000099aa00000011dd5500000011ee4400000066cc0000000088bb00000000dd6600000022dd3300000044ee0000000088aa00000000aa8800000022bb2200000022cc11000000'),
        (0.600, '0044ccccdd550066aaaacc7722ff440088ff33ff440077ee44ff440066ee22eeaa22998811dddd33bb440044dddd66110022ddff55000066aabbff5500779999ee7711ee4411ccee22ff3300aaee44ff330066ff33ff550088dd22ff660099bb0088ccaaaa330077ddccaa11'),
        (0.636, '00046bcca720013677899a420289a1149f8514d851016ca925f830005bbb47f8300038df47f9410037df47f9510036cf15eca20037df14ccb42247df0138ccc999df0024555469cd0000000049bc000000016d97011000137d752242012bbb30126778897510028abcc85100'),
    ),
    (
        (0.727, '00069cecb210024888abc63005ab6138ee8138d420148fa65af210035fc8abc000001edcccc000000ddddcb000000cdeedb000000bdffdb000000bdfedc000000bceddd000000cccdee000000dca9cf520012fa57bf741035e9428ed8216ba50147cba889420023cdfca7000'),
        (0.364, '000000555333222555888555666dddfffaaa777888fffaaa777555fffaaa000000fffaaa000000fffaaa000000fffaaa000000fffaaa000000fffaaa000000fffaaa000000fffaaa000000fffaaa000000fffaaa000000fffaaa000000fffaaa000000fffbbb000000fffbbb'),
        (0.636, '35bcdcb7400078ca9aaa6200eed6168fb5108873025fc8205542013fc9300000003fc9300000014fc7200000035fb5200000068e9100000008ad700000012de7400000046cc320000006acb00000026ae5300000138ac320000047e941000000abfca9998853eefedddddd75'),
        (0.500, '44bbddcc770099997799bb33ee770066ff6644110011ff9922000033ff6600000055ee33000055cc3300000066dd7700000088eebb1100000055ff7700000033ff8800000011ffaa00000011ff9900000044ff6600000077ff33002299ff7700668899993300dddd99330000'),
        (0.692, '0000001331000000015a72000000048fa300000018dfa300000078afa3000001a67fa3000013c45fa300004b625fa300026d215fa300048b005fa30007a7005fa3002bebaacfdb841687669fc8520222227fb5100000005fa3000000005fb4000000003a8300000000132100'),
        (0.500, '00ddddddddcc00ee7777776600ff0000000000ff0000000000ff3322000000ff66440000006688eecc1100334499ee5500000044ff9900000000ccdd00000000bbee00000000bbff00000000ccdd00000022ee9900000033ff66002266eeaa00227788aa550033ccbb550000'),
        (0.583, '00035cdedc860137a9877666027be640015626f95100000058f8300000008af600000000ccca7bcdb931dcc8567abc74edc62017bfa8fdb500006eddedb500005cdeedb500005bdecde600005bcdabe710005cbb8af820005da926fca2149e52139bb87889310149dedc8310'),
        (0.583, '57dddddddda936cdeeedee9814bdeffeef96000000038e51000000168c400000001999300000013f93100000035d81000000067c700000000bc6300000012cc3200000024dc000000006a97000000018d65000000029f4200000028ab200000014b97100000025e841000000'),
        (0.583, '026adddc831024a99779872047f951169c409bf710016e409af941026c408afb71036a3025def98a7210138becba61000129dfea61000399abbfec4146b8556cdd8579e6002acfbadcb500006deeedb500005cdeedb500005bcdacf941159f8567ca97789953139ceddb8410'),
        (0.583, '0137bddc84101498777ba93136f9412ace52bbb500027fa8dcb500017ebafdb500006dccedd600005bdebce830005bde9bfa61015bef13acdcb79cee025676548ddd000000006ecc000000028fa8000000159f8500000019bf628621057fb6205677799a731036bcdcb63000'),
    ),
    (
        (0.769, '00149cec83000169968cc94004ab724add810ad80002afd35da400007de88e9300005bebbe82000039fddf71000028feef71000017ffff71000017feef82000017fedf93000028ebbeb5000039e89ed700005bd54dfa20008da019dd9327ca40059cc86996100049dfd94100'),
        (0.462, '000044bbcc002288bbddee1133bbddffff11338855ffff11001111ffff11000000ffff11000000ffff11000000ffff11000000ffff11000000ffff11000000ffff11000000ffff11000000ffff11000000ffff11000000ffff11000000ffff11000000ffff22000000ffff33'),
        (0.615, '158cdec960008aca97ccc420cdf7529cf940cde11039fe7022200018ff8000000018fe7000000018fd700000004af9500000009cf420000011cdd210000024fca00000006ce8200000059e951000001ace420000036fb700000038da621111128bfb96666666efffffffffda'),
        (0.571, '0119bdddc740059da768bda706bb73246fdc049630011ffe000000012fed000000048ea500000168b852000012ace631000013adfd83000013adfd83000000023fee000000011fff000000001fff000000023fec00000005afb60001248adb62124578ccb53028efee963000'),
        (0.562, '0000000131000000014bd510000005aef610000049def6100001a9bef6100014d67ff610014b935ff610037e215ff61008ba005ff6104bb3005ff610ac80005ff610edc888bffb99988777affa762222227ff7310000005ff6100000005ff6100000005ee610000000255210'),
        (0.500, '25eeeeeeeeed26f95555554436f71111110036f60000000036f60000000036fcb996410013888abca8310123479eee740000002acfba0000002acfba000000017fff000000017fff000000027fee000000159fcb0000013cdf741123489ec94134689ccb831079edc9721000'),
        (0.643, '00007adfec830038ca865689037db631124707be410000002beb000000007cc700000000adc556786420cec679acc951dec74347ffc5dec74347ffc5efb200004bfeefb300002bfeceb400001afeadc700002beb5cec00006cc629de5322ac92059db767c9500038deec7200'),
        (0.600, '3aeeeeeeeea416bdffeeeea102456666ec8000000013e94000000027e6100000004cc4000000027f5200000005ae1000000019ca000000003bc6000000008ca200000000db7000000014f83000000039e5100000015da3000000038f5200000006ac10000000155300000000'),
        (0.571, '023acdfed84148ca8569cda78cf641258fdcdef210012ffeeff420012fdcbdfc72036e945aeec957a841159eeebbb210001cdffc9000001cdffc900038d8528cfea67bf52037cfdbcef210036ffefff110001fffdef420013fdcacf952258fb759dd9669cb62037defeca210'),
        (0.600, '0025bddd7200059c657bd94039b92124ed917cb40000beb4ceb200008dd8efa100005cebefb300003bedcec600002bfe8deb21003bfe39de86555cfe048ccba96ced000010005ceb000000008dd800000000ceb300000014ed814310025ae940875337aea41039dffec91000'),
    ),
)

_EXERTED_FONTIN_CACHE = None


def _exerted_fontin_templates():
    """Decode and cache the embedded Fontin-Regular digit templates and normalized correlation vectors."""
    global _EXERTED_FONTIN_CACHE
    if _EXERTED_FONTIN_CACHE is None:
        variants = []
        for group in _EXERTED_FONTIN_SPECS:
            shapes = []
            aspects = []
            for aspect, encoded in group:
                arr = np.fromiter((int(ch, 16) for ch in encoded), dtype=np.float32, count=18 * 12).reshape(18, 12) / 15.0
                shapes.append(arr)
                aspects.append(aspect)
            tmpls = np.stack(shapes)
            centered = tmpls - tmpls.mean(axis=(1, 2), keepdims=True)
            norms = np.maximum(1e-5, np.linalg.norm(centered, axis=(1, 2)))
            variants.append((tmpls, np.array(aspects, dtype=np.float32), centered, norms))
        _EXERTED_FONTIN_CACHE = tuple(variants)
    return _EXERTED_FONTIN_CACHE


def _score_exerted_fontin_glyph(glyph):
    """Score a single trimmed dark-ink glyph against the PoE2 Fontin-Regular digit templates."""
    if glyph is None:
        return None
    gh, gw = glyph.shape
    ratio = gw / max(1, gh)
    if not (0.18 <= ratio <= 1.00):
        return None
    peak = float(glyph.max())
    if peak < 110.0:
        return None
    tmpls_all = _exerted_fontin_templates()

    def eval_patch(patch):
        ph, pw = patch.shape
        if ph < 4 or pw < 2:
            return None
        pratio = pw / max(1, ph)
        if not (0.18 <= pratio <= 1.00):
            return None
        ppeak = float(patch.max())
        if ppeak < 110.0:
            return None
        norm = np.clip((patch.astype(np.float32) - 32.0) / max(80.0, ppeak - 32.0), 0.0, 1.0)
        shape0 = cv2.resize(norm, (12, 18), interpolation=cv2.INTER_AREA)
        # Allow +/-1 column alignment on the 12x18 grid so soft subpixel AA/cubic blur flanks
        # cannot shift a thin curve (like '3') off its template onto '1', while penalizing bold
        # ink falling inside strictly-empty template regions via squared excess error.
        shifts = [(0.0, shape0)]
        for dx in (-1, 1):
            shifted = np.zeros_like(shape0)
            if dx > 0:
                shifted[:, 1:] = shape0[:, :-1]
            else:
                shifted[:, :-1] = shape0[:, 1:]
            shifts.append((0.02, shifted))
        best_scores = None
        for shift_pen, shape in shifts:
            sc = shape - shape.mean()
            snorm = max(1e-5, float(np.linalg.norm(sc)))
            for tmpls, aspects, centered, norms in tmpls_all:
                l1 = np.abs(tmpls - shape).mean(axis=(1, 2))
                corr = (centered * sc[None, :, :]).sum(axis=(1, 2)) / (norms * snorm)
                excess = np.maximum(0.0, shape[None, :, :] - tmpls - 0.15)
                ex_pen = (excess * excess).mean(axis=(1, 2))
                scores = (
                    0.40 * l1
                    + 0.40 * (1.0 - np.clip(corr, -1.0, 1.0))
                    + 0.70 * ex_pen
                    + 0.22 * np.abs(aspects - pratio)
                    + shift_pen
                )
                best_scores = scores if best_scores is None else np.minimum(best_scores, scores)
        order = np.argsort(best_scores)
        best_d = int(order[0])
        best_s = float(best_scores[best_d])
        second_s = float(best_scores[order[1]])
        return best_d, best_s, second_s - best_s

    res = eval_patch(glyph)
    if res is None:
        return None
    # Guard against a single weak anti-aliased rim row at top or bottom shifting vertical alignment.
    if gh >= 10:
        if float(glyph[0].max()) < peak * 0.55:
            alt = eval_patch(glyph[1:, :])
            if alt is not None and alt[1] < res[1] - 0.02:
                res = alt
        if float(glyph[-1].max()) < peak * 0.55:
            alt = eval_patch(glyph[:-1, :])
            if alt is not None and alt[1] < res[1] - 0.02:
                res = alt
    return res


def _read_exerted_digits_from_ink(ink, edge, center=None):
    """Read 1-2 Fontin numerals from the inverted white-disc ink image, filtering rim specks via CCs."""
    h_img, w_img = ink.shape
    cx, cy = center if center is not None else (w_img * 0.50, h_img * 0.54)
    binary = (ink >= 80).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_h = max(5, round(edge * 0.16))
    max_h = round(edge * 0.52)
    max_w = round(edge * 0.54)

    # Collect raw central ink fragments first so vertically-split digits (e.g. thin waist of '3')
    # can be merged back into a single digit column before enforcing full height bounds.
    raw = []
    for cid in range(1, n):
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = int(stats[cid, cv2.CC_STAT_AREA])
        ccx, ccy = float(centroids[cid][0]), float(centroids[cid][1])
        if bh > max_h or bw > max_w or area < 3 or bh < 2:
            continue
        if abs(ccx - cx) > edge * 0.24 or abs(ccy - cy) > edge * 0.24:
            continue
        if int(ink[labels == cid].max()) < 110:
            continue
        raw.append([x, y, x + bw, y + bh, [cid], area])
    if not raw:
        return None

    raw.sort(key=lambda item: item[0])
    groups = []
    for frag in raw:
        fx0, fy0, fx1, fy1, fcids, farea = frag
        merged_into = None
        for grp in groups:
            gx0, gy0, gx1, gy1, _, _ = grp
            overlap = min(fx1, gx1) - max(fx0, gx0)
            min_w = max(1, min(fx1 - fx0, gx1 - gx0))
            if overlap >= max(1, round(min_w * 0.35)):
                ny0, ny1 = min(fy0, gy0), max(fy1, gy1)
                nx0, nx1 = min(fx0, gx0), max(fx1, gx1)
                if (ny1 - ny0) <= max_h and (nx1 - nx0) <= max_w:
                    merged_into = grp
                    break
        if merged_into is not None:
            merged_into[0] = min(merged_into[0], fx0)
            merged_into[1] = min(merged_into[1], fy0)
            merged_into[2] = max(merged_into[2], fx1)
            merged_into[3] = max(merged_into[3], fy1)
            merged_into[4].extend(fcids)
            merged_into[5] += farea
        else:
            groups.append(frag)

    comps = []
    for x0, y0, x1, y1, cids, area in groups:
        bw, bh = x1 - x0, y1 - y0
        gcx, gcy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if bh < min_h or bh > max_h or bw > max_w or area < max(5, round(bh * 0.80)):
            continue
        if abs(gcx - cx) > edge * 0.23 or abs(gcy - cy) > edge * 0.22:
            continue
        comps.append((x0, y0, x1, y1, tuple(cids), area))
    if not comps:
        return None
    comps.sort(key=lambda item: item[0])
    if len(comps) > 2:
        comps.sort(key=lambda item: item[5], reverse=True)
        comps = sorted(comps[:2], key=lambda item: item[0])

    clean_mask = np.zeros(ink.shape, dtype=np.uint8)
    for _, _, _, _, cids, _ in comps:
        for cid in cids:
            clean_mask[labels == cid] = 1
    clean_mask = cv2.dilate(clean_mask, np.ones((3, 3), np.uint8), iterations=1)
    clean_ink = np.where(clean_mask > 0, ink, 0).astype(np.uint8)

    # Preserve horizontal 1px anti-aliased flanks (important for slim Fontin '1') while keeping
    # vertical bounds locked strictly to strong-stroke rows so faint top/bottom rim pixels never
    # shift descending digits like '3' or '5' downward.
    def crop_trim(x0, y0, x1, y1):
        px0, px1 = max(0, x0 - 1), min(w_img, x1 + 1)
        sub = clean_ink[y0:y1, px0:px1]
        ys, xs = np.where(sub >= 64)
        if xs.size == 0:
            return None
        return sub[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]

    candidates = []
    if len(comps) == 2:
        c1, c2 = comps
        h1, h2 = c1[3] - c1[1], c2[3] - c2[1]
        if abs(c1[1] - c2[1]) <= max(3, round(edge * 0.14)) and min(h1, h2) >= 0.65 * max(h1, h2):
            r1 = _score_exerted_fontin_glyph(crop_trim(*c1[:4]))
            r2 = _score_exerted_fontin_glyph(crop_trim(*c2[:4]))
            if r1 is not None and r2 is not None:
                val = r1[0] * 10 + r2[0]
                if 10 <= val <= 30 and max(r1[1], r2[1]) <= 0.34:
                    candidates.append((0.5 * (r1[1] + r2[1]), val))

    x0 = min(c[0] for c in comps)
    y0 = min(c[1] for c in comps)
    x1 = max(c[2] for c in comps)
    y1 = max(c[3] for c in comps)
    merged = crop_trim(x0, y0, x1, y1)
    if merged is not None:
        single = _score_exerted_fontin_glyph(merged)
        if single is not None:
            d, sc, margin = single
            if d > 0 and sc <= 0.34 and (margin >= 0.03 or sc <= 0.22):
                candidates.append((sc - 0.02, d))

        mh, mw = merged.shape
        if len(comps) == 1 and mw >= max(7, round(mh * 0.72)):
            col_max = merged.max(axis=0)
            best_split = None
            for frac in (0.48, 0.58, 0.68, 0.78):
                thr = max(70, round(int(merged.max()) * frac))
                cols = np.flatnonzero(col_max >= thr)
                if cols.size < 2:
                    continue
                for gap in np.flatnonzero(np.diff(cols) > 1):
                    cut = int((cols[gap] + 1 + cols[gap + 1]) // 2)
                    if cut <= 1 or cut >= mw - 1:
                        continue
                    lsub, rsub = merged[:, :cut], merged[:, cut:]
                    ly, lx = np.where(lsub >= 64)
                    ry, rx = np.where(rsub >= 64)
                    if lx.size == 0 or rx.size == 0:
                        continue
                    r1 = _score_exerted_fontin_glyph(
                        lsub[int(ly.min()):int(ly.max()) + 1, int(lx.min()):int(lx.max()) + 1]
                    )
                    r2 = _score_exerted_fontin_glyph(
                        rsub[int(ry.min()):int(ry.max()) + 1, int(rx.min()):int(rx.max()) + 1]
                    )
                    if r1 is None or r2 is None:
                        continue
                    val = r1[0] * 10 + r2[0]
                    if 10 <= val <= 30 and max(r1[1], r2[1]) <= 0.34:
                        avg_s = 0.5 * (r1[1] + r2[1])
                        if best_split is None or avg_s < best_split[0]:
                            best_split = (avg_s, val)
            if best_split is not None:
                candidates.append(best_split)

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _exerted_read_in_crop_with_meta(crop, *, ocr=None, hint_frac=None):
    """Detect active exerted badge and read its count; returns (badge_present, value, circle_frac)."""
    if crop is None or crop.ndim != 3 or crop.shape[2] < 3:
        return False, None, None
    found = _exerted_badge_ink_and_center(crop, hint_frac=hint_frac)
    if found is None:
        return False, None, None
    ink, center, badge_edge, circle_frac = found
    value = _read_exerted_digits_from_ink(ink, badge_edge, center=center)
    if value is None and hint_frac is not None:
        # If the fast-path hint circle failed digit decoding, fall back once to full localization.
        found_full = _exerted_badge_ink_and_center(crop, hint_frac=None)
        if found_full is not None:
            ink2, center2, badge_edge2, circle_frac2 = found_full
            val2 = _read_exerted_digits_from_ink(ink2, badge_edge2, center=center2)
            if val2 is not None:
                return True, val2, circle_frac2
            ink, center, badge_edge, circle_frac = ink2, center2, badge_edge2, circle_frac2
    if value is not None:
        return True, value, circle_frac
    if ocr is not None:
        ys, xs = np.where(ink >= 70)
        if xs.size:
            pad = max(2, round(badge_edge * 0.08))
            y0, y1 = max(0, int(ys.min()) - pad), min(ink.shape[0], int(ys.max()) + 1 + pad)
            x0, x1 = max(0, int(xs.min()) - pad), min(ink.shape[1], int(xs.max()) + 1 + pad)
            sub = 255 - ink[y0:y1, x0:x1]
            up = cv2.resize(sub, (max(24, (x1 - x0) * 4), max(24, (y1 - y0) * 4)), interpolation=cv2.INTER_CUBIC)
            padded = cv2.copyMakeBorder(up, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=255)
            try:
                reads = ocr.readtext(padded, detail=1, paragraph=False, allowlist="0123456789")
            except Exception:
                reads = ()
            for _bbox, raw, conf in sorted(reads, key=lambda r: float(r[2]), reverse=True):
                digits = "".join(ch for ch in str(raw) if ch.isdigit())
                if digits and float(conf) >= 0.45:
                    num = int(digits)
                    if 1 <= num <= 30:
                        return True, num, circle_frac
    return True, None, circle_frac


def _exerted_read_in_crop(crop, *, ocr=None):
    """Detect active exerted badge and read its count; returns (badge_present, value)."""
    badge_present, value, _ = _exerted_read_in_crop_with_meta(crop, ocr=ocr)
    return badge_present, value


def _exerted_count_in_crop(crop, *, ocr=None):
    """Detect the exerted attack count inside the white circle of an active Warcry skill icon."""
    return _exerted_read_in_crop(crop, ocr=ocr)[1]


class _SkillExertedTracker:
    """Per-slot temporal stabilizer: 2-frame debounce + holds value during brief unreadable cast flashes."""

    def __init__(self, confirm_frames=2, hold_flash_frames=12):
        self.confirm_frames = max(1, int(confirm_frames))
        self.hold_flash_frames = max(0, int(hold_flash_frames))
        self.reset()

    def reset(self):
        self.stable = None
        self.cand = None
        self.cand_n = 0
        self.ambiguous_frames = 0

    def update(self, badge_present, value):
        if badge_present and value is None and self.stable is not None:
            self.ambiguous_frames += 1
            if self.ambiguous_frames <= self.hold_flash_frames:
                self.cand = None
                self.cand_n = 0
                return self.stable
        else:
            self.ambiguous_frames = 0

        if value == self.stable:
            self.cand = None
            self.cand_n = 0
            return self.stable
        if value == self.cand:
            self.cand_n += 1
        else:
            self.cand = value
            self.cand_n = 1
        if self.cand_n >= self.confirm_frames:
            self.stable = self.cand
            self.cand = None
            self.cand_n = 0
        return self.stable


def _skill_exerted_in_frame(frame, warcry_boxes, origin, trackers=None, cache=None, ocr=None):
    """Read active exerted attack counts for each configured Warcry skill slot."""
    if frame is None or not warcry_boxes:
        if trackers is not None:
            trackers.clear()
        if cache is not None:
            cache.clear()
        return {}
    fh, fw = frame.shape[:2]
    ox, oy = origin
    exerted = {}
    active_ids = set(warcry_boxes)
    if trackers is not None:
        for stale in tuple(trackers):
            if stale not in active_ids:
                del trackers[stale]
    if cache is not None:
        for stale in tuple(cache):
            if stale not in active_ids:
                del cache[stale]
    frame_seen = {}
    for slot_id, (left, top, right, bottom) in warcry_boxes.items():
        x0, y0, x1, y1 = left - ox, top - oy, right - ox, bottom - oy
        bw, bh = x1 - x0, y1 - y0
        if bw < 16 or bh < 16 or x1 <= 0 or y1 <= 0 or x0 >= fw or y0 >= fh:
            continue
        pad = max(4, round(min(bw, bh) * 0.14))
        px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
        px1, py1 = min(fw, x1 + pad), min(fh, y1 + pad)
        ch, cw = py1 - py0, px1 - px0
        if min(cw, ch) < 16:
            continue
        crop = frame[py0:py1, px0:px1, :3]
        # Inner unpadded slot ROI avoids outer bezel/neighbor shimmer invalidating cache.
        ix0, iy0 = max(0, x0 - px0), max(0, y0 - py0)
        ix1, iy1 = min(cw, x1 - px0), min(ch, y1 - py0)
        hit = False
        hint_frac = None
        if cache is not None:
            previous = cache.get(slot_id)
            if previous is not None:
                prev_roi_box, prev_sig, prev_res, prev_hint = previous
                rx0, ry0, rx1, ry1 = prev_roi_box
                if rx1 <= cw and ry1 <= ch and rx0 < rx1 and ry0 < ry1:
                    roi_patch = crop[ry0:ry1, rx0:rx1]
                    if (roi_patch.shape[1], roi_patch.shape[0], roi_patch.tobytes()) == prev_sig:
                        badge_present, value = prev_res
                        hit = True
                hint_frac = prev_hint
        if not hit:
            inner_patch = crop[iy0:iy1, ix0:ix1] if (ix1 > ix0 and iy1 > iy0) else crop
            dedup_key = (cw, ch, inner_patch.tobytes())
            if dedup_key in frame_seen:
                badge_present, value, circle_frac = frame_seen[dedup_key]
            else:
                badge_present, value, circle_frac = _exerted_read_in_crop_with_meta(
                    crop, ocr=ocr, hint_frac=hint_frac,
                )
                frame_seen[dedup_key] = (badge_present, value, circle_frac)
            if cache is not None:
                if badge_present and circle_frac is not None:
                    # Key active badges on the tight central disc ROI so outer radial cooldown
                    # swipes never bust the cache while the exerted count sits unchanged.
                    edge_c = min(cw, ch)
                    cx_c = circle_frac[0] * cw
                    cy_c = circle_frac[1] * ch
                    rad_c = circle_frac[2] * edge_c * 1.18
                    dx0 = max(0, int(math.floor(cx_c - rad_c)))
                    dy0 = max(0, int(math.floor(cy_c - rad_c)))
                    dx1 = min(cw, int(math.ceil(cx_c + rad_c)))
                    dy1 = min(ch, int(math.ceil(cy_c + rad_c)))
                    if (dx1 - dx0) >= 8 and (dy1 - dy0) >= 8:
                        roi_box = (dx0, dy0, dx1, dy1)
                    else:
                        roi_box = (ix0, iy0, ix1, iy1)
                    roi_patch = crop[roi_box[1]:roi_box[3], roi_box[0]:roi_box[2]]
                    cache[slot_id] = (
                        roi_box,
                        (roi_patch.shape[1], roi_patch.shape[0], roi_patch.tobytes()),
                        (badge_present, value),
                        circle_frac,
                    )
                else:
                    roi_box = (ix0, iy0, ix1, iy1) if (ix1 > ix0 and iy1 > iy0) else (0, 0, cw, ch)
                    roi_patch = crop[roi_box[1]:roi_box[3], roi_box[0]:roi_box[2]]
                    cache[slot_id] = (
                        roi_box,
                        (roi_patch.shape[1], roi_patch.shape[0], roi_patch.tobytes()),
                        (badge_present, value),
                        None,
                    )
        if trackers is not None:
            tracker = trackers.get(slot_id)
            if tracker is None:
                tracker = _SkillExertedTracker()
                trackers[slot_id] = tracker
            value = tracker.update(badge_present, value)
        if value is not None:
            exerted[slot_id] = value
    return exerted


class _SkillDarkness(NamedTuple):
    brightness: float
    threshold: float
    minimum_drop: float
    ready_art: tuple[tuple[int, ...], ...]


class _SkillSwipeTracker:
    """Measures how much of a calibrated icon is under a radial shade."""

    _swipe_grace = 0.30
    _cast_shade_grace = 0.75
    _early_ready_tolerance = 0.15

    def __init__(self, width, height, profile=None, *, warcry=False):
        self.warcry = warcry
        cx, cy = (width - 1) / 2, (height - 1) / 2
        # The warcry badge can reach the inner samples as its ring animates.
        radii = (0.82, 0.86, 0.90, 0.94) if warcry else CD_SAMPLE_RADII
        sectors = []
        for i in range(CD_SCAN_SECTORS):
            angle = math.tau * (i + 0.5) / CD_SCAN_SECTORS
            dx, dy = math.sin(angle), -math.cos(angle)
            extent = max(abs(dx), abs(dy))
            # Place samples along the square edge so central charge and effect badges stay outside the swipe read.
            dx, dy = dx * cx / extent, dy * cy / extent
            sectors.append(tuple((round(cy + dy * r), round(cx + dx * r)) for r in radii))
        self.sample_rows, self.sample_cols = np.asarray(sectors).transpose(2, 0, 1)
        self._set_reference(profile)
        self.reset_cooldown()

    def reset_cooldown(self):
        """Clear the running timer and swipe without replacing the ready artwork."""
        self.timer_end = 0.0
        self.swipe_end = None
        self.fraction = 0.0
        self.sample_time = 0.0
        self.ready_time = None
        self.shaded_since = None
        self.clear_at = None
        self.last_clear_time = -math.inf
        self.restart_sample = None
        self.warcry_swipe_candidate = None
        self.duration = None
        self.dynamic_timer = None
        self.startup_swipe = None
        self.swipe_history = deque()
        self.glow_until = 0.0
        self.last_samples = None
        self.last_sample_change = 0.0
        self.last_observed_swipe = None

    @property
    def ready_art(self):
        if self._ready_art_tuple is None and self._ready_f64 is not None:
            src = self._ready_u8 if self._ready_u8 is not None else self._ready_f64.astype(np.int32)
            self._ready_art_tuple = tuple(map(tuple, src.tolist()))
        return self._ready_art_tuple

    @ready_art.setter
    def ready_art(self, value):
        if value is None:
            self._ready_u8 = None
            self._ready_f64 = None
            self._ready_art_tuple = None
        elif isinstance(value, np.ndarray):
            if (value.dtype == np.uint8 and self._ready_u8 is not None
                    and value.shape == self._ready_u8.shape and np.array_equal(value, self._ready_u8)):
                return
            self._ready_u8 = value if value.dtype == np.uint8 else None
            self._ready_f64 = value.astype(np.float64, copy=False)
            self._ready_art_tuple = None
        else:
            self._ready_art_tuple = value
            self._ready_f64 = np.asarray(value, dtype=np.float64)
            self._ready_u8 = None

    def _set_reference(self, profile):
        threshold = profile.threshold if profile else CD_FALLBACK_THRESHOLD
        self.shade_cutoff = min(0.85, threshold + 0.06)
        self.minimum_drop = profile.minimum_drop if profile else 8.0
        self._ready_u8 = None
        self._ready_f64 = None
        self._ready_art_tuple = None
        self.ready_art = profile.ready_art if profile else None

    def calibrate(self, crops, previous=None):
        if not crops:
            self._set_reference(previous)
            return previous

        values = [_skill_artwork_values(icon) for icon in crops]
        levels = [float(np.minimum(pixels, CD_BRIGHTNESS_CAP).mean()) for pixels in values]
        if max(levels) <= CD_MIN_READY_BRIGHTNESS:
            return None

        # Use the full edge to pick a ready frame, including when the core is uncovered.
        edge_samples = [self._sample(icon, 0, 0) for icon in crops]
        candidates = sorted((np.mean(samples), index) for index, samples in enumerate(edge_samples)
                            if levels[index] > CD_MIN_READY_BRIGHTNESS)
        steady = [index for level, index in candidates if candidates[-1][0] - level <= 8.0]
        index = steady[len(steady) // 2]
        brightness = levels[index]
        samples = edge_samples[index]
        if previous is not None and brightness < previous.brightness - previous.minimum_drop:
            ready = np.asarray(previous.ready_art, dtype=np.float32)
            eligible = ready >= 2 * previous.minimum_drop
            if np.count_nonzero(eligible) >= ready.size // 2:
                ratios = np.asarray(samples, dtype=np.float32)[eligible] / ready[eligible]
                shade = np.median(ratios)
                same_art = np.mean((np.abs(ratios - shade) <= 0.14) | (np.abs(ratios - 1) <= 0.14))
                if same_art >= 0.80:
                    self._set_reference(previous)
                    return previous

        # Allow for capture variation and clipping of bright artwork in the whole-icon detector.
        minimum_drop = min(14.0, max(6.0, 1.6 * np.ptp([levels[i] for i in steady])))
        shaded = float(np.minimum(values[index] * 0.60, CD_BRIGHTNESS_CAP).mean())
        margin = max(minimum_drop, (brightness - shaded) * 0.55)
        threshold = min(0.88, max(0.60, 1.0 - margin / brightness))
        profile = _SkillDarkness(brightness, threshold, minimum_drop, samples)
        self._set_reference(profile)
        return profile

    def _sample_array(self, frame, x, y):
        if x >= 0 and y >= 0:
            return frame[y:, x:, :3][self.sample_rows, self.sample_cols].max(axis=2)
        return frame[y + self.sample_rows, x + self.sample_cols, :3].max(axis=2)

    def _sample(self, frame, x, y):
        return tuple(map(tuple, self._sample_array(frame, x, y).tolist()))

    def _swipe_fraction(self, samples):
        ready = self._ready_f64
        live = (
            samples
            if isinstance(samples, np.ndarray) and samples.dtype == np.float64
            else np.asarray(samples, dtype=np.float64)
        )
        eligible_mask = ready >= (2.0 * self.minimum_drop)
        dim_mask = eligible_mask & (live <= ready * self.shade_cutoff) & ((ready - live) >= self.minimum_drop)
        eligible = eligible_mask.sum(axis=1)
        dim = dim_mask.sum(axis=1)
        dim3 = dim * 3
        votes = np.zeros(CD_SCAN_SECTORS, dtype=np.int32)
        valid = eligible >= 2
        votes[valid & (dim3 >= eligible * 2)] = 1
        votes[valid & (dim3 <= eligible)] = -1

        known = int(np.count_nonzero(votes))
        if known < CD_SCAN_SECTORS * 0.70:
            return None
        # Fit a single wedge anchored at twelve o'clock, allowing for missing sectors
        # and a few mismatches caused by digits or icon effects.
        forward = np.empty(CD_SCAN_SECTORS + 1, dtype=np.int32)
        forward[0] = 0
        np.cumsum(votes, out=forward[1:])
        backward = forward[-1] - forward[::-1]
        f_max = int(forward.max())
        b_max = int(backward.max())
        if b_max >= f_max:
            scores, best = backward, b_max
        else:
            scores, best = forward, f_max
        if int(np.count_nonzero(votes == 1)) - best > max(2, known * 0.12):
            return None
        if int(scores[-1]) == best:
            return 1.0
        if int(scores[0]) == best:
            return 0.0
        best_idx = np.flatnonzero(scores == best)
        return (int(best_idx[0]) + int(best_idx[-1])) / (2 * CD_SCAN_SECTORS)

    def _has_cast_shade(self, samples):
        ready = self._ready_f64
        live = (
            samples
            if isinstance(samples, np.ndarray) and samples.dtype == np.float64
            else np.asarray(samples, dtype=np.float64)
        )
        eligible = ready >= (2.0 * self.minimum_drop)
        total = int(np.count_nonzero(eligible))
        if total == 0:
            return True
        # The cast shade in the native HUD is much darker than ordinary disabled artwork.
        return int(np.count_nonzero((live[eligible] / ready[eligible]) <= 0.50)) >= 0.80 * total

    def _outer_visual_dark(self, samples):
        """Judge whole-icon darkening strictly from outer-perimeter samples outside central badges."""
        ready = self._ready_f64
        if ready is None:
            return None
        live = (
            samples
            if isinstance(samples, np.ndarray) and samples.dtype == np.float64
            else np.asarray(samples, dtype=np.float64)
        )
        eligible = ready >= (2.0 * self.minimum_drop)
        if int(np.count_nonzero(eligible)) < max(8, ready.size // 6):
            return None
        ready_mean = float(np.minimum(ready[eligible], CD_BRIGHTNESS_CAP).mean())
        live_mean = float(np.minimum(live[eligible], CD_BRIGHTNESS_CAP).mean())
        return live_mean <= ready_mean * self.shade_cutoff and (ready_mean - live_mean) >= self.minimum_drop

    def _update_duration(self, now, fraction, *, responsive=False):
        history = self.swipe_history
        while history and now - history[0][0] > 12.0:
            history.popleft()
        if history and fraction > history[-1][1] + 3 / CD_SCAN_SECTORS:
            history.clear()
        if not 2 / CD_SCAN_SECTORS < fraction < 1 - 2 / CD_SCAN_SECTORS:
            return
        if history and fraction == history[-1][1]:
            return

        # Learn the seconds per revolution from changes in the in-game angle.
        # Spread the measurements across several sectors to avoid fitting pixel noise.
        estimate = None
        estimates = []
        bootstrap = responsive and self.duration is None
        min_elapsed = 0.08 if bootstrap else 0.30 if responsive else 0.12
        min_change = (3 if bootstrap else 4) / CD_SCAN_SECTORS
        for previous_time, previous_fraction in (reversed(history) if responsive else history):
            elapsed = now - previous_time
            change = previous_fraction - fraction
            if elapsed >= min_elapsed and change >= min_change:
                if responsive:
                    estimates.append(elapsed / change)
                    if len(estimates) == 3:
                        break
                    continue
                estimate = elapsed / change
                if elapsed <= 1.6:
                    break
        if len(estimates) >= 2 or (bootstrap and estimates):
            estimate = median(estimates)
        if estimate is not None and 0.1 <= estimate <= 600:
            self.duration = estimate if self.duration is None else 0.75 * self.duration + 0.25 * estimate
        history.append((now, fraction))

    def _predict_swipe(self, now):
        gap = now - self.sample_time
        if self.fraction <= 0 or gap >= self._swipe_grace:
            return self._cooldown_state(now)
        fraction = self.fraction
        if self.duration:
            fraction = max(min(fraction, 1 / CD_SCAN_SECTORS), fraction - gap / self.duration)
        return self._cooldown_state(now, fraction, self.sample_time + self._swipe_grace)

    def _cooldown_state(self, now, fraction=0.0, swipe_until=0.0):
        if fraction or now < max(self.timer_end, self.glow_until):
            return _SkillCooldownState(fraction, self.glow_until, self.timer_end, swipe_until)
        return None

    def _observe_warcry(self, samples, observed, visual_dark, total, now, *, glow_on_ready=False):
        # Native frames detect casts and readiness. The displayed swipe runs on
        # the configured timer even when the native swipe clears early or late.
        waiting_for_ready = self.swipe_end is not None
        ready = not visual_dark and (
            observed <= 1 / CD_SCAN_SECTORS if observed is not None else not waiting_for_ready
        )
        if ready:
            self.warcry_swipe_candidate = None
            if waiting_for_ready:
                if self.clear_at is None:
                    self.clear_at = now
                else:
                    if glow_on_ready or self.timer_end - self.clear_at > max(0.25, min(0.6, total * 0.05)):
                        self.glow_until = now + CD_GLOW_SECONDS
                    self.swipe_end = None
                    self.clear_at = None
            if self.swipe_end is None:
                self.ready_art = samples
                self.ready_time = now
        else:
            # A full cast can follow the only clear frame captured between two swipes.
            cast_shade = observed == 1.0 and self._has_cast_shade(samples)
            can_start = not waiting_for_ready or (cast_shade and self.clear_at is not None)
            self.clear_at = None
            if can_start and observed:
                timer_end = None
                if observed == 1.0:
                    if cast_shade:
                        timer_end = now + total
                elif self.ready_time is not None:
                    timer_end = now + total
                else:
                    # Confirm movement before recovering a cast whose ready frame was missed.
                    candidate = self.warcry_swipe_candidate
                    if candidate is None or now - candidate[0] > self._cast_shade_grace or observed > candidate[1]:
                        self.warcry_swipe_candidate = (now, observed) if observed >= 0.65 else None
                    elif candidate[1] - observed >= 2 / CD_SCAN_SECTORS:
                        timer_end = candidate[0] + candidate[1] * total
                if timer_end is not None:
                    self.warcry_swipe_candidate = None
                    self.ready_time = None
                    if now < timer_end and (cast_shade or self.timer_end <= now):
                        self.timer_end = timer_end
                        self.swipe_end = self.timer_end
                        self.glow_until = 0.0

        if now < self.timer_end:
            return _SkillCooldownState(glow_until=self.glow_until, timer_end=self.timer_end,
                                       swipe_until=self.timer_end, swipe_duration=total)
        return self._cooldown_state(now)

    def observe(self, frame, x, y, visual_dark, total, now, *, recover_stalls=False, outer_dark_only=False,
                dynamic_cd=None, defer_ready_glow=False):
        state = self._observe(frame, x, y, visual_dark, total, now, recover_stalls, outer_dark_only,
                              dynamic_cd=dynamic_cd)
        if dynamic_cd:
            return self._dynamic_cooldown_state(state, total, now)
        if state is None or dynamic_cd is None:
            return state
        if defer_ready_glow and 0 < state.glow_until < state.timer_end + CD_GLOW_SECONDS:
            self.glow_until = state.timer_end + CD_GLOW_SECONDS
            state = state._replace(glow_until=self.glow_until)
        if now < state.timer_end:
            return _SkillCooldownState(glow_until=state.glow_until, timer_end=state.timer_end,
                                       swipe_until=state.timer_end, swipe_duration=total)
        return _SkillCooldownState(glow_until=state.glow_until) if now < state.glow_until else None

    def _dynamic_cooldown_state(self, state, total, now):
        if self.swipe_end is None and self.shaded_since is None:
            self.dynamic_timer = None
            self.startup_swipe = None
        if (state is None or not state.fraction) and self.swipe_end is not None and self.clear_at is None:
            state = self._predict_swipe(now)
        state = state or _SkillCooldownState()
        swipe = None
        swipe_limit = 1 / CD_SCAN_SECTORS
        startup_limit = 3 / CD_SCAN_SECTORS
        if state.fraction and self.swipe_end is not None and self.duration:
            sampled_at = self.swipe_end - self.fraction * self.duration
            swipe = _DynamicCooldown(sampled_at, self.fraction, 1 / self.duration)
            if sampled_at - (self.timer_end - total) < 1.0:
                swipe_limit = startup_limit
        elif state.fraction:
            # Move through at most three sectors in a second while the native pace is unknown.
            if self.startup_swipe is None or state.fraction < self.startup_swipe.remaining_at(now):
                self.startup_swipe = _DynamicCooldown(now, state.fraction, startup_limit)
            swipe = self.startup_swipe
            swipe_limit = startup_limit
        if state.fraction and self.swipe_end is not None and self.fraction <= 0.20:
            # A repeated tail sample must expire at its original deadline.
            state = state._replace(swipe_until=min(state.swipe_until, self.swipe_end))
        if self.dynamic_timer is None and state.fraction:
            remaining = state.timer_end - now if total > 0 else state.fraction * (self.duration or 0.0)
            if remaining > 0:
                self.dynamic_timer = _DynamicCooldown(now, remaining, 1.0)
        if self.dynamic_timer is not None and self.duration and self.sample_time == now:
            remaining = self.dynamic_timer.remaining_at(now)
            target = state.fraction * self.duration
            # Start each correction from the current value and change only the countdown rate.
            rate = max(0.5, min(12.0, 1.0 + (remaining - target) / 0.5))
            self.dynamic_timer = _DynamicCooldown(now, remaining, rate)
        if self.dynamic_timer is not None or state.fraction or now < state.glow_until:
            return state._replace(timer_end=0.0, dynamic_timer=self.dynamic_timer,
                                  dynamic_swipe=swipe, swipe_limit=swipe_limit)
        return None

    def _observe(self, frame, x, y, visual_dark, total, now, recover_stalls, outer_dark_only, *, dynamic_cd):
        native_timing = dynamic_cd is True
        if total <= 0 and not native_timing:
            return None
        samples = self._sample_array(frame, x, y)
        if self.warcry or outer_dark_only:
            outer_dark = self._outer_visual_dark(samples)
            if outer_dark is not None:
                visual_dark = outer_dark
        observed = self._swipe_fraction(samples) if self._ready_f64 is not None else None
        self.last_observed_swipe = observed
        if self.warcry and not native_timing:
            return self._observe_warcry(samples, observed, visual_dark, total, now, glow_on_ready=dynamic_cd is False)
        if not recover_stalls or self.last_samples is None or not np.array_equal(samples, self.last_samples):
            self.last_samples = samples
            self.last_sample_change = now
        active = self.swipe_end is not None
        duration = self.duration or total
        if active and recover_stalls and now - self.last_sample_change >= STALL_SECONDS and now >= self.swipe_end:
            return self._cooldown_state(now)

        if observed == 1.0:
            self.clear_at = None
            self.glow_until = 0.0
            if not self._has_cast_shade(samples):
                return self._cooldown_state(now)
            if active:
                return self._predict_swipe(now)
            if (self.shaded_since is None and self.ready_time is not None
                    and now - self.ready_time <= self._cast_shade_grace):
                self.shaded_since = now
            if self.shaded_since is not None:
                shade_until = self.shaded_since + self._cast_shade_grace
                if now < shade_until:
                    return _SkillCooldownState(1.0, timer_end=self.shaded_since + total,
                                               swipe_until=min(shade_until, now + self._swipe_grace))
            return self._cooldown_state(now)

        if observed == 0.0 or (observed is None and not active and not visual_dark):
            self.restart_sample = None
            self.shaded_since = None
            if active and native_timing and visual_dark:
                self.clear_at = None
            elif active and self.clear_at is None:
                self.clear_at = now
            elif active and not visual_dark:
                grace = max(0.25, min(0.6, duration * 0.05))
                if dynamic_cd is None:
                    glow = self.swipe_end - self.clear_at > grace
                else:
                    # Cast onset and readiness are sampled on different frames.
                    glow = not dynamic_cd or (total > 0 and self.timer_end - self.clear_at > self._early_ready_tolerance)
                if glow:
                    self.glow_until = now + CD_GLOW_SECONDS
                self.swipe_end = None
                self.fraction = 0.0
                self.clear_at = None
                self.last_clear_time = now
                self.duration = None
                self.dynamic_timer = None
                self.swipe_history.clear()
            if not visual_dark and self.swipe_end is None:
                self.ready_art = samples
                self.ready_time = now
            if visual_dark:
                self.glow_until = 0.0
            return self._cooldown_state(now)

        if observed is None:
            if active and self.clear_at is None:
                return self._predict_swipe(now)
            return self._cooldown_state(now)

        # A large jump late in a cooldown can be a recast or a bad frame. Confirm it
        # before replacing the duration history with measurements from the next swipe.
        # Allow a briefly stalled follow-up frame (>= 0.50) to confirm an already-started recast
        # so fast cooldowns (e.g. 0.5 s) do not lose their countdown text across a frame hiccup.
        jumped = active and observed >= 0.72 and observed - self.fraction >= 0.24 and self.fraction <= 0.38
        confirming_recast = (
            active
            and self.restart_sample is not None
            and (now - self.restart_sample) <= 0.75
            and observed >= 0.50
            and observed - self.fraction >= 0.18
        )
        if jumped or confirming_recast:
            if not confirming_recast and (self.restart_sample is None or now - self.restart_sample > 0.75):
                self.restart_sample = now
                return self._predict_swipe(now)
            self.timer_end = self.restart_sample + total
            self.duration = None
            self.dynamic_timer = None
            self.startup_swipe = None
            self.swipe_history.clear()
        elif not active:
            # Never start a brand-new full-duration cooldown timer from a tiny tail-end sliver
            # (e.g. the last 1-4 sectors right after a cooldown finishes or a 1-frame specular flicker).
            if self.shaded_since is None and (
                observed < 0.125
                or (observed < 0.20 and (not visual_dark or (now - self.last_clear_time) <= 0.50))
            ):
                return self._cooldown_state(now)
            cast_at = self.shaded_since
            if cast_at is None or now - cast_at > self._cast_shade_grace:
                cast_at = now
            elif native_timing:
                self.swipe_history.append((cast_at, 1.0))
            self.timer_end = cast_at + total
        self.restart_sample = None
        self.shaded_since = None
        self.clear_at = None
        self.glow_until = 0.0
        self._update_duration(now, observed, responsive=native_timing)
        duration = self.duration or total
        remaining = observed * duration
        if not active or jumped or observed != self.fraction:
            self.swipe_end = now + remaining
        self.fraction = observed
        self.sample_time = now
        return self._cooldown_state(now, observed, now + self._swipe_grace)


# PoE2 config [ACTION_KEYS] / [WASD_ACTION_KEYS] slot mapping -> canonical detect_id
POE2_BOUND_SKILL_SLOTS = (
    ("use_bound_skill1", "LMB"),
    ("use_bound_skill2", "MMB"),
    ("use_bound_skill3", "RMB"),
    ("use_bound_skill4", "Q"),
    ("use_bound_skill5", "E"),
    ("use_bound_skill6", "R"),
    ("use_bound_skill7", "T"),
    ("use_bound_skill8", "F"),
)

_VK_KEY_NAMES = {
    1: "LMB", 2: "RMB", 4: "MMB", 5: "MB4", 6: "MB5",
    8: "BS", 9: "TAB", 13: "ENT", 16: "SHF", 17: "CTL", 18: "ALT",
    20: "CAP", 27: "ESC", 32: "SPC",
    33: "PGU", 34: "PGD", 35: "END", 36: "HOM",
    37: "LFT", 38: "UP", 39: "RGT", 40: "DN",
    45: "INS", 46: "DEL",
    **{code: chr(code) for code in range(48, 58)},       # 0-9
    **{code: chr(code) for code in range(65, 91)},       # A-Z
    **{96 + n: f"N{n}" for n in range(10)},              # Numpad 0-9
    106: "N*", 107: "N+", 109: "N-", 110: "N.", 111: "N/",
    **{111 + n: f"F{n}" for n in range(1, 13)},          # F1-F12
    186: ";", 187: "=", 188: ",", 189: "-", 190: ".", 191: "/",
    192: "`", 219: "[", 220: "\\", 221: "]", 222: "'",
}

_KEYCAP_ALIASES = {
    "SPACE": "SPC", "SPACEBAR": "SPC", "SPC": "SPC",
    "TAB": "TAB", "CAPS": "CAP", "CAPSLOCK": "CAP",
    "SHIFT": "SHF", "LSHIFT": "SHF", "RSHIFT": "SHF",
    "CTRL": "CTL", "CONTROL": "CTL", "LCTRL": "CTL", "RCTRL": "CTL",
    "ALT": "ALT", "LALT": "ALT", "RALT": "ALT",
    "ENTER": "ENT", "RETURN": "ENT", "BACKSPACE": "BS",
    "INSERT": "INS", "DELETE": "DEL", "HOME": "HOM", "END": "END",
    "PGUP": "PGU", "PAGEUP": "PGU", "PGDN": "PGD", "PAGEDOWN": "PGD",
    "LMB": "LMB", "RMB": "RMB", "MMB": "MMB",
    "M4": "MB4", "MB4": "MB4", "MOUSE4": "MB4", "X1": "MB4",
    "M5": "MB5", "MB5": "MB5", "MOUSE5": "MB5", "X2": "MB5",
}
_VALID_SINGLE_KEYCAPS = frozenset(
    {*_VK_KEY_NAMES.values(), *(f"F{n}" for n in range(1, 13)), *(f"NUM{n}" for n in range(10))}
)
_MODIFIER_PREFIXES = (
    (re.compile(r"^(?:CTRL|CTL|C)\s*[+-]\s*"), "C+"),
    (re.compile(r"^(?:SHIFT|SHF|S)\s*[+-]\s*"), "S+"),
    (re.compile(r"^(?:ALT|A)\s*[+-]\s*"), "A+"),
)


def format_poe2_keybind(raw_value: str) -> str | None:
    """Decode a PoE2 config keybind value like '81', '81 2', or '0' into a compact HUD label."""
    parts = (raw_value or "").strip().split()
    if not parts:
        return None
    try:
        vk = int(parts[0])
        mod = int(parts[1]) if len(parts) > 1 else 0
    except ValueError:
        return None
    if vk == 0:
        return ""
    base = _VK_KEY_NAMES.get(vk)
    if base is None:
        return None
    prefix = ""
    if mod & 2:
        prefix += "C+"
    if mod & 1:
        prefix += "S+"
    if mod & 4:
        prefix += "A+"
    return f"{prefix}{base}"


def default_poe2_config_paths() -> tuple[Path, ...]:
    """Return candidate paths for Path of Exile 2's poe2_production_Config.ini."""
    home = Path.home()
    rel = Path("Documents/My Games/Path of Exile 2/poe2_production_Config.ini")
    if sys.platform == "win32":
        candidates = [home / rel, home / "OneDrive" / rel]
        userprofile = os.environ.get("USERPROFILE")
        if userprofile:
            candidates.append(Path(userprofile) / rel)
        return tuple(dict.fromkeys(candidates))
    steam_roots = (
        home / ".local/share/Steam",
        home / ".steam/steam",
        home / ".steam/debian-installation",
        home / ".var/app/com.valvesoftware.Steam/.local/share/Steam",
    )
    candidates = [
        root / "steamapps/compatdata/2694490/pfx/drive_c/users/steamuser" / rel
        for root in steam_roots
    ]
    return tuple(dict.fromkeys(candidates))


def read_poe2_config_keybinds(paths=None) -> dict[str, str]:
    """Read active skill bar keybinds from PoE2's poe2_production_Config.ini."""
    candidates = default_poe2_config_paths() if paths is None else tuple(Path(p) for p in paths)
    for path in candidates:
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        sections: dict[str, dict[str, str]] = {}
        current = ""
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith(("#", ";")):
                continue
            if line.startswith("[") and line.endswith("]"):
                current = line[1:-1].strip()
                sections.setdefault(current, {})
            elif "=" in line:
                key, _, value = line.partition("=")
                sections.setdefault(current, {})[key.strip()] = value.strip()

        input_mode = ""
        for section in sections.values():
            mode = section.get("user_input_mode") or section.get("last_selected_KBM_input_mode")
            if mode:
                input_mode = mode.strip().casefold()
                if "user_input_mode" in section:
                    break
        preferred = ("WASD_ACTION_KEYS", "ACTION_KEYS") if input_mode == "wasd" else ("ACTION_KEYS", "WASD_ACTION_KEYS")
        action_section = next((sections[name] for name in preferred if name in sections), None)
        if not action_section:
            continue
        detected = {}
        for cfg_key, detect_id in POE2_BOUND_SKILL_SLOTS:
            if cfg_key in action_section:
                label = format_poe2_keybind(action_section[cfg_key])
                if label is not None:
                    detected[detect_id] = label
        if detected:
            return detected
    return {}


def normalize_detected_keybind(text: str) -> str | None:
    """Normalize an OCR-read native HUD keycap string into a clean compact CDM keybind label."""
    cleaned = " ".join((text or "").strip().upper().split())
    if not cleaned:
        return None
    prefix = ""
    while True:
        matched = False
        for pattern, tag in _MODIFIER_PREFIXES:
            if pattern.match(cleaned):
                prefix += tag
                cleaned = pattern.sub("", cleaned, count=1).strip()
                matched = True
                break
        if not matched:
            break
    compact = cleaned.replace(" ", "")
    if compact in _KEYCAP_ALIASES:
        return prefix + _KEYCAP_ALIASES[compact]
    if compact.startswith("NUM") and len(compact) == 4 and compact[3].isdigit():
        return prefix + f"N{compact[3]}"
    if compact in _VALID_SINGLE_KEYCAPS and len(compact) <= 4:
        return prefix + compact
    return None


def detect_hud_keybinds(frame, regions, origin, monitor_size, ocr=None) -> dict[str, str]:
    """Read visible keycap badges along the bottom edge of native skill slots via OCR."""
    if ocr is None or frame is None or not regions:
        return {}
    fh, fw = frame.shape[:2]
    if min(fh, fw) < 20:
        return {}
    sx, sy = monitor_size[0] / REFERENCE_SIZE[0], monitor_size[1] / REFERENCE_SIZE[1]
    ox, oy = origin
    detected = {}
    allowlist = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+-[]\\;',./`~ "
    for detect_id, bounds in regions.items():
        x0, y0, x1, y1 = scaled_box(bounds, sx, sy)
        bx0, by0, bx1, by1 = x0 - ox, y0 - oy, x1 - ox, y1 - oy
        w, h = bx1 - bx0, by1 - by0
        if min(w, h) < 16:
            continue
        pad_x = max(2, round(w * 0.12))
        kx0 = max(0, bx0 - pad_x)
        kx1 = min(fw, bx1 + pad_x)
        ky0 = max(0, by1 - max(6, round(h * 0.28)))
        ky1 = min(fh, by1 + max(4, round(h * 0.24)))
        if kx1 - kx0 < 8 or ky1 - ky0 < 6:
            continue
        crop = frame[ky0:ky1, kx0:kx1, :3]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if float(gray.max()) < 110.0:
            continue
        up = cv2.resize(crop[:, :, ::-1], ((kx1 - kx0) * 3, (ky1 - ky0) * 3), interpolation=cv2.INTER_CUBIC)
        padded = cv2.copyMakeBorder(up, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=(12, 10, 10))
        try:
            reads = ocr.readtext(
                np.ascontiguousarray(padded),
                detail=1,
                paragraph=False,
                allowlist=allowlist,
                min_size=4,
                text_threshold=0.45,
                low_text=0.25,
            )
        except Exception:
            continue
        best_label, best_conf = None, 0.35
        for _bbox, raw_text, conf in reads:
            label = normalize_detected_keybind(raw_text)
            if label and float(conf) >= best_conf:
                best_label, best_conf = label, float(conf)
        if best_label:
            detected[detect_id] = best_label
    return detected


def detect_skill_keybinds(frame=None, regions=None, origin=(0, 0), monitor_size=REFERENCE_SIZE, *,
                          ocr=None, config_paths=None) -> dict[str, str]:
    """Detect skill slot keybinds from PoE2's config file with optional HUD keycap OCR fallback."""
    detected = read_poe2_config_keybinds(paths=config_paths)
    if frame is not None and regions and ocr is not None:
        missing = {key: box for key, box in regions.items() if key not in detected}
        if missing:
            detected.update(detect_hud_keybinds(frame, missing, origin, monitor_size, ocr=ocr))
    return detected
