"""Animation helpers for the VaalAuras emblem."""

from functools import lru_cache
import math
from math import hypot
import random
import time

import cv2
import numpy as np
from PIL import Image


# Source coordinates in vaalauras_logo.png.
EYE_CENTER = (128, 121)
EYE_RADIUS = 28
BLINK_RADIUS = 28
TWITCH_MAX_RADIUS = 21.0

BLINK_DURATION = 0.20
BLINK_INTERVAL_RANGE = (7.5, 16.5)

TWITCH_INTERVAL_RANGE = (75.0, 150.0)
TWITCH_PHASE_DURATION = 2.0
TWITCH_BLINK_DURATION = 1.0
TWITCH_LOCK_DURATION = 2.0
TWITCH_TOTAL_DURATION = TWITCH_PHASE_DURATION + TWITCH_BLINK_DURATION + TWITCH_LOCK_DURATION
TWITCH_STEP_INTERVAL = 0.032


@lru_cache(maxsize=1)
def _gaze_grid():
    r_px = float(EYE_RADIUS)
    pad = EYE_RADIUS + 4
    size = 2 * pad
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    u = (xx - pad) / r_px
    v = (yy - pad) / r_px
    r2 = u * u + v * v
    r = np.sqrt(r2)
    z = np.sqrt(np.maximum(0.0, 1.0 - r2))
    alpha = np.clip((1.0 - r) * (r_px / 2.2) + 0.5, 0.0, 1.0)
    rim_shade = 1.0 - 0.22 * np.clip((r - 0.80) / 0.20, 0.0, 1.0)
    return pad, r_px, u, v, z, alpha, rim_shade


@lru_cache(maxsize=1)
def _blink_grid():
    half = BLINK_RADIUS + 2
    yy, xx = np.mgrid[-half:half, -half:half].astype(np.float32)
    u = xx / float(BLINK_RADIUS)
    v = yy / float(BLINK_RADIUS)
    dist = np.hypot(xx, yy)
    socket_alpha = np.clip((BLINK_RADIUS + 0.5 - dist) / 2.5, 0.0, 1.0)
    rim_ring = (dist >= BLINK_RADIUS - 2.0) & (dist <= BLINK_RADIUS + 2.0)
    return u, v, socket_alpha, rim_ring


def blink_amount(progress: float) -> float:
    """Return eyelid closure in [0, 1] over a normalized [0, 1] blink cycle."""
    if progress <= 0.0 or progress >= 1.0:
        return 0.0
    if progress < 0.32:
        t = progress / 0.32
        return 1.0 - (1.0 - t) ** 3
    if progress <= 0.50:
        return 1.0
    t = (progress - 0.50) / 0.50
    return 1.0 - (t * t * (3.0 - 2.0 * t))


def build_twitch_sequence(steps: int = 18, rng=None) -> tuple[tuple[int, int], ...]:
    """Generate frantic full-circle eye-twitch offsets darting all around the eye socket."""
    gen = rng if rng is not None else random
    offsets = []
    prev = (0, 0)
    for idx in range(max(1, steps)):
        best = prev
        # Mostly dart deep toward the full socket rim, mixed with occasional mid-circle spasms.
        r_lo, r_hi = (12.5, TWITCH_MAX_RADIUS) if (idx % 4 != 2) else (6.5, 13.5)
        for _attempt in range(16):
            angle = gen.uniform(0.0, math.tau)
            rad = gen.uniform(r_lo, r_hi)
            dx = round(rad * math.cos(angle))
            dy = round(rad * math.sin(angle))
            if hypot(dx, dy) >= r_lo - 0.5 and hypot(dx - prev[0], dy - prev[1]) >= 14.0:
                best = (dx, dy)
                break
        else:
            opp_angle = math.atan2(-prev[1], -prev[0]) if (prev[0] or prev[1]) else gen.uniform(0.0, math.tau)
            rad = gen.uniform(14.0, TWITCH_MAX_RADIUS)
            best = (round(rad * math.cos(opp_angle)), round(rad * math.sin(opp_angle)))
        offsets.append(best)
        prev = best
    return tuple(offsets)


def _apply_blink(frame: Image.Image, blink: float) -> Image.Image:
    amount = max(0.0, min(1.0, float(blink)))
    if amount <= 0.005:
        return frame
    cx, cy = EYE_CENTER
    half = BLINK_RADIUS + 2
    box = (cx - half, cy - half, cx + half, cy + half)
    patch = np.asarray(frame.crop(box).convert("RGBA"), dtype=np.float32).copy()
    u, v, socket_alpha, rim_ring = _blink_grid()

    # Sample the theme's own dark bezel/socket ring so eyelids match every theme automatically.
    ring_rgb = patch[rim_ring, :3]
    if ring_rgb.size:
        base_lid = np.clip(np.percentile(ring_rgb, 35, axis=0) * 0.62, 10.0, 62.0)
        highlight_lid = np.clip(np.percentile(ring_rgb, 70, axis=0) * 0.85, 22.0, 118.0)
    else:
        base_lid = np.array((24.0, 20.0, 20.0), dtype=np.float32)
        highlight_lid = np.array((56.0, 48.0, 48.0), dtype=np.float32)

    u2 = u * u
    meet_v = 0.14 + 0.14 * u2
    top_start = -1.06 + 0.18 * u2
    bot_start = 1.06 - 0.14 * u2
    upper_v = top_start + (meet_v - top_start) * amount
    lower_v = bot_start + (meet_v - bot_start) * amount

    # Soft realistic cast shadow directly beneath the closing upper eyelid.
    below_upper = v - upper_v
    cast_shadow = np.clip(1.0 - below_upper / 0.34, 0.0, 1.0) * (below_upper > 0.0) * (v < lower_v)
    shadow_mul = 1.0 - 0.58 * amount * cast_shadow * socket_alpha
    patch[:, :, :3] *= shadow_mul[:, :, None]

    # Smooth antialiased upper and lower eyelid coverage.
    edge_soft = 0.085
    upper_cov = np.clip((upper_v - v) / edge_soft + 0.5, 0.0, 1.0)
    lower_cov = np.clip((v - lower_v) / edge_soft + 0.5, 0.0, 1.0)
    lid_cov = np.maximum(upper_cov, lower_cov) * socket_alpha

    # Subtle 3D spherical lid shading: slightly lighter convex mid-lid, darker in creases.
    sphere = np.clip(1.0 - 0.45 * u2 - 0.35 * (v * v), 0.18, 1.0)
    # Dark crease right along each closing eyelid margin; merges into a tight closed seam.
    upper_edge = np.exp(-((v - (upper_v - 0.04)) / 0.075) ** 2)
    lower_edge = np.exp(-((v - (lower_v + 0.04)) / 0.075) ** 2)
    rim_glint = np.exp(-((v - (upper_v - 0.13)) / 0.10) ** 2) * (1.0 - 0.5 * u2)
    lid_rgb = (
        base_lid[None, None, :] * (0.55 + 0.55 * sphere[:, :, None])
        + (highlight_lid - base_lid)[None, None, :] * (0.48 * rim_glint[:, :, None])
    )
    crease_dark = np.clip(1.0 - 0.72 * np.maximum(upper_edge, lower_edge), 0.18, 1.0)
    lid_rgb *= crease_dark[:, :, None]

    # When fully shut, crisp narrow dark seam along meet_v.
    if amount > 0.85:
        seam_strength = (amount - 0.85) / 0.15
        seam = np.exp(-((v - meet_v) / 0.055) ** 2) * (1.0 - 0.35 * u2)
        lid_rgb *= (1.0 - 0.78 * seam_strength * seam)[:, :, None]

    patch[:, :, :3] = (
        patch[:, :, :3] * (1.0 - lid_cov[:, :, None])
        + lid_rgb * lid_cov[:, :, None]
    )
    out = frame.copy()
    out.paste(Image.fromarray(np.clip(np.rint(patch), 0, 255).astype(np.uint8), "RGBA"), box[:2])
    return out


def logo_with_gaze(logo, dx, dy, blink: float = 0.0):
    if not (dx or dy) and blink <= 0.005:
        return logo
    frame = logo.copy()
    if dx or dy:
        cx, cy = EYE_CENTER
        pad, r_px, u, v, z, alpha, rim_shade = _gaze_grid()
        box = (cx - pad, cy - pad, cx + pad, cy + pad)
        src = np.asarray(logo.crop(box).convert("RGBA"), dtype=np.float32)

        mag = hypot(dx, dy)
        max_mag = r_px * 0.80
        gx, gy = float(dx), float(dy)
        if mag > max_mag:
            scale_m = max_mag / mag
            gx *= scale_m
            gy *= scale_m
            mag = max_mag
        nx = gx / max(1e-6, mag)
        ny = gy / max(1e-6, mag)
        sin_t = min(0.84, mag / r_px)
        theta = math.asin(sin_t)
        cos_t = math.cos(theta)

        # Spherical 3D eyeball rotation inside the full circular socket (no outer bezel bleed).
        a_dot_p = -ny * u + nx * v
        one_m_c = 1.0 - cos_t
        ux = u * cos_t - (nx * z) * sin_t - ny * a_dot_p * one_m_c
        vy = v * cos_t - (ny * z) * sin_t + nx * a_dot_p * one_m_c
        zp = z * cos_t + (ny * v + nx * u) * sin_t

        sr = np.hypot(ux, vy)
        phi = np.arctan2(sr, zp)
        lim = 0.84
        phi_lim = math.asin(lim)
        excess = np.maximum(0.0, phi - phi_lim)
        folded_r = lim - 0.16 * (1.0 - np.cos(np.minimum(math.pi, excess * 2.2))) * 0.5
        safe_r = np.where(phi <= phi_lim, sr, folded_r)
        r_scale = np.where(sr > 1e-5, safe_r / np.maximum(sr, 1e-5), 0.0)
        map_x = (ux * r_scale * r_px + pad).astype(np.float32)
        map_y = (vy * r_scale * r_px + pad).astype(np.float32)
        warped = cv2.remap(src, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        back_shade = np.clip(1.0 - 0.30 * np.clip((phi - phi_lim) / 0.85, 0.0, 1.0), 0.68, 1.0)
        warped[:, :, :3] *= (rim_shade * back_shade)[:, :, None]
        blended = src * (1.0 - alpha[:, :, None]) + warped * alpha[:, :, None]
        frame.paste(Image.fromarray(np.clip(np.rint(blended), 0, 255).astype(np.uint8), "RGBA"), box[:2])
    if blink > 0.005:
        frame = _apply_blink(frame, blink)
    return frame


class EyeAnimationController:
    """Coordinate live pointer gaze, rare-ish natural blinks, and very rare Unlock Mode twitch-locks."""

    def __init__(self, widget, render_fn, *, allow_twitch_lock: bool = False,
                 lock_target_fn=None, blink_interval=BLINK_INTERVAL_RANGE,
                 twitch_interval=TWITCH_INTERVAL_RANGE):
        self._widget = widget
        self._render_fn = render_fn
        self._allow_twitch_lock = allow_twitch_lock
        self._lock_target_fn = lock_target_fn
        self._blink_interval = blink_interval
        self._twitch_interval = twitch_interval
        self._pointer_offset = (0, 0)
        self._last_rendered = (0, 0, 0.0)
        self._mode = "idle"  # "idle" | "blink" | "twitch_lock"
        self._phase_started = 0.0
        self._twitch_offsets: tuple[tuple[int, int], ...] = ()
        self._lock_offset = (0, 0)
        self._blink_job = None
        self._twitch_job = None
        self._anim_job = None
        self._stopped = False

    def start(self):
        if self._stopped:
            return
        self._schedule_next_blink()
        if self._allow_twitch_lock:
            self._schedule_next_twitch()

    def stop(self):
        self._stopped = True
        widget = self._widget
        for attr in ("_blink_job", "_twitch_job", "_anim_job"):
            job = getattr(self, attr)
            if job is not None:
                if widget is not None:
                    try:
                        widget.after_cancel(job)
                    except Exception:
                        pass
                setattr(self, attr, None)
        self._render_fn = None
        self._lock_target_fn = None
        self._widget = None

    def _alive(self) -> bool:
        if self._stopped:
            return False
        try:
            return bool(self._widget.winfo_exists())
        except Exception:
            return False

    def _emit(self, dx: int, dy: int, blink: float = 0.0):
        quantized = (int(dx), int(dy), round(max(0.0, min(1.0, float(blink))), 2))
        if quantized == self._last_rendered or not self._alive():
            return
        self._last_rendered = quantized
        self._render_fn(*quantized)

    def set_pointer_gaze(self, dx: int, dy: int):
        self._pointer_offset = (int(dx), int(dy))
        if self._mode == "idle":
            self._emit(dx, dy, 0.0)
        elif self._mode == "blink":
            self._emit(dx, dy, self._last_rendered[2])

    def _schedule_next_blink(self):
        if not self._alive():
            return
        if self._blink_job is not None:
            try:
                self._widget.after_cancel(self._blink_job)
            except Exception:
                pass
        lo, hi = self._blink_interval
        delay_ms = max(250, round(random.uniform(lo, hi) * 1000))
        self._blink_job = self._widget.after(delay_ms, self._on_blink_timer)

    def _schedule_next_twitch(self):
        if not self._alive():
            return
        if self._twitch_job is not None:
            try:
                self._widget.after_cancel(self._twitch_job)
            except Exception:
                pass
        lo, hi = self._twitch_interval
        delay_ms = max(1000, round(random.uniform(lo, hi) * 1000))
        self._twitch_job = self._widget.after(delay_ms, self._on_twitch_timer)

    def _on_blink_timer(self):
        self._blink_job = None
        if not self._alive():
            return
        if self._mode == "idle":
            self.trigger_blink()
        self._schedule_next_blink()

    def _on_twitch_timer(self):
        self._twitch_job = None
        if not self._alive():
            return
        if self._mode == "idle":
            self.trigger_twitch_lock()
        self._schedule_next_twitch()

    def trigger_blink(self, now: float | None = None):
        if not self._alive() or self._mode == "twitch_lock":
            return
        self._cancel_anim()
        self._mode = "blink"
        self._phase_started = time.perf_counter() if now is None else now
        self._tick(self._phase_started)

    def trigger_twitch_lock(self, now: float | None = None):
        if not self._alive():
            return
        self._cancel_anim()
        self._mode = "twitch_lock"
        self._phase_started = time.perf_counter() if now is None else now
        steps = max(10, round(TWITCH_PHASE_DURATION / TWITCH_STEP_INTERVAL) + 2)
        self._twitch_offsets = build_twitch_sequence(steps)
        self._lock_offset = self._lock_target_fn() if self._lock_target_fn is not None else (0, 0)
        self._tick(self._phase_started)

    def _cancel_anim(self):
        if self._anim_job is not None:
            try:
                self._widget.after_cancel(self._anim_job)
            except Exception:
                pass
            self._anim_job = None

    def sample_state(self, elapsed: float) -> tuple[int, int, float, bool]:
        """Compute (dx, dy, blink, finished) for the current animation mode at elapsed seconds."""
        if self._mode == "blink":
            if elapsed >= BLINK_DURATION:
                return (*self._pointer_offset, 0.0, True)
            return (*self._pointer_offset, blink_amount(elapsed / BLINK_DURATION), False)
        if self._mode == "twitch_lock":
            if elapsed >= TWITCH_TOTAL_DURATION:
                return (*self._pointer_offset, 0.0, True)
            if elapsed < TWITCH_PHASE_DURATION:
                idx = min(len(self._twitch_offsets) - 1, int(elapsed / TWITCH_STEP_INTERVAL))
                dx, dy = self._twitch_offsets[idx]
                return dx, dy, 0.0, False
            blink_elapsed = elapsed - TWITCH_PHASE_DURATION
            if blink_elapsed < TWITCH_BLINK_DURATION:
                prog = blink_elapsed / TWITCH_BLINK_DURATION
                # Switch aim to screen center behind the closed eyelid at peak closure.
                dx, dy = self._lock_offset if prog >= 0.4 else self._twitch_offsets[-1]
                return dx, dy, blink_amount(prog), False
            # Uncomfortable dead-eyed lock onto screen center.
            return (*self._lock_offset, 0.0, False)
        return (*self._pointer_offset, 0.0, True)

    def _tick(self, now: float | None = None):
        self._anim_job = None
        if not self._alive():
            return
        t = time.perf_counter() if now is None else now
        elapsed = max(0.0, t - self._phase_started)
        dx, dy, blink, finished = self.sample_state(elapsed)
        if finished:
            self._mode = "idle"
            self._emit(*self._pointer_offset, 0.0)
            return
        self._emit(dx, dy, blink)
        # During the frozen stare phase, a single wake-up at the end avoids idle redraws.
        if self._mode == "twitch_lock" and elapsed >= TWITCH_PHASE_DURATION + TWITCH_BLINK_DURATION:
            remain_ms = max(16, round((TWITCH_TOTAL_DURATION - elapsed) * 1000))
            self._anim_job = self._widget.after(remain_ms, self._tick)
        else:
            self._anim_job = self._widget.after(16, self._tick)
