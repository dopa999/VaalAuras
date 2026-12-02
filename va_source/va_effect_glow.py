"""Animated glows for skill readiness, status effects, and resource borders."""

import math
from functools import lru_cache

import numpy as np
from PIL import Image


EFFECT_GLOW_FPS = 30
GLOW_STYLES = ("Off", "Glow 1", "Glow 2", "Glow 3")
DEFAULT_GLOW_STYLE = "Glow 1"
_FRAMES = 84
_SAMPLES = 2


def configured_glow_style(settings, enabled):
    style = settings.get("glow_style")
    if style in GLOW_STYLES:
        return style
    return DEFAULT_GLOW_STYLE if enabled else "Off"


def effect_glow_frame(now):
    return int(now * EFFECT_GLOW_FPS) % _FRAMES


@lru_cache(maxsize=16)
def _rounded_glow_geometry(width, height):
    unit = max(0.7, min(width, height) / 44)
    x = (np.arange(width * _SAMPLES, dtype=np.float32) + 0.5) / _SAMPLES - width / 2
    y = (np.arange(height * _SAMPLES, dtype=np.float32) + 0.5) / _SAMPLES - height / 2
    radius = min(width, height) * 0.115
    dx = np.abs(x[None, :]) - width / 2 + radius
    dy = np.abs(y[:, None]) - height / 2 + radius
    distance = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - radius
    angle = np.arctan2(y[:, None] / height, x[None, :] / width)
    return distance, angle, unit


@lru_cache(maxsize=16)
def _border_geometry(width, height, radius, framed):
    x = (np.arange(width, dtype=np.float32) + 0.5)[None, :]
    y = (np.arange(height, dtype=np.float32) + 0.5)[:, None]
    radius = min(radius, width / 2, height / 2)
    dx = np.abs(x - width / 2) - width / 2 + radius
    dy = np.abs(y - height / 2) - height / 2 + radius
    distance = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - radius
    band = min(height / 3, max(1.6, height * 0.14)) if framed else 1.0
    rows, columns = np.nonzero((distance <= 0) & (distance > -band))
    depth = -distance[rows, columns] / band
    taper = np.clip(-distance[rows, columns] + 0.55, 0, 1)
    if framed:
        taper *= (1 - depth) ** 1.2
    core = np.exp(-0.5 * ((depth - 0.22) / 0.23) ** 2)
    return rows, columns, core, taper, x[0, columns] / width


@lru_cache(maxsize=48)
def resource_glow_image(width, height, radius, color, frame, *, framed=True):
    """Paint two sweeping highlights on a narrow, transparent border."""
    rows, columns, core, taper, along = _border_geometry(width, height, radius, framed)
    cycle = frame / _FRAMES
    pulse = 0.72 + 0.28 * math.cos(math.tau * cycle * 2)
    distance = (along - cycle + 0.5) % 1 - 0.5
    return_distance = (along + cycle + 0.1) % 1 - 0.5
    sweep = np.exp(-0.5 * (distance / 0.13) ** 2) + 0.48 * np.exp(-0.5 * (return_distance / 0.07) ** 2)
    alpha = taper * np.clip(0.44 + 0.23 * pulse + 0.18 * core + sweep * (0.27 + 0.50 * core), 0, 1)
    heat = np.clip(core * (0.24 + 0.62 * sweep) + 0.12 * sweep, 0, 0.86)
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    for channel, value in enumerate(color):
        rgba[rows, columns, channel] = np.rint(value + (255 - value) * heat)
    rgba[rows, columns, 3] = np.rint(255 * alpha)
    return Image.fromarray(rgba)


@lru_cache(maxsize=16)
def _inset_effect_geometry(width, height):
    distance, angle, _ = _rounded_glow_geometry(width, height)
    # Measure depth in reference-icon units, including when the preview is scaled down.
    depth = -distance * (44 / min(width, height))
    taper = np.clip((depth - 0.45) / 1.5, 0, 1) * np.clip((11.8 - depth) / 4, 0, 1)
    return depth, angle, taper


@lru_cache(maxsize=16)
def _effect_rim(width, height):
    depth, angle, taper = _inset_effect_geometry(width, height)
    rim = np.exp(-0.5 * ((depth - 2.05) / 1.0) ** 2)
    bloom = np.exp(-0.5 * ((depth - 3.2) / 2.7) ** 2)
    return rim, bloom, taper, np.cos(angle), np.sin(angle)


@lru_cache(maxsize=252)
def effect_glow_image(width, height, color, frame, style=DEFAULT_GLOW_STYLE):
    if style != DEFAULT_GLOW_STYLE:
        return _alternate_glow_image(width, height, color, frame / _FRAMES, style, ready=False)
    rim, bloom, taper, cos_angle, sin_angle = _effect_rim(width, height)
    rotation = math.tau * frame / _FRAMES
    arc = (1 + cos_angle * math.cos(rotation) + sin_angle * math.sin(rotation)) * 0.5
    light = 0.72 * arc ** 5 + 0.24 * (1 - arc) ** 3
    breath = 0.90 + 0.10 * math.cos(rotation)
    alpha = (rim * (0.53 + light * 0.38) + bloom * (0.24 + light * 0.21)) * breath * taper
    heat = np.minimum(0.78, rim * (0.24 + light * 0.49) + bloom * 0.07)

    rgba = np.empty((*alpha.shape, 4), dtype=np.uint8)
    for channel, value in enumerate(color):
        rgba[:, :, channel] = np.rint(value + (255 - value) * heat)
    rgba[:, :, 3] = np.rint(np.clip(alpha, 0, 1) * 243)
    return Image.fromarray(rgba).resize((width, height), Image.Resampling.BOX)


@lru_cache(maxsize=160)
def ready_glow_image(width, height, color, frame, frames, style=DEFAULT_GLOW_STYLE):
    """Flash the skill icon and fade as the readiness animation ends."""
    age = (frame - 1) / max(1, frames - 1)
    if style != DEFAULT_GLOW_STYLE:
        return _alternate_glow_image(width, height, color, age, style, ready=True)
    distance, angle, unit = _rounded_glow_geometry(width, height)
    distance = -distance / unit
    radius = min(width, height) * 0.34 / unit
    fade = min(1.0, (1 - age) / 0.36) ** 1.7
    flash = math.exp(-10 * age)
    spin = math.tau * (1.8 * age - 0.42 * age * age)
    arc = (1 + np.cos(angle - spin)) * 0.5
    chase = 0.9 * arc ** 12 + 0.55 * (1 - arc) ** 8
    breath = 0.83 + 0.17 * math.cos(math.tau * age * 2.4)
    rim = np.exp(-0.5 * ((distance - 0.6) / 0.86) ** 2)
    bloom = np.exp(-0.5 * ((distance - 0.9) / 3.0) ** 2)
    wave = np.exp(-0.5 * ((distance - radius * (0.09 + 0.65 * min(age * 2.3, 1))) / 1.55) ** 2)
    wave *= math.exp(-4.2 * age)
    sparks = np.zeros_like(distance)
    for index in range(7):
        offset = (angle - spin * (0.52 + index * 0.04) - math.tau * index / 7 + math.pi) % math.tau - math.pi
        spread = 0.028 + 0.034 * (1 - age)
        drift = radius * (0.20 + 0.53 * age + 0.04 * (index % 3))
        sparks += np.exp(-0.5 * ((offset / spread) ** 2 + ((distance - drift) / 0.95) ** 2))

    taper = np.clip((radius - distance) / 3.0, 0, 1) * np.clip((distance + 0.3) / 1.1, 0, 1)
    opacity = fade * taper * (
        rim * (0.46 + 0.40 * chase + 0.52 * flash)
        + bloom * (0.25 * breath + 0.29 * chase + 0.16 * flash)
        + wave * 0.27 + sparks * (0.88 - 0.24 * age)
    )
    heat = np.clip(rim * (0.31 + 0.57 * chase + 0.46 * flash) + 0.20 * wave + 0.87 * sparks, 0, 0.95)
    rgba = np.empty((*opacity.shape, 4), dtype=np.uint8)
    for channel, value in enumerate(color):
        rgba[:, :, channel] = np.rint(value + (255 - value) * heat)
    rgba[:, :, 3] = np.rint(255 * np.clip(opacity, 0, 1))
    return Image.fromarray(rgba).resize((width, height), Image.Resampling.BOX)


def _alternate_glow_image(width, height, color, phase, style, *, ready):
    if ready:
        distance, angle, unit = _rounded_glow_geometry(width, height)
        depth = -distance / unit
        radius = min(width, height) / unit
    else:
        depth, angle, taper = _inset_effect_geometry(width, height)
        depth = depth - 1.35
        radius = 44
    rotation = math.tau * phase * (1.3 if ready else 1)
    fade = min(1.0, (1 - phase) / 0.32) ** 1.55 if ready else 1.0

    if style == "Glow 2":
        # Two bright arcs with opposite tails travel around a quieter continuous rim.
        angle = angle + rotation
        front = (1 + np.cos(angle)) * 0.5
        back = (1 + np.cos(angle + math.pi + 0.4)) * 0.5
        arcs = front ** 7 + 0.73 * back ** 9
        tips = ((1 + np.cos(angle - 0.55)) * 0.5) ** 64
        tips += 0.68 * ((1 + np.cos(angle + math.pi - 0.15)) * 0.5) ** 64
        offset = 0.9 + 1.6 * np.sin(angle * 2 - 0.4)
        rim = np.exp(-0.5 * ((depth - 0.65) / 0.85) ** 2)
        ribbon = np.exp(-0.5 * ((depth - offset - 2.8) / 1.12) ** 2)
        bloom = np.exp(-0.5 * ((depth - 1.8) / 3.8) ** 2)
        opacity = rim * (0.5 + 0.58 * arcs) + bloom * (0.12 + 0.32 * arcs)
        opacity += ribbon * (0.42 * arcs + 0.70 * tips)
        heat = rim * (0.18 + 0.62 * arcs) + ribbon * (0.32 * arcs + 0.65 * tips)
    else:
        # Alternating diagonal flares with a ripple moving away from the rim.
        diagonal = np.sin(2 * angle)
        corners = diagonal ** 8
        beat = math.sin(math.tau * phase)
        flares = corners * (0.65 + 0.35 * beat * diagonal)
        ripple = phase * 2 % 1
        wave_depth = 1 + ripple * min(8.0, radius * 0.22)
        wave = np.exp(-0.5 * ((depth - wave_depth) / (0.80 + 0.30 * ripple)) ** 2)
        wave *= math.sin(math.pi * ripple) * (0.32 + 0.68 * flares)
        rim = np.exp(-0.5 * ((depth - 0.7) / 0.95) ** 2)
        bloom = np.exp(-0.5 * ((depth - 1.2) / 3.2) ** 2)
        burst = math.exp(-12 * phase) if ready else 0.0
        opacity = rim * (0.48 + 0.70 * flares + 0.28 * burst) + bloom * (0.10 + 0.22 * flares)
        sparks = corners ** 3 * np.exp(-0.5 * ((depth - 2.8) / 0.75) ** 2) * (0.52 + 0.48 * beat)
        opacity += 0.77 * wave + 0.84 * sparks
        heat = rim * (0.20 + 0.76 * flares + 0.15 * burst) + 0.68 * wave + 0.81 * sparks

    if ready:
        taper = np.clip((radius * 0.28 - depth) / 3.0, 0, 1) * np.clip(depth + 0.3, 0, 1)
    rgba = np.empty((*opacity.shape, 4), dtype=np.uint8)
    heat = np.clip(heat, 0, 0.94)
    for channel, value in enumerate(color):
        rgba[:, :, channel] = np.rint(value + (255 - value) * heat)
    rgba[:, :, 3] = np.rint(255 * np.clip(opacity * fade * taper, 0, 1))
    return Image.fromarray(rgba).resize((width, height), Image.Resampling.BOX)
