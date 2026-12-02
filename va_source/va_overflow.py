"""Render animated fill textures for resource bars."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageColor, ImageDraw


OVERFLOW_FLOW_FRAMES = 120


@lru_cache(maxsize=16)
def _flow_coordinates(height):
    # Supersampling keeps the narrow reflections readable on short HUD bars.
    scale = 2
    width = max(144, height * 5)
    x = (np.arange(width * scale, dtype=np.float32)[None, :] + 0.5) * (2 * np.pi / (width * scale))
    y = (np.arange(height * scale, dtype=np.float32)[:, None] + 0.5) / (height * scale)
    return width, x, y


@lru_cache(maxsize=192)
def _flow_tile(height, color, frame):
    width, x, y = _flow_coordinates(height)
    phase = (frame or 0) * (2 * np.pi / OVERFLOW_FLOW_FRAMES)
    x = x + phase
    # Shear independent currents through the depth so the reflections move vertically
    # as well as drifting along the bar.
    warp = 0.55 * np.sin(x + 3.3 * y) + 0.24 * np.sin(3 * x - 4.6 * y - phase)
    surface = 0.21 + 0.09 * np.sin(2 * x + 0.8) + 0.04 * np.sin(5 * x - phase)
    current = 0.55 + 0.14 * np.sin(2 * x - 1.4 + 0.8 * warp) + 0.07 * np.sin(3 * x + phase)
    light = 0.96 - 0.24 * y + 0.11 * np.sin(3 * x + 6 * y + 2 * warp)
    light -= 0.17 * np.exp(-((y - 1) / 0.13) ** 2)
    crest = np.exp(-((y - surface) / 0.075) ** 2)
    ribbon = np.exp(-((y - current) / 0.13) ** 2)
    thread = np.exp(-((y - current - 0.14) / 0.046) ** 2)
    edge = np.exp(-((y - 0.045) / 0.049) ** 2)
    sheen = 0.50 + 0.50 * np.sin(3 * x + warp - phase)
    highlight = edge * 0.21 + crest * (0.07 + 0.19 * sheen) + ribbon * 0.13 + thread * (0.025 + 0.095 * sheen)

    rgb = np.asarray(ImageColor.getrgb(color), dtype=np.float32)
    shades = light[..., None] * rgb
    pixels = shades + (255 - shades) * highlight[..., None]
    tile = Image.fromarray(np.clip(pixels + 0.5, 0, 255).astype(np.uint8))
    return tile.resize((width, height), Image.Resampling.LANCZOS)


@lru_cache(maxsize=96)
def _fill_mask(width, height, radius):
    scale = 3
    size = (width * scale, height * scale)
    mask = Image.new("L", size)
    radius = min(radius, width / 2, height / 2)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius * scale, fill=255)
    return mask.resize((width, height), Image.Resampling.LANCZOS)


@lru_cache(maxsize=384)
def _orb_tile(height, color, frame, material):
    width, x, y = _flow_coordinates(height)
    phase = frame * (2 * np.pi / OVERFLOW_FLOW_FRAMES)
    x = x - phase
    shear = 0.68 * np.sin(2 * x + 4.1 * y + phase) + 0.27 * np.sin(5 * x - 7 * y)
    stream = np.sin(3 * x + 5.8 * y + shear * 1.9)
    grain = np.sin(11 * x - 17 * y + 2.8 * shear) * np.sin(7 * x + 21 * y)
    rgb = np.asarray(ImageColor.getrgb(color), dtype=np.float32)
    if material == "Currents":
        folds = (0.5 + 0.5 * stream) ** 1.8
        rim = 0.24 * np.exp(-((y - 0.14 - 0.09 * shear) / 0.13) ** 2)
        ember = np.maximum(0, np.sin(13 * x + 21 * y + 3 * shear)) ** 10
        light = (0.35 + 0.53 * folds + rim + 0.11 * grain) * (1 - 0.35 * y)
        pigment = rgb - 0.68 * rgb.min()
        pixels = pigment * light[..., None] + rgb * (0.32 * ember * folds)[..., None]
    elif material == "Nebula":
        # Broad blue clouds curl into one another, with fine grain suspended in the light.
        cloud = 0.5 + 0.5 * np.sin(2 * x + 5 * y + 1.6 * shear)
        undertow = 0.5 + 0.5 * np.sin(3 * x - 6 * y + shear + phase)
        light = np.clip(0.60 * cloud + 0.31 * undertow + 0.10 * grain, 0, 1)
        depth = 0.48 + 0.52 * np.exp(-((y - 0.39 - 0.09 * shear) / 0.43) ** 2)
        shadow = rgb * 0.29
        highlight = np.minimum(255, (rgb - 0.68 * rgb.min()) * 1.40)
        pixels = (shadow + (highlight - shadow) * light[..., None]) * depth[..., None]
    else:
        drift = 0.5 + 0.5 * stream
        filaments = np.exp(-((np.sin(6 * x - 9 * y + 3.5 * shear)) / 0.105) ** 2)
        filaments *= 0.3 + 0.7 * np.maximum(0, np.sin(2 * x + 6 * y))
        crown = np.exp(-((y - 0.12 - 0.09 * shear) / 0.11) ** 2)
        light = 0.51 + 0.42 * drift + 0.27 * crown + 0.08 * grain
        pixels = (rgb - 0.24 * rgb.min()) * light[..., None]
        pixels += (255 - pixels) * (0.60 * filaments + 0.21 * drift ** 3)[..., None]

    tile = Image.fromarray(np.clip(pixels + 0.5, 0, 255).astype(np.uint8))
    return tile.resize((width, height), Image.Resampling.LANCZOS)


def resource_texture_image(width, height, radius, offset, fill_width, color, frame=None, *, orb=None):
    """Clip the animated material to the current visible fill."""
    tile = _orb_tile(height, color, frame, orb) if orb else _flow_tile(height, color, frame)
    fill = Image.new("RGBA", (fill_width, height))
    for x in range(-(offset % tile.width), fill_width, tile.width):
        fill.paste(tile, (x, 0))
    if radius:
        fill.putalpha(_fill_mask(fill_width, height, radius))
    image = Image.new("RGBA", (width, height))
    image.paste(fill, (offset, 0))
    return image
