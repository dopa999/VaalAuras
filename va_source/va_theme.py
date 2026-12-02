"""Shared VaalAuras interface themes, bespoke atmospheric chrome, and brand assets."""

from dataclasses import dataclass
from functools import lru_cache
import sys
import time
import tkinter as tk

try:
    import _tkinter
except ImportError:
    _tkinter = None

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _WIN32_USER32 = ctypes.WinDLL("user32")
    _WIN32_REDRAW_WINDOW = _WIN32_USER32.RedrawWindow
    _WIN32_REDRAW_WINDOW.argtypes = [wintypes.HWND, ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT]
    _WIN32_REDRAW_WINDOW.restype = wintypes.BOOL
else:
    _WIN32_REDRAW_WINDOW = None

_RDW_ALLCHILDREN = 0x0080
_RDW_UPDATENOW = 0x0100

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from va_assets import open_asset_image, resolve_asset
from va_config import APP_DIR, DATA_DIR

try:
    from PIL import ImageTk
except ImportError:
    ImageTk = None

KEY = "#010203"
APP_THEME_NAMES = ("Vaal", "Divinity", "Abyssal", "Kalguuran", "Modern")
DEFAULT_APP_THEME = "Vaal"


@dataclass(frozen=True)
class AppTheme:
    """Complete color, brand asset, and architectural ornament specification for a UI theme."""

    name: str
    bg: str
    panel: str
    panel_2: str
    panel_3: str
    line: str
    panel_border: str
    panel_glow: str
    text: str
    muted: str
    accent: str
    accent_hi: str
    primary: str
    primary_hover: str
    primary_border: str
    primary_fg: str
    btn_hover: str
    btn_border: str
    green: str
    red: str
    blue: str
    ink: str
    grid_minor: str
    grid_major: str
    grid_axis: str
    reticle_outer: str
    reticle_mid: str
    reticle_inner: str
    corner_accent: str
    reticle_shape: str
    handle_light: str
    handle_outline: str
    grid_dim: str
    cursor_ring: str
    ornament: str | None
    rail_bar: str
    rail_edge: str
    slider_shape: str
    section_glyph: str
    title_font: str
    logo_file: str
    wordmark_file: str
    header_file: str | None
    header_tile_start: float = 0.42


APP_THEMES: dict[str, AppTheme] = {
    "Vaal": AppTheme(
        name="Vaal",
        bg="#100d0e",
        panel="#1b1516",
        panel_2="#231a1b",
        panel_3="#302224",
        line="#423034",
        panel_border="#5a3b3f",
        panel_glow="#9a4147",
        text="#f4e7d8",
        muted="#bba7a0",
        accent="#c6a373",
        accent_hi="#ebc896",
        primary="#792d35",
        primary_hover="#9a4147",
        primary_border="#b55d59",
        primary_fg="#f4e7d8",
        btn_hover="#493337",
        btn_border="#4c3539",
        green="#8bc29e",
        red="#ec847c",
        blue="#7eabef",
        ink="#110d0f",
        grid_minor="#1a1316",
        grid_major="#251a1d",
        grid_axis="#332228",
        reticle_outer="#2e1a20",
        reticle_mid="#4a262f",
        reticle_inner="#351e24",
        corner_accent="#a35249",
        reticle_shape="diamond",
        handle_light="#584449",
        handle_outline="#806661",
        grid_dim="#544639",
        cursor_ring="#886c59",
        ornament="Vaal",
        rail_bar="#792d35",
        rail_edge="#c6a373",
        slider_shape="bevel",
        section_glyph="◆",
        title_font="Georgia",
        logo_file="va_assets/va_artwork/vaalauras_logo.png",
        wordmark_file="va_assets/va_artwork/vaalauras_wordmark.png",
        header_file="va_assets/va_artwork/vaalauras_header_vaal.png",
        header_tile_start=1020.5 / 1411.0,
    ),
    "Divinity": AppTheme(
        name="Divinity",
        bg="#120d08",
        panel="#1d150e",
        panel_2="#261c13",
        panel_3="#36271a",
        line="#5e4428",
        panel_border="#8a6539",
        panel_glow="#f0cf82",
        text="#fdf4df",
        muted="#cbb592",
        accent="#e3bc68",
        accent_hi="#fff0c4",
        primary="#966a22",
        primary_hover="#b5832f",
        primary_border="#f0cf82",
        primary_fg="#fffbf0",
        btn_hover="#4a3622",
        btn_border="#705232",
        green="#9bd190",
        red="#ea806d",
        blue="#8ebfe8",
        ink="#110c07",
        grid_minor="#1a130c",
        grid_major="#271c11",
        grid_axis="#3d2c19",
        reticle_outer="#362614",
        reticle_mid="#5c4221",
        reticle_inner="#422f18",
        corner_accent="#d8ad62",
        reticle_shape="halo",
        handle_light="#5a4531",
        handle_outline="#a68354",
        grid_dim="#5c4932",
        cursor_ring="#d4a657",
        ornament="Divinity",
        rail_bar="#966a22",
        rail_edge="#fae3b2",
        slider_shape="diamond",
        section_glyph="✦",
        title_font="Georgia",
        logo_file="va_assets/va_artwork/vaalauras_logo_divinity.png",
        wordmark_file="va_assets/va_artwork/vaalauras_wordmark_divinity.png",
        header_file="va_assets/va_artwork/vaalauras_header_divinity.png",
    ),
    "Abyssal": AppTheme(
        name="Abyssal",
        bg="#0a0d08",
        panel="#12170e",
        panel_2="#192114",
        panel_3="#232f1c",
        line="#384d27",
        panel_border="#557d33",
        panel_glow="#8fe640",
        text="#edf6e2",
        muted="#9db38a",
        accent="#93e03f",
        accent_hi="#d8ff96",
        primary="#316318",
        primary_hover="#438522",
        primary_border="#8ee040",
        primary_fg="#f4fce8",
        btn_hover="#2e4124",
        btn_border="#466131",
        green="#9ce868",
        red="#eb7c70",
        blue="#7ac4d9",
        ink="#090d07",
        grid_minor="#11180d",
        grid_major="#1a2613",
        grid_axis="#2a3f1c",
        reticle_outer="#1c2d12",
        reticle_mid="#35581e",
        reticle_inner="#243a16",
        corner_accent="#7cc43b",
        reticle_shape="fissure",
        handle_light="#3c4f31",
        handle_outline="#7a9e4c",
        grid_dim="#3e562c",
        cursor_ring="#7cc43b",
        ornament="Abyssal",
        rail_bar="#316318",
        rail_edge="#c8f288",
        slider_shape="diamond",
        section_glyph="❖",
        title_font="Georgia",
        logo_file="va_assets/va_artwork/vaalauras_logo_abyssal.png",
        wordmark_file="va_assets/va_artwork/vaalauras_wordmark_abyssal.png",
        header_file="va_assets/va_artwork/vaalauras_header_abyssal.png",
    ),
    "Kalguuran": AppTheme(
        name="Kalguuran",
        bg="#090c11",
        panel="#10151e",
        panel_2="#161d29",
        panel_3="#1f293a",
        line="#2e4461",
        panel_border="#456f9e",
        panel_glow="#5cc8ff",
        text="#eaf4ff",
        muted="#93abc4",
        accent="#62c6ff",
        accent_hi="#cef0ff",
        primary="#184f86",
        primary_hover="#2268ad",
        primary_border="#66ccff",
        primary_fg="#f2f9ff",
        btn_hover="#293a54",
        btn_border="#3a577a",
        green="#74d4aa",
        red="#ec8080",
        blue="#72c6ff",
        ink="#080b10",
        grid_minor="#0e141e",
        grid_major="#152132",
        grid_axis="#213957",
        reticle_outer="#14263b",
        reticle_mid="#254d75",
        reticle_inner="#1a3450",
        corner_accent="#56b8f5",
        reticle_shape="compass",
        handle_light="#30445e",
        handle_outline="#5587b8",
        grid_dim="#314966",
        cursor_ring="#56b8f5",
        ornament="Kalguuran",
        rail_bar="#184f86",
        rail_edge="#bce8ff",
        slider_shape="bevel",
        section_glyph="◈",
        title_font="Georgia",
        logo_file="va_assets/va_artwork/vaalauras_logo_kalguuran.png",
        wordmark_file="va_assets/va_artwork/vaalauras_wordmark_kalguuran.png",
        header_file="va_assets/va_artwork/vaalauras_header_kalguuran.png",
    ),
    "Modern": AppTheme(
        name="Modern",
        bg="#0b0c0f",
        panel="#111317",
        panel_2="#16181e",
        panel_3="#1e2028",
        line="#252730",
        panel_border="#2c2e38",
        panel_glow="#d63846",
        text="#f2f3f6",
        muted="#8d929e",
        accent="#ea5462",
        accent_hi="#ff8a94",
        primary="#a92332",
        primary_hover="#c93142",
        primary_border="#f26371",
        primary_fg="#fff7f8",
        btn_hover="#282b35",
        btn_border="#333642",
        green="#5cd69a",
        red="#f26874",
        blue="#6ba8f5",
        ink="#090a0d",
        grid_minor="#12141a",
        grid_major="#1a1d26",
        grid_axis="#2b1e23",
        reticle_outer="#24181c",
        reticle_mid="#4a232b",
        reticle_inner="#311a20",
        corner_accent="#d63846",
        reticle_shape="crosshair",
        handle_light="#343844",
        handle_outline="#7d434b",
        grid_dim="#353844",
        cursor_ring="#ea5462",
        ornament=None,
        rail_bar="#c93142",
        rail_edge="#ff808c",
        slider_shape="pill",
        section_glyph="▪",
        title_font="Segoe UI",
        logo_file="va_assets/va_artwork/vaalauras_logo_modern.png",
        wordmark_file="va_assets/va_artwork/vaalauras_wordmark_modern.png",
        header_file=None,
    ),
}

# Default Vaal constants retained for legacy callers and tests.
_DEFAULT = APP_THEMES[DEFAULT_APP_THEME]
BG = _DEFAULT.bg
PANEL = _DEFAULT.panel
PANEL_2 = _DEFAULT.panel_2
PANEL_3 = _DEFAULT.panel_3
LINE = _DEFAULT.line
TEXT = _DEFAULT.text
MUTED = _DEFAULT.muted
GOLD = _DEFAULT.accent
GOLD_HI = _DEFAULT.accent_hi
CRIMSON = _DEFAULT.primary
GREEN = _DEFAULT.green
RED = _DEFAULT.red
BLUE = _DEFAULT.blue
INK = _DEFAULT.ink


def get_app_theme(name: str | None = None) -> AppTheme:
    """Resolve an app theme name, falling back to Vaal."""
    return APP_THEMES.get(name, APP_THEMES[DEFAULT_APP_THEME])


def hex_to_rgba(color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    """Convert a #rrggbb hex string into an RGBA 4-tuple."""
    raw = color.lstrip("#")
    return (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16), alpha)


def render_ornament_rail(theme: AppTheme, width: int, height: int):
    """Build a tiled embossed metal banner for ornate app themes."""
    if not theme.ornament or width <= 0 or height <= 0:
        return None
    from va_overlay_style import _ornament

    texture = _ornament(theme.ornament, 0)
    if texture is None:
        return None
    art_h = max(1, height - 1)
    tile_w = max(24, round(art_h * texture.width / max(1, texture.height)))
    tile = texture.resize((tile_w, art_h), Image.Resampling.LANCZOS)
    banner = Image.new("RGBA", (width, height), hex_to_rgba(theme.bg))
    for x in range(0, width, tile.width):
        banner.alpha_composite(tile, (x, 0))
    edge = Image.new("RGBA", (width, 1), hex_to_rgba(theme.rail_edge, 215))
    banner.alpha_composite(edge, (0, height - 1))
    return banner


@lru_cache(maxsize=8)
def _load_header_master(filename: str):
    path = resolve_asset(filename, APP_DIR, DATA_DIR)
    if not path:
        return None
    try:
        with open_asset_image(path) as source:
            return source.convert("RGBA")
    except OSError:
        return None


def _apply_modern_carbon_texture(arr: np.ndarray, *, strength: float = 1.0):
    """Add diagonal and horizontal grain to an RGB image."""
    h, w = arr.shape[:2]
    ys = np.arange(h, dtype=np.int32)[:, None]
    xs = np.arange(w, dtype=np.int32)[None, :]
    # 4x4 diagonal carbon twill weave
    twill = ((((xs + ys) & 3) < 2).astype(np.float32) - 0.5) * (6.2 * strength)
    # Horizontal grain with a phase shift across columns.
    h_grain = (np.sin(ys.astype(np.float32) * 1.7 + np.cos(xs.astype(np.float32) * 0.11)) * (2.2 * strength))
    # Add a fine checker pattern.
    fine = ((((xs ^ ys) & 1).astype(np.float32) - 0.5) * (1.8 * strength))
    delta = (twill + h_grain + fine)[:, :, None]
    return np.clip(arr.astype(np.float32) + delta, 0.0, 255.0).astype(np.uint8)


def _render_modern_header_backdrop(theme: AppTheme, width: int, height: int):
    """Render a textured header with a red highlight."""
    top_rgb = np.array(hex_to_rgba(theme.panel_2)[:3], dtype=np.float32)
    bot_rgb = np.array(hex_to_rgba(theme.bg)[:3], dtype=np.float32)
    denom = max(1, height - 1)
    t = (np.arange(height, dtype=np.float32) / denom) ** 0.85
    grad = top_rgb[None, :] + (bot_rgb - top_rgb)[None, :] * t[:, None]
    rgb = np.broadcast_to(grad[:, None, :], (height, width, 3)).copy()
    rgb = _apply_modern_carbon_texture(rgb, strength=1.05)

    # Subtle diagonal smoked-glass specular reflection sweep across the upper right
    yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    sweep = np.exp(-(((xx * 0.82 - yy * 0.36) - 0.52) / 0.14) ** 2) * (1.0 - yy * 0.55)
    rgb = np.clip(rgb.astype(np.float32) + sweep[:, :, None] * 11.0, 0.0, 255.0).astype(np.uint8)

    img = Image.fromarray(rgb, mode="RGB").convert("RGBA")

    # Faint precision architectural HUD micro-grid (24px pitch) fading gently across the banner
    if width >= 48 and height >= 24:
        grid = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        gd_grid = ImageDraw.Draw(grid)
        step = 24
        for gx in range(step, width, step):
            gd_grid.line((gx, 0, gx, height - 1), fill=(255, 255, 255, 7))
        for gy in range(step, height, step):
            gd_grid.line((0, gy, width - 1, gy), fill=(255, 255, 255, 7))
        for gx in range(step, width, step * 2):
            for gy in range(step, height, step):
                gd_grid.line((gx - 2, gy, gx + 2, gy), fill=(234, 84, 98, 22))
                gd_grid.line((gx, gy - 2, gx, gy + 2), fill=(234, 84, 98, 22))
        img.alpha_composite(grid)

    # Layered velvety crimson mist rising gently from the lower edge
    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((-round(width * 0.08), round(height * 0.32), round(width * 1.08), round(height * 1.80)),
               fill=(168, 26, 42, 48))
    gd.ellipse((-28, -8, min(width + 40, 385), round(height * 1.42)), fill=(202, 36, 52, 62))
    gd.ellipse((round(width * 0.28), round(height * 0.48), round(width * 0.88), round(height * 1.66)),
               fill=(222, 54, 70, 38))
    gd.ellipse((round(width * 0.68), round(height * 0.38), width + 60, round(height * 1.52)),
               fill=(186, 32, 48, 42))
    blur_r = max(9, min(24, round(height * 0.30)))
    img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(blur_r)))

    # Whisper-subtle deterministic crimson specular micro-motes suspended in the lower mist
    if width >= 120 and height >= 30:
        motes = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        md = ImageDraw.Draw(motes)
        count = max(6, min(26, width // 46))
        for idx in range(count):
            mx = int(((idx * 137 + 41) % max(1, width - 24)) + 12)
            my = int(height - 5 - ((idx * 53 + 11) % max(4, round(height * 0.58))))
            alpha = 45 + (idx * 29) % 70
            md.ellipse((mx - 1, my - 1, mx + 1, my + 1), fill=(255, 134, 146, alpha))
        img.alpha_composite(motes)

    # Tapered silky 2px glowing crimson hairline along the bottom edge
    if height >= 4:
        line_rgb = hex_to_rgba(theme.line)[:3]
        glow_rgb = hex_to_rgba(theme.panel_glow)[:3]
        hi_rgb = hex_to_rgba(theme.accent_hi)[:3]
        hairline = Image.new("RGBA", (width, 2), (0, 0, 0, 0))
        hpx = hairline.load()
        inv_w = 1.0 / max(1, width - 1)
        for x in range(width):
            u = x * inv_w
            left_peak = max(0.0, 1.0 - ((u - 0.16) / 0.28) ** 2)
            right_peak = max(0.0, 1.0 - ((u - 0.68) / 0.38) ** 2) * 0.62
            s = min(1.0, max(left_peak, right_peak))
            c0 = tuple(round(line_rgb[i] + (glow_rgb[i] - line_rgb[i]) * (s * 0.88)) for i in range(3))
            c1 = tuple(round(c0[i] + (hi_rgb[i] - c0[i]) * (s * 0.26)) for i in range(3))
            hpx[x, 0] = (*c1, round(68 + 100 * s))
            hpx[x, 1] = (*c0, round(150 + 88 * s))
        img.alpha_composite(hairline, (0, height - 2))
    return img


def _render_modern_accent_rail(theme: AppTheme, width: int, height: int):
    """Render a machined brushed-crimson & carbon bevel accent rail for the Modern theme."""
    h = max(2, min(4, height))
    xs = np.linspace(0.0, 1.0, max(1, width), dtype=np.float32)
    arch = 1.0 - np.abs(2.0 * xs - 1.0) ** 1.70
    core = np.maximum(0.0, 1.0 - ((xs - 0.18) / 0.30) ** 2) * 0.52
    s = np.clip(arch * 0.74 + core, 0.0, 1.0)
    # Fine machined diagonal shimmer along the metal bevel
    shimmer = ((((np.arange(width) % 4) < 2).astype(np.float32) - 0.5) * 0.09)
    s_tex = np.clip(s + shimmer * s, 0.0, 1.0)

    edge_rgb = np.array(hex_to_rgba(theme.panel_2)[:3], dtype=np.float32)
    mid_rgb = np.array(hex_to_rgba(theme.primary)[:3], dtype=np.float32)
    hi_rgb = np.array(hex_to_rgba(theme.panel_glow)[:3], dtype=np.float32)
    glint_rgb = np.array(hex_to_rgba(theme.accent_hi)[:3], dtype=np.float32)

    base = edge_rgb[None, :] + (mid_rgb - edge_rgb)[None, :] * s_tex[:, None]
    top_c = base + (glint_rgb - base) * (s_tex[:, None] * 0.42)
    mid_c = base + (hi_rgb - base) * (s_tex[:, None] * 0.46)
    bot_c = base * 0.48

    rows = []
    for y in range(h):
        if y == 0:
            rows.append(top_c)
        elif y == h - 1 and h >= 3:
            rows.append(bot_c)
        else:
            rows.append(mid_c)
    arr = np.clip(np.stack(rows, axis=0), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB").convert("RGBA")


def render_modern_canvas_backdrop(theme: AppTheme, width: int, height: int):
    """Render a tactile carbon-textured obsidian workspace backdrop with soft crimson vignette."""
    if width <= 0 or height <= 0:
        return None
    base_rgb = np.array(hex_to_rgba(theme.ink)[:3], dtype=np.float32)
    arr = np.broadcast_to(base_rgb[None, None, :], (height, width, 3)).copy()
    arr = _apply_modern_carbon_texture(arr, strength=0.68).astype(np.float32)

    yy = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    # Subtle warm-crimson ambient glow behind the center reticle and softly along the bottom edge
    center_r2 = (xx * 0.85) ** 2 + ((yy - 0.08) * 1.1) ** 2
    center_glow = np.exp(-center_r2 / 0.48)
    bot_mist = np.exp(-((yy - 1.05) / 0.42) ** 2) * np.exp(-(xx / 0.95) ** 2)
    glow_amp = center_glow * 0.55 + bot_mist * 0.45

    arr[:, :, 0] += glow_amp * 24.0
    arr[:, :, 1] += glow_amp * 5.0
    arr[:, :, 2] += glow_amp * 8.0
    return Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGB").convert("RGBA")


def build_panel_sheen(parent, theme: AppTheme, *, height: int = 3):
    """Create a sleek tapered crimson glow bevel strip for Modern panels, or theme.panel_glow for others."""
    if theme.name != "Modern" or ImageTk is None:
        return tk.Frame(parent, bg=theme.panel_glow, height=max(1, min(2, height)))
    h = max(2, min(3, height))
    canvas = tk.Canvas(parent, height=h, bg=theme.panel, bd=0, highlightthickness=0)
    state = {"width": 0, "photo": None}

    def redraw(event=None):
        width = max(1, event.width if event is not None else canvas.winfo_width())
        if width <= 1 or width == state["width"]:
            return
        state["width"] = width
        canvas.delete("all")
        bar = _render_modern_accent_rail(theme, width, h)
        photo = ImageTk.PhotoImage(bar, master=canvas)
        state["photo"] = photo
        canvas._sheen_photo = photo
        canvas.create_image(0, 0, image=photo, anchor="nw")

    canvas.bind("<Configure>", redraw)
    return canvas


def render_header_backdrop(theme: AppTheme, width: int, height: int):
    """Render the theme header backdrop cropped cleanly to (width, height)."""
    if width <= 0 or height <= 0:
        return None
    if not theme.header_file:
        if theme.name == "Modern":
            return _render_modern_header_backdrop(theme, width, height)
        return Image.new("RGBA", (width, height), hex_to_rgba(theme.bg))
    master = _load_header_master(theme.header_file)
    if master is None:
        return Image.new("RGBA", (width, height), hex_to_rgba(theme.bg))

    # Scale vertically to match header banner height while preserving natural horizontal proportions.
    scaled_w = max(1, round(master.width * height / max(1, master.height)))
    scaled = master.resize((scaled_w, height), Image.Resampling.LANCZOS)
    if width <= scaled_w:
        return scaled.crop((0, 0, width, height))

    # Extend wide banners with mirrored tiles from beyond the wordmark.
    out = Image.new("RGBA", (width, height), hex_to_rgba(theme.bg))
    out.paste(scaled, (0, 0))
    tail_x = min(scaled_w - 1, max(1, round(scaled_w * theme.header_tile_start)))
    tail = scaled.crop((tail_x, 0, scaled_w, height))
    tail_mirror = ImageOps.mirror(tail)
    cursor = scaled_w
    flip = True
    while cursor < width:
        chunk = tail_mirror if flip else tail
        out.paste(chunk, (cursor, 0))
        cursor += chunk.width
        flip = not flip
    return out.crop((0, 0, width, height))


def build_ornament_rail(parent, theme: AppTheme, *, height: int = 8):
    """Create a themed embossed ornamental metal rail (or sleek Modern glow rail) across its container."""
    if not theme.ornament:
        rail_height = max(3, min(4, height)) if theme.name == "Modern" else max(3, height // 2)
        if theme.name == "Modern" and ImageTk is not None:
            canvas = tk.Canvas(parent, height=rail_height, bg=theme.bg, bd=0, highlightthickness=0)
            state = {"width": 0, "photo": None}

            def redraw_modern(event=None):
                width = max(1, event.width if event is not None else canvas.winfo_width())
                if width == state["width"]:
                    return
                state["width"] = width
                canvas.delete("all")
                bar = _render_modern_accent_rail(theme, width, rail_height)
                photo = ImageTk.PhotoImage(bar, master=canvas)
                state["photo"] = photo
                canvas._rail_photo = photo
                canvas.create_image(0, 0, image=photo, anchor="nw")

            canvas.bind("<Configure>", redraw_modern)
            return canvas
        return tk.Frame(parent, bg=theme.rail_bar, height=rail_height)
    if ImageTk is None:
        return tk.Frame(parent, bg=theme.rail_bar, height=max(3, height // 2))

    canvas = tk.Canvas(parent, height=height, bg=theme.rail_bar, bd=0, highlightthickness=0)
    state = {"width": 0, "photo": None}

    def redraw(event=None):
        width = max(1, event.width if event is not None else canvas.winfo_width())
        if width == state["width"]:
            return
        state["width"] = width
        canvas.delete("all")
        banner = render_ornament_rail(theme, width, height)
        if banner is None:
            canvas.create_rectangle(0, 0, width, height - 1, fill=theme.rail_bar, outline="")
            canvas.create_line(0, height - 1, width, height - 1, fill=theme.rail_edge)
            return
        photo = ImageTk.PhotoImage(banner, master=canvas)
        state["photo"] = photo
        canvas._rail_photo = photo
        canvas.create_image(0, 0, image=photo, anchor="nw")

    canvas.bind("<Configure>", redraw)
    return canvas


class SmoothCanvasScroller:
    """Coalesce rapid Canvas scrolling and flush child-window paints cleanly on Windows.

    On Windows, Tk moves a canvas window item's child HWND via MoveWindow/SetWindowPos,
    which blits existing window pixels before low-priority WM_PAINT messages drain. When
    high-frequency mouse drag or wheel events starve WM_PAINT, unpainted edge strips get
    repeatedly copied across the viewport (visible tearing/smearing). This controller
    coalesces scroll commands to display cadence and completes pending child paints before
    allowing the next move.
    """

    def __init__(self, canvas: tk.Canvas, scrollbar=None, *, frame_ms: int = 8):
        self.canvas = canvas
        self._orig_yview = canvas.yview
        self._frame_ms = max(1, int(frame_ms))
        self._pending_moveto = None
        self._pending_units = 0
        self._pending_pages = 0
        self._flushing = False
        self._job = None
        self._last_paint = 0.0
        if scrollbar is not None:
            scrollbar.configure(command=self.yview)
        canvas.bind("<Destroy>", self._on_destroy, add="+")

    def _on_destroy(self, event):
        if event.widget is self.canvas:
            self.cancel()
            self._orig_yview = None

    def cancel(self):
        job = self._job
        self._job = None
        self._pending_moveto = None
        self._pending_units = 0
        self._pending_pages = 0
        if job is not None:
            try:
                self.canvas.after_cancel(job)
            except tk.TclError:
                pass

    def _has_pending(self) -> bool:
        return self._pending_moveto is not None or bool(self._pending_units) or bool(self._pending_pages)

    def _sync_windows_paint(self):
        if _WIN32_REDRAW_WINDOW is None or _tkinter is None:
            return
        if not self.canvas.winfo_exists() or not self.canvas.winfo_viewable():
            return
        _WIN32_REDRAW_WINDOW(self.canvas.winfo_id(), None, None, _RDW_UPDATENOW | _RDW_ALLCHILDREN)
        tk_app = self.canvas.tk
        flags = _tkinter.WINDOW_EVENTS | _tkinter.DONT_WAIT
        for _ in range(256):
            if not tk_app.dooneevent(flags):
                break
        if self.canvas.winfo_exists():
            self.canvas.update_idletasks()

    def _flush(self, *, _from_timer: bool = False):
        job = self._job
        self._job = None
        if job is not None and not _from_timer:
            try:
                self.canvas.after_cancel(job)
            except tk.TclError:
                pass
        if self._flushing or not self.canvas.winfo_exists():
            return
        moveto = self._pending_moveto
        units = self._pending_units
        pages = self._pending_pages
        self._pending_moveto = None
        self._pending_units = 0
        self._pending_pages = 0
        if moveto is None and not units and not pages:
            return

        started = time.perf_counter()
        self._flushing = True
        try:
            if moveto is not None:
                self._orig_yview("moveto", moveto)
            if pages:
                self._orig_yview("scroll", pages, "pages")
            if units:
                self._orig_yview("scroll", units, "units")
            self.canvas.update_idletasks()
            self._sync_windows_paint()
        except tk.TclError:
            return
        finally:
            self._last_paint = time.perf_counter()
            self._flushing = False

        if self._has_pending() and self._job is None and self.canvas.winfo_exists():
            paint_ms = (self._last_paint - started) * 1000.0
            delay = max(1, int(round(self._frame_ms - paint_ms)))
            self._job = self.canvas.after(delay, self._flush_from_timer)

    def _flush_from_timer(self):
        self._flush(_from_timer=True)

    def yview(self, *args):
        if not args:
            return self._orig_yview()
        cmd = args[0]
        if cmd == "moveto" and len(args) >= 2:
            self._pending_moveto = args[1]
            self._pending_units = 0
            self._pending_pages = 0
        elif cmd == "scroll" and len(args) >= 3:
            delta = int(args[1])
            if args[2] == "pages":
                self._pending_pages += delta
            else:
                self._pending_units += delta
        else:
            return self._orig_yview(*args)

        if self._flushing:
            return
        elapsed_ms = (time.perf_counter() - self._last_paint) * 1000.0
        if elapsed_ms >= self._frame_ms and self._job is None:
            self._flush()
        elif self._job is None and self.canvas.winfo_exists():
            wait = max(1, int(round(self._frame_ms - elapsed_ms)))
            self._job = self.canvas.after(wait, self._flush_from_timer)

    def scroll(self, number: int, what: str = "units"):
        self.yview("scroll", number, what)

    def moveto(self, fraction: float, *, immediate: bool = False):
        if immediate and not self._flushing:
            self.cancel()
            try:
                self._orig_yview("moveto", fraction)
                if self.canvas.winfo_exists() and self.canvas.winfo_viewable():
                    self.canvas.update_idletasks()
                    self._sync_windows_paint()
            except tk.TclError:
                pass
            return
        self.yview("moveto", fraction)
