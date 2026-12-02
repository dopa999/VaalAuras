"""Main window, settings tabs, and their controls."""

import ctypes
import math
import os
import sys
import time
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, font as tkfont, messagebox, ttk
from types import SimpleNamespace

if sys.platform == "win32":
    from ctypes import wintypes
else:
    wintypes = None

from PIL import Image, ImageDraw, ImageEnhance

from va_assets import open_asset_image, resolve_asset
from va_brand import EYE_CENTER, EyeAnimationController, logo_with_gaze
from va_color_picker import ask_themed_color
from va_config import (
    APP_DIR,
    APP_THEMES,
    APP_VERSION,
    BADGE_OPACITY_RANGE,
    BAR_HEIGHT_RANGE,
    BAR_LABELS,
    RESOURCE_BORDER_GLOW_KEYS,
    RESOURCE_CONDITIONAL_COLOR_KEYS,
    BAR_TEXT_ANCHORS,
    BAR_TEXT_FORMATS,
    BAR_W,
    BAR_WIDTH_RANGE,
    CHARM_LAYOUT_RANGES,
    DATA_DIR,
    DEBUFF_LAYOUT_RANGES,
    available_detection_systems,
    EFFECT_CATALOGS,
    EFFECT_DISPLAY_CHOICES,
    EFFECT_GLOW_COLORS,
    CUSTOM_EFFECT_BARS,
    available_custom_effect_bar,
    effect_bars,
    effect_bar_label,
    effect_capture_enabled,
    new_effect_bar,
    EFFECT_SLOT_KEYS,
    EXERTED_DISPLAY_MODES,
    EXERTED_HEIGHT_RANGE,
    EXERTED_SEGMENTS_RANGE,
    EXERTED_WIDTH_RANGE,
    FLASK_LAYOUT_RANGES,
    FLASK_ORIENTATIONS,
    ICON_SLOT_KEYS,
    KEY_TEXT_ANCHORS,
    KEY_TEXT_RANGES,
    MIXED_VALUE,
    OVERLAY_GRAPHICS,
    OVERLAY_THEME_MODULES,
    OVERFLOW_TEXTURES,
    FILL_TEXTURES,
    OVERFLOW_COLORS,
    STAT_NAMES,
    TIMER_TEXT_RANGES,
    _read_buff_categories,
    active_warcry_skills,
    app_theme_name,
    clean_exerted_counter,
    exerted_bar_configs,
    exerted_counter_config,
    overlay_theme,
)
from va_debuff_detection import BuffDetector, DebuffDetector
from va_debuff_rules import (
    DAMAGE_TYPES,
    DEBUFF_CATEGORIES,
    DEBUFF_SLOTS,
    debuff_categories,
    debuff_damage_types,
    normalize_debuff_rules,
)
from va_hotkeys import HOTKEY_LABELS, hotkey_from_event, hotkey_label
from va_hud_layout import (
    _center_gap_directions, _layout_elements, _move_center_gap, _move_layout_origin, _set_effect_geometry,
    migrate_skill_row_anchors,
)
from va_launcher import launch_poe2
from va_layout_presets import (
    CHARM_LAYOUT_FIELDS, EFFECT_LAYOUT_FIELDS, FLASK_LAYOUT_FIELDS, POSITION_FIELDS, SKILL_LAYOUT_FIELDS,
)
from va_overflow import OVERFLOW_FLOW_FRAMES, resource_texture_image
from va_overlay import ImageTk, _resource_overflow_color
from va_perf_monitor import PERF_OVERLAY_POSITIONS
from va_skills import _GLORY_SKILLS, _skill_name_key, detect_skill_keybinds
from va_effect_glow import DEFAULT_GLOW_STYLE, GLOW_STYLES, configured_glow_style
from va_sound_alerts import DEFAULT_ALERT_VOLUME, FLASK_TARGETS, RESOURCE_SOUND_STATS, SOUND_EVENTS, sound_presets
from va_theme import (
    AppTheme,
    SmoothCanvasScroller,
    build_ornament_rail,
    build_panel_sheen,
    get_app_theme,
    hex_to_rgba,
    render_header_backdrop,
)

_SCALE_TRACK_WIDTH = 240

# Each row ends at the center column, and the last row is the center row.
_SECTION_GLYPH_ROWS = {
    "Vaal": ("......", ".....h", "....hp", "...hpp", "..hppp", ".hpppp"),
    "Divinity": (".....a", ".....a", ".....h", "....ah", "...ahh", "aahhhh"),
    "Abyssal": (".....b", "....bh", "...bhh", "..bhhh", "...bhh", "....bh"),
    "Kalguuran": (".....a", ".....h", "....ha", "...h.a", "..h..a", "ahaaaa"),
    "Modern": ("......", "....aa", "....aa", "....aa", "....aa", "....aa"),
}


_BLOOD_PROGRESS_COLOR = "#b81220"
_BLOOD_DRIP_SPECS = (
    # (x_fraction, phase_offset, max_depth_px, radius_px)
    (0.13, 0.00, 6.5, 2.2),
    (0.31, 0.37, 8.0, 2.5),
    (0.49, 0.71, 5.5, 2.0),
    (0.69, 0.19, 7.5, 2.4),
    (0.86, 0.56, 6.0, 2.1),
)


class _BloodProgressBar(tk.Canvas):
    """Animated flowing-blood progress bar with hanging crimson droplets for the auto-updater."""

    def __init__(self, master, *, width=380, bar_height=18, bg="#141114"):
        self._bar_h = max(14, int(bar_height))
        self._drip_pad = 10
        super().__init__(
            master,
            width=width,
            height=self._bar_h + self._drip_pad + 2,
            bg=bg,
            bd=0,
            highlightthickness=0,
        )
        self._value = 0.0
        self._running = False
        self._anim_job = None
        self._started_at = time.monotonic()
        self._photo = None
        self._last_render_key = None

        self._trough = self.create_rectangle(0, 1, width - 1, self._bar_h, fill="#160709", outline="#5c1721", width=1)
        self._top_shadow = self.create_line(2, 2, width - 2, 2, fill="#090203")
        self._bot_bevel = self.create_line(2, self._bar_h - 1, width - 2, self._bar_h - 1, fill="#2e0b11")
        self._fill_img = self.create_image(2, 2, anchor="nw", state="hidden")
        self._fill_rect = self.create_rectangle(2, 2, 2, self._bar_h - 1, fill="#a6101e", outline="", state="hidden")
        self._fill_sheen = self.create_line(2, 3, 2, 3, fill="#e03140", state="hidden")
        self._leading_edge = self.create_rectangle(0, 2, 0, self._bar_h - 1, fill="#ff4d5a", outline="", state="hidden")
        self._drips = []
        for _ in _BLOOD_DRIP_SPECS:
            stem = self.create_line(0, 0, 0, 0, fill="#7d0b17", width=2, capstyle="round", state="hidden")
            drop = self.create_oval(0, 0, 0, 0, fill="#9e0e1d", outline="#4a070e", width=1, state="hidden")
            glint = self.create_oval(0, 0, 0, 0, fill="#f25764", outline="", state="hidden")
            self._drips.append((stem, drop, glint))
        self._pct_shadow = self.create_text(
            width // 2 + 1, self._bar_h // 2 + 2, text="0%", fill="#240407", font=("Segoe UI", 8, "bold"),
        )
        self._pct_text = self.create_text(
            width // 2, self._bar_h // 2 + 1, text="0%", fill="#fae6e8", font=("Segoe UI", 8, "bold"),
        )

        self.bind("<Configure>", lambda _e: self._render(force=True))
        self.bind("<Destroy>", lambda _e: self.stop(), add="+")
        self._render(force=True)

    @property
    def value(self) -> float:
        return self._value

    def set(self, pct: float) -> None:
        clamped = max(0.0, min(100.0, float(pct)))
        changed = abs(clamped - self._value) >= 1e-4
        self._value = clamped
        if changed:
            self._render()

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._started_at = time.monotonic()
        self._tick()

    def stop(self) -> None:
        self._running = False
        job = self._anim_job
        self._anim_job = None
        if job is not None:
            try:
                self.after_cancel(job)
            except tk.TclError:
                pass

    def _tick(self) -> None:
        self._anim_job = None
        if not self._running:
            return
        try:
            if not self.winfo_exists():
                self._running = False
                return
        except tk.TclError:
            self._running = False
            return
        self._render()
        try:
            self._anim_job = self.after(45, self._tick)
        except tk.TclError:
            self._running = False

    def _render(self, *, force: bool = False) -> None:
        try:
            if not self.winfo_exists():
                return
        except tk.TclError:
            return
        width = max(int(self.winfo_width()), int(self.cget("width")), 80)
        bar_h = self._bar_h
        inner_w = max(1, width - 4)
        inner_h = max(1, bar_h - 3)
        fill_w = min(inner_w, max(0, round(inner_w * (self._value / 100.0))))
        if self._value > 0.0 and fill_w == 0:
            fill_w = 1

        elapsed = time.monotonic() - self._started_at
        frame = int(elapsed * 24) % OVERFLOW_FLOW_FRAMES
        drip_step = int(elapsed * 20)
        render_key = (width, fill_w, frame if fill_w > 0 else 0, drip_step if fill_w > 0 else 0)
        if not force and render_key == self._last_render_key:
            return
        self._last_render_key = render_key

        self.coords(self._trough, 0, 1, width - 1, bar_h)
        self.coords(self._top_shadow, 2, 2, width - 2, 2)
        self.coords(self._bot_bevel, 2, bar_h - 1, width - 2, bar_h - 1)

        if fill_w <= 0:
            self.itemconfigure(self._fill_img, state="hidden")
            self.itemconfigure(self._fill_rect, state="hidden")
            self.itemconfigure(self._fill_sheen, state="hidden")
            self.itemconfigure(self._leading_edge, state="hidden")
        else:
            if ImageTk is not None:
                image = resource_texture_image(
                    inner_w, inner_h, 3, 0, fill_w, _BLOOD_PROGRESS_COLOR, frame=frame, orb="Currents",
                )
                if self._photo is None or self._photo.width() != inner_w or self._photo.height() != inner_h:
                    self._photo = ImageTk.PhotoImage(image, master=self)
                    self.itemconfigure(self._fill_img, image=self._photo)
                else:
                    self._photo.paste(image)
                self.coords(self._fill_img, 2, 2)
                self.itemconfigure(self._fill_img, state="normal")
                self.itemconfigure(self._fill_rect, state="hidden")
                self.itemconfigure(self._fill_sheen, state="hidden")
            else:
                self.itemconfigure(self._fill_img, state="hidden")
                self.coords(self._fill_rect, 2, 2, 2 + fill_w, bar_h - 1)
                self.coords(self._fill_sheen, 3, 3, max(3, 1 + fill_w), 3)
                self.itemconfigure(self._fill_rect, state="normal")
                self.itemconfigure(self._fill_sheen, state="normal")

            if 0 < fill_w < inner_w:
                edge_x = 2 + fill_w
                self.coords(self._leading_edge, max(2, edge_x - 2), 2, edge_x, bar_h - 1)
                self.itemconfigure(self._leading_edge, state="normal")
            else:
                self.itemconfigure(self._leading_edge, state="hidden")

        fill_right = 2 + fill_w
        lip_y = bar_h
        for (x_frac, phase_offset, max_depth, radius), (stem, drop, glint) in zip(_BLOOD_DRIP_SPECS, self._drips):
            dx = round(2 + inner_w * x_frac)
            if dx > fill_right - 4 or fill_w < 8:
                self.itemconfigure(stem, state="hidden")
                self.itemconfigure(drop, state="hidden")
                self.itemconfigure(glint, state="hidden")
                continue
            cycle = (elapsed * 0.28 + phase_offset) % 1.0
            # Swell down smoothly, pause full, then stretch briefly before reforming.
            swell = min(1.0, cycle / 0.78)
            depth = 1.8 + max_depth * (swell * swell * (3.0 - 2.0 * swell))
            if cycle > 0.85:
                depth += (cycle - 0.85) / 0.15 * 2.2
            r = radius * (0.55 + 0.45 * swell)
            cy = lip_y + depth
            self.coords(stem, dx, lip_y - 1, dx, max(lip_y, cy - r * 0.6))
            self.coords(drop, dx - r, cy - r * 1.15, dx + r, cy + r)
            self.coords(glint, dx - r * 0.45, cy - r * 0.55, dx + r * 0.05, cy - r * 0.05)
            self.itemconfigure(stem, state="normal")
            self.itemconfigure(drop, state="normal")
            self.itemconfigure(glint, state="normal")

        pct_label = f"{round(self._value)}%"
        cx = width // 2
        cy = bar_h // 2 + 1
        self.coords(self._pct_shadow, cx + 1, cy + 1)
        self.coords(self._pct_text, cx, cy)
        self.itemconfigure(self._pct_shadow, text=pct_label)
        self.itemconfigure(self._pct_text, text=pct_label)


class SettingsControls:
    """Build the app window and apply changes from its settings controls."""

    def _app_theme(self) -> AppTheme:
        return get_app_theme(app_theme_name(getattr(self, "settings", None)))

    def _style(self):
        self.root.title("VaalAuras")
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        win_w, win_h = min(1232, sw - 60), min(804, sh - 90)
        self.root.geometry(f"{win_w}x{win_h}+{max(0, (sw - win_w) // 2)}+{max(0, (sh - win_h) // 2)}")
        self.root.minsize(820, 560)
        self.root.protocol("WM_DELETE_WINDOW", self._request_close)

        style = ttk.Style(self.root)
        style.theme_use("clam")
        track = tk.PhotoImage(master=self.root, width=_SCALE_TRACK_WIDTH, height=14)
        thumbs = [tk.PhotoImage(master=self.root, width=12, height=14) for _ in range(2)]
        self._scale_art = (track, *thumbs)
        try:
            style.element_create("Vaal.Scale.trough", "image", track, border=(2, 0, 2, 0), sticky="ew")
            style.element_create("Vaal.Scale.slider", "image", thumbs[0],
                                 ("active", thumbs[1]), ("focus", thumbs[1]))
        except tk.TclError:
            pass
        style.layout("Vaal.Horizontal.TScale", [
            ("Vaal.Scale.trough", {"sticky": "nswe", "children": [("Vaal.Scale.slider", {"side": "left", "sticky": ""})]}),
        ])
        self._apply_ttk_theme()

    def _repaint_scale_art(self, theme: AppTheme):
        scale_art = getattr(self, "_scale_art", None)
        if not scale_art:
            return
        track, thumb_normal, thumb_hi = scale_art
        track_w = track.width()
        if theme.slider_shape == "pill":
            # Smooth 4x-supersampled anti-aliased rounded track and circular crimson orb knob (EllesmereUI style).
            aa = 4
            bg_rgba = hex_to_rgba(theme.panel)
            t_img = Image.new("RGBA", (track_w * aa, 14 * aa), bg_rgba)
            td = ImageDraw.Draw(t_img)
            td.rounded_rectangle((1 * aa, 5 * aa, (track_w - 1) * aa - 1, 9 * aa - 1),
                                 radius=2 * aa, fill=hex_to_rgba(theme.line),
                                 outline=hex_to_rgba(theme.panel_border), width=aa // 2)
            t_small = t_img.resize((track_w, 14), Image.Resampling.LANCZOS).convert("RGB")
            tpx = t_small.load()
            track.put(
                " ".join("{" + " ".join(f"#{tpx[x, y][0]:02x}{tpx[x, y][1]:02x}{tpx[x, y][2]:02x}"
                                        for x in range(track_w)) + "}" for y in range(14))
            )
            for thumb, ring_hex, core_hex in (
                (thumb_normal, theme.accent, theme.accent_hi),
                (thumb_hi, theme.accent_hi, theme.primary_fg),
            ):
                k_img = Image.new("RGBA", (12 * aa, 14 * aa), bg_rgba)
                kd = ImageDraw.Draw(k_img)
                # Subtle outer dark rim + glowing circular crimson knob + bright glossy center.
                kd.ellipse((0, 1 * aa, 12 * aa - 1, 13 * aa - 1),
                           fill=hex_to_rgba(ring_hex), outline=hex_to_rgba(theme.primary, 220), width=aa // 2)
                kd.ellipse((3 * aa, 4 * aa, 9 * aa - 1, 10 * aa - 1), fill=hex_to_rgba(core_hex, 215))
                k_small = k_img.resize((12, 14), Image.Resampling.LANCZOS).convert("RGB")
                kpx = k_small.load()
                thumb.put(
                    " ".join("{" + " ".join(f"#{kpx[x, y][0]:02x}{kpx[x, y][1]:02x}{kpx[x, y][2]:02x}"
                                            for x in range(12)) + "}" for y in range(14))
                )
            return

        track.blank()
        track.put(theme.panel, to=(0, 0, track_w, 14))
        track.put(theme.line, to=(0, 5, track_w, 9))
        track.put(theme.panel_border, to=(0, 6, track_w, 8))
        for thumb, color in ((thumb_normal, theme.accent), (thumb_hi, theme.accent_hi)):
            thumb.blank()
            if theme.slider_shape == "diamond":
                thumb.put(color, to=(5, 1, 7, 13))
                thumb.put(color, to=(4, 2, 8, 12))
                thumb.put(color, to=(3, 3, 9, 11))
                thumb.put(color, to=(2, 4, 10, 10))
                thumb.put(color, to=(1, 5, 11, 9))
            else:
                thumb.put(color, to=(2, 1, 10, 13))
                thumb.put(color, to=(1, 3, 11, 11))

    def _apply_ttk_theme(self):
        theme = self._app_theme()
        self.root.configure(bg=theme.bg)
        self.root.option_add("*TCombobox*Listbox.background", theme.panel_2)
        self.root.option_add("*TCombobox*Listbox.foreground", theme.text)
        self.root.option_add("*TCombobox*Listbox.selectBackground", theme.primary)
        self.root.option_add("*TCombobox*Listbox.selectForeground", theme.primary_fg)

        style = ttk.Style(self.root)
        style.configure("Vaal.TCombobox", fieldbackground=theme.panel_2, background=theme.panel_3,
                        foreground=theme.text, arrowcolor=theme.accent, bordercolor=theme.line,
                        lightcolor=theme.panel_2, darkcolor=theme.panel_2, padding=(8, 5))
        style.map("Vaal.TCombobox", fieldbackground=[("readonly", theme.panel_2)],
                  foreground=[("readonly", theme.text)], selectbackground=[("readonly", theme.panel_2)],
                  selectforeground=[("readonly", theme.text)], bordercolor=[("focus", theme.accent)])
        style.configure("Vaal.Vertical.TScrollbar", background=theme.panel_3, troughcolor=theme.panel,
                        arrowcolor=theme.accent, bordercolor=theme.panel, lightcolor=theme.panel_3,
                        darkcolor=theme.panel_3, gripcount=0, relief="flat")
        style.map("Vaal.Vertical.TScrollbar", background=[("active", theme.accent)])
        self._repaint_scale_art(theme)

    def _load_brand_image(self, filename):
        if ImageTk is None:
            return None
        path = resolve_asset(filename, APP_DIR, DATA_DIR)
        if not path:
            return None
        try:
            with open_asset_image(path) as image:
                return image.convert("RGBA")
        except OSError:
            return None

    def _load_theme_logo(self):
        theme = self._app_theme()
        return self._load_brand_image(theme.logo_file) or self._load_brand_image("va_assets/va_artwork/vaalauras_logo.png")

    def _load_theme_wordmark(self):
        theme = self._app_theme()
        return self._load_brand_image(theme.wordmark_file) or self._load_brand_image("va_assets/va_artwork/vaalauras_wordmark.png")

    def _set_window_icons(self, logo):
        artwork = ImageEnhance.Brightness(logo).enhance(1.20)
        window_icons = [
            ImageTk.PhotoImage(artwork.resize((size, size), Image.Resampling.LANCZOS), master=self.root)
            for size in (16, 24, 32, 48, 64, 128, 256)
        ]
        self.root.iconphoto(True, *window_icons)
        # Give the main HWND its own icon for the Windows taskbar.
        self.root.iconphoto(False, *window_icons)
        self._window_icons = window_icons
        self._window_icons_theme = self._app_theme().name

    def _style_windows_title_bar(self, window):
        if sys.platform != "win32":
            return
        theme = self._app_theme()
        window.update_idletasks()
        # Tk wraps the client widget in a separate HWND for the native window frame.
        hwnd = wintypes.HWND(int(window.wm_frame(), 16))
        try:
            set_attribute = ctypes.windll.dwmapi.DwmSetWindowAttribute
        except (AttributeError, OSError):
            return
        DWMWA_USE_IMMERSIVE_DARK_MODE = 20
        DWMWA_CAPTION_COLOR = 35
        DWMWA_TEXT_COLOR = 36
        dark_mode = wintypes.BOOL(True)
        set_attribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, ctypes.byref(dark_mode), ctypes.sizeof(dark_mode))
        for attribute, color in ((DWMWA_CAPTION_COLOR, theme.panel), (DWMWA_TEXT_COLOR, theme.text)):
            # A Windows COLORREF stores the red component in its low byte.
            value = wintypes.DWORD(int.from_bytes(bytes.fromhex(color[1:]), "little"))
            set_attribute(hwnd, attribute, ctypes.byref(value), ctypes.sizeof(value))

    def _label(self, parent, text, color=None, size=10, bold=False, **kwargs):
        if color is None:
            color = self._app_theme().text
        return tk.Label(parent, text=text, bg=kwargs.pop("bg", parent["bg"]), fg=color,
                        font=("Segoe UI", size, "bold" if bold else "normal"), **kwargs)

    def _button(self, parent, text, command, primary=False, compact=False):
        theme = self._app_theme()
        normal = theme.primary if primary else theme.panel_3
        hover = theme.primary_hover if primary else theme.btn_hover
        border = theme.primary_border if primary else theme.btn_border
        fg = theme.primary_fg if primary else theme.text
        button = tk.Button(parent, text=text, command=command, bg=normal, fg=fg,
                           activebackground=hover, activeforeground=fg, disabledforeground=theme.muted,
                           relief="flat", bd=0, padx=13 if not compact else 9, pady=8 if not compact else 5,
                           font=("Segoe UI", 9, "bold"), cursor="hand2",
                           highlightthickness=1, highlightbackground=border, highlightcolor=theme.accent)
        hover_border = theme.accent_hi if (theme.name == "Modern" and primary) else (theme.panel_glow if theme.name == "Modern" else border)
        button.bind("<Enter>", lambda _e: button.config(bg=hover, highlightbackground=hover_border) if button["state"] != "disabled" else None)
        button.bind("<Leave>", lambda _e: button.config(bg=normal, highlightbackground=border))
        return button

    def _configured_alert_row(self, parent, name, details, action, command, *, delete=None):
        theme = self._app_theme()
        item = tk.Frame(parent, bg=theme.panel_2, highlightthickness=1, highlightbackground=theme.line)
        item.pack(fill="x", pady=(0, 4))
        self._button(item, action, command, compact=True).pack(side="right", padx=7, pady=6)
        if delete is not None:
            self._button(item, "Delete", delete, compact=True).pack(side="right", pady=6)
        wraplength = 120 if delete is not None else 175
        labels = tk.Frame(item, bg=theme.panel_2)
        labels.pack(side="left", fill="x", expand=True, padx=(8, 0), pady=6)
        self._label(labels, name, theme.text, 9, True, wraplength=wraplength, justify="left").pack(anchor="w")
        self._label(labels, details, theme.muted, 8, wraplength=wraplength, justify="left").pack(anchor="w")

    def _section_label(self, parent, text):
        theme = self._app_theme()
        row = tk.Frame(parent, bg=theme.panel)
        row.pack(fill="x", pady=(14, 6))
        palette = {".": theme.panel, "a": theme.accent, "h": theme.accent_hi,
                   "b": theme.primary_border, "p": theme.primary}
        upper_rows = [tuple(palette[pixel] for pixel in half + half[-2::-1])
                      for half in _SECTION_GLYPH_ROWS[theme.name]]
        image = tk.PhotoImage(master=row, width=11, height=11)
        image.put(tuple(upper_rows + upper_rows[-2::-1]))
        glyph = tk.Label(row, image=image, bg=theme.panel, bd=0, padx=0, pady=0, highlightthickness=0)
        glyph.image = image
        glyph.pack(side="left", padx=(0, 6))
        self._label(row, text, theme.accent, 9, True, bg=theme.panel).pack(side="left", padx=(0, 8))
        tk.Frame(row, bg=theme.line, height=1).pack(side="left", fill="x", expand=True, pady=(1, 0))
        return row

    def _panel(self, parent):
        theme = self._app_theme()
        panel = tk.Frame(parent, bg=theme.panel, highlightbackground=theme.panel_border, highlightthickness=1)
        build_panel_sheen(panel, theme, height=3).pack(fill="x")
        return panel

    def _build_ui(self):
        theme = self._app_theme()
        shell = tk.Frame(self.root, bg=theme.bg)
        self._shell = shell
        shell.pack(fill="both", expand=True)
        self._top_rail = build_ornament_rail(shell, theme, height=9)
        self._top_rail.pack(fill="x")
        header = tk.Frame(shell, bg=theme.bg)
        self._build_header(header)
        header.pack(fill="x")

        footer = tk.Frame(shell, bg=theme.bg)
        footer.pack(side="bottom", fill="x", padx=24, pady=(10, 10))
        self._build_footer(footer)

        content = tk.Frame(shell, bg=theme.bg)
        content.pack(fill="both", expand=True, padx=24, pady=(4, 0))
        content.columnconfigure(0, minsize=318)
        content.columnconfigure(1, weight=1)
        content.rowconfigure(0, weight=1)
        self._settings_panel = self._panel(content)
        self._settings_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self._preview_panel = self._panel(content)
        self._preview_panel.grid(row=0, column=1, sticky="nsew")
        self._build_settings_tabs(self._settings_panel)
        self._build_preview(self._preview_panel)
        if not getattr(self, "_wheel_bound", False):
            self._wheel_bound = True
            self.root.bind_all("<MouseWheel>", self._on_mousewheel)
            if sys.platform != "win32":
                self.root.bind_all("<Button-4>", self._on_mousewheel)
                self.root.bind_all("<Button-5>", self._on_mousewheel)

    def _build_header(self, header):
        theme = self._app_theme()
        size = round(54 * self.root.winfo_fpixels("1i") / 96)
        logo = self._load_theme_logo()
        if logo is not None and getattr(self, "_window_icons_theme", None) != theme.name:
            self._set_window_icons(logo)

        title_font = (theme.title_font, 27, "bold")
        wordmark = self._load_theme_wordmark()
        wm_photo = None
        wm_target_w = round(size * 4.35)
        wm_target_h = round(size * 1.63)
        wm_height = wm_target_h
        if wordmark is not None:
            wm_copy = wordmark.resize((wm_target_w, wm_target_h), Image.Resampling.LANCZOS)
            wm_photo = ImageTk.PhotoImage(wm_copy, master=self.root)
            self._header_wordmark = wm_photo
            wm_height = wm_copy.height

        banner_h = max(size + 34, wm_height)
        canvas = tk.Canvas(header, height=banner_h, bg=theme.bg, bd=0, highlightthickness=0)
        canvas.pack(fill="x")
        self._header_canvas = canvas

        logo_x = 24
        logo_y = (banner_h - size) // 2
        text_x = logo_x + (size + 10 if logo is not None else 0)
        text_y = logo_y + size // 2

        backdrop_item = canvas.create_image(0, 0, anchor="nw", tags="header_bg")
        if logo is not None:
            self._build_animated_logo(canvas, logo, size, logo_x, logo_y)
        if wm_photo is not None:
            canvas.create_image(text_x, text_y, image=wm_photo, anchor="w", tags="header_fg")
        else:
            canvas.create_text(text_x, text_y, text="VaalAuras", font=title_font,
                               fill=theme.text, anchor="w", tags="header_fg")

        badge_border = 1
        dot_size = 10
        dot_padding = (9, 5)
        label_padding = 10
        badge = tk.Frame(canvas, bg=theme.panel, highlightthickness=badge_border, highlightbackground=theme.panel_border)
        self.status_dot = tk.Canvas(badge, width=dot_size, height=dot_size, bg=theme.panel, highlightthickness=0)
        self.status_dot.pack(side="left", padx=dot_padding)
        self.status_text = self._label(badge, "Stopped", theme.muted, 9, True)
        self.status_text.pack(side="left", padx=(0, label_padding))
        badge_extra_width = 2 * badge_border + dot_size + sum(dot_padding) + label_padding
        self.hotkeys_button = self._button(canvas, "Hotkeys", self._open_hotkeys, compact=True)
        self.launch_poe2_button = self._button(canvas, "Play PoE2", self._launch_poe2, compact=True)
        btn_h = self.hotkeys_button.winfo_reqheight()
        btn_w = max(49, btn_h + 12)
        icon_size = btn_h - 6
        self.discord_button = self._header_link(
            canvas, "Discord", "https://discord.com/invite/zQyRMTszXk", "#5865f2", "va_assets/va_artwork/vaalauras_discord.png", icon_size
        )
        self.twitch_button = self._header_link(
            canvas, "Twitch", "https://www.twitch.tv/icddsayaka", "#5e3b99", "va_assets/va_artwork/vaalauras_twitch.png", icon_size
        )
        self.patreon_button = self._header_link(
            canvas, "Patreon", "https://patreon.com/SayakaNyokota", "#ff424d", "va_assets/va_artwork/vaalauras_patreon.png", icon_size
        )
        self.website_button = self._header_website_button(
            canvas, "https://vaalauras.com", icon_size
        )

        # Place each button directly on the canvas so the painted backdrop shows cleanly between them.
        gap = 8
        right_items = (
            (badge, None),
            (self.discord_button, btn_w),
            (self.twitch_button, btn_w),
            (self.patreon_button, btn_w),
            (self.website_button, btn_w),
            (self.launch_poe2_button, self.launch_poe2_button.winfo_reqwidth()),
            (self.hotkeys_button, self.hotkeys_button.winfo_reqwidth()),
        )
        self._header_action_windows = []
        for widget, item_w in right_items:
            kwargs = {"window": widget, "height": btn_h, "anchor": "e"}
            if item_w is not None:
                kwargs["width"] = item_w
            self._header_action_windows.append((canvas.create_window(0, banner_h // 2, **kwargs), widget, item_w))
        bg_state = {"width": 0, "photo": None}

        def layout_actions(width=None):
            if not canvas.winfo_exists():
                return
            w = max(1, width if width is not None else canvas.winfo_width())
            cursor_x = max(24, w - 24)
            for win_id, widget, item_w in self._header_action_windows:
                actual_w = item_w
                if widget is badge:
                    # The label request updates before the badge frame's pack geometry.
                    actual_w = max(92, self.status_text.winfo_reqwidth() + badge_extra_width)
                    canvas.itemconfigure(win_id, width=actual_w)
                canvas.coords(win_id, cursor_x, banner_h // 2)
                cursor_x -= actual_w + gap

        self._layout_header_actions = layout_actions

        def redraw_header(event=None):
            width = max(1, event.width if event is not None else canvas.winfo_width())
            layout_actions(width)
            if width == bg_state["width"] or ImageTk is None:
                return
            bg_state["width"] = width
            art = render_header_backdrop(theme, width, banner_h)
            if art is not None:
                photo = ImageTk.PhotoImage(art, master=canvas)
                bg_state["photo"] = photo
                canvas._header_bg_photo = photo
                canvas.itemconfigure(backdrop_item, image=photo)
                canvas.tag_lower(backdrop_item)

        canvas.bind("<Configure>", redraw_header)
        return 0

    def _launch_poe2(self):
        try:
            launch_poe2()
        except OSError as error:
            messagebox.showerror("Couldn't launch Path of Exile 2", str(error), parent=self.root)

    def _header_website_button(self, parent, url, icon_size):
        button = self._button(parent, "", lambda: webbrowser.open_new_tab(url), compact=True)
        button.configure(padx=0, pady=0)
        icon = self._website_icon(max(16, round(icon_size * 0.78)), color=self._app_theme().text)
        if icon is not None:
            button.image = ImageTk.PhotoImage(icon, master=parent)
            button.configure(image=button.image)
        else:
            button.configure(text="Web")
        return button

    @staticmethod
    def _website_icon(size, color=None):
        if ImageTk is None:
            return None
        scale = 4
        glyph = size * scale
        img = Image.new("RGBA", (glyph, glyph), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        ink = hex_to_rgba(color or get_app_theme().text)
        stroke = max(5, round(glyph * 0.085))
        thin = max(4, round(glyph * 0.07))
        pad = stroke // 2 + 2
        draw.ellipse([pad, pad, glyph - pad - 1, glyph - pad - 1], outline=ink, width=stroke)
        cx = (glyph - 1) / 2.0
        cy = (glyph - 1) / 2.0
        radius = (glyph - 2 * pad) / 2.0
        rx = radius * 0.48
        draw.ellipse([cx - rx, pad, cx + rx, glyph - pad - 1], outline=ink, width=thin)
        draw.line([(pad + 1, cy), (glyph - pad - 2, cy)], fill=ink, width=thin)
        return img.resize((size, size), Image.Resampling.LANCZOS)

    def _header_link(self, parent, text, url, color, filename, icon_size):
        button = self._button(parent, text, lambda: webbrowser.open_new_tab(url), compact=True)
        button.configure(padx=0, pady=0, bg=color, activebackground=color, highlightbackground=color)
        button.unbind("<Enter>")
        button.unbind("<Leave>")
        logo = self._load_brand_image(filename)
        if logo is not None:
            logo.thumbnail((icon_size, icon_size), Image.Resampling.LANCZOS)
            button.image = ImageTk.PhotoImage(logo, master=parent)
            button.configure(image=button.image)
        return button

    def _open_hotkeys(self):
        window = getattr(self, "_hotkeys_window", None)
        if window is not None and window.winfo_exists():
            window.lift()
            return
        theme = self._app_theme()
        window = self._hotkeys_window = tk.Toplevel(self.root, bg=theme.panel)
        window.title("VaalAuras Hotkeys")
        window.transient(self.root)
        window.resizable(False, False)
        build_ornament_rail(window, theme, height=7).pack(fill="x")
        content = tk.Frame(window, bg=theme.panel, padx=16, pady=14)
        content.pack(fill="both", expand=True)
        self._label(content, "Hotkeys", theme.accent_hi, 16, True).pack(anchor="w")
        self._label(content, "Choose Rebind, then press one key with up to two modifiers (Ctrl, Shift, Alt).",
                    theme.muted, 9, wraplength=440, justify="left").pack(anchor="w", pady=(3, 10))

        active = None
        rows = {}

        def refresh():
            listener = self._hotkeys
            unavailable = listener.unavailable if listener is not None else HOTKEY_LABELS
            for action, (label, button) in rows.items():
                chord = hotkey_label(self.settings["hotkeys"][action])
                available = action not in unavailable or (action == "unlock" and sys.platform == "win32")
                label.configure(text=chord if available else f"{chord} (unavailable)",
                                fg=theme.accent_hi if available else theme.muted)
                button.configure(text="Press keys" if action == active else "Rebind")

        def begin(action):
            nonlocal active
            if active is None:
                self._begin_hotkey_capture()
            active = action
            for name, (_, button) in rows.items():
                button.configure(text="Press keys" if name == action else "Rebind")
            notice.configure(text="")
            cancel.configure(state="normal")
            rows[action][1].focus_set()

        def finish(binding=None):
            nonlocal active
            action, active = active, None
            message = self._finish_hotkey_capture(action if binding else None, binding)
            notice.configure(text=message or "")
            cancel.configure(state="disabled")
            refresh()
            close_button.focus_set()

        def capture(event, action):
            if action != active:
                return None
            binding = hotkey_from_event(event)
            if binding is not None:
                finish(binding)
            else:
                notice.configure(text="Press one key with up to two modifiers.")
            return "break"

        def close():
            if active is not None:
                finish()
            window.destroy()

        def cancel_if_focus_moved(action):
            if active == action and window.focus_displayof() != rows[action][1]:
                finish()

        for action, description in HOTKEY_LABELS.items():
            row = self._panel(content)
            row.pack(fill="x", pady=(0, 4))
            line = tk.Frame(row, bg=theme.panel, padx=8, pady=5)
            line.pack(fill="x")
            self._label(line, description, theme.text, 9, True).pack(side="left")
            button = self._button(line, "Rebind", lambda name=action: begin(name), compact=True)
            button.configure(width=10)
            button.pack(side="right")
            button.bind("<KeyPress>", lambda event, name=action: capture(event, name))
            button.bind("<FocusOut>", lambda event, name=action: self.root.after_idle(cancel_if_focus_moved, name))
            label = self._label(line, "", theme.accent_hi, 9)
            label.pack(side="right", padx=8)
            rows[action] = label, button

        notice = self._label(content, "", theme.red, 9, wraplength=440, justify="left")
        notice.pack(anchor="w", pady=(2, 5))
        footer = tk.Frame(content, bg=theme.panel)
        footer.pack(fill="x")
        close_button = self._button(footer, "Close", close, compact=True)
        close_button.pack(side="right")
        cancel = self._button(footer, "Cancel rebind", finish, compact=True)
        cancel.configure(state="disabled")
        cancel.pack(side="right", padx=(0, 6))
        refresh()
        window.protocol("WM_DELETE_WINDOW", close)
        window.bind("<Escape>", lambda _event: close())
        window._close_hotkeys_panel = close
        self._style_windows_title_bar(window)
        close_button.focus_set()

    def _dispatch_logo_pointer(self, event):
        tracker = getattr(self, "_logo_tracker", None)
        if tracker is not None:
            tracker(event)

    def _build_animated_logo(self, canvas, logo, size, x0, y0):
        prev_anim = getattr(self, "_logo_eye_anim", None)
        if prev_anim is not None:
            prev_anim.stop()
        neutral = logo.resize((size, size), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(neutral, master=self.root)
        canvas._logo_photo = photo
        canvas.create_image(x0, y0, image=photo, anchor="nw", tags="header_fg")

        eye_x, eye_y = EYE_CENTER
        center_x = x0 + eye_x * size / logo.width
        center_y = y0 + eye_y * size / logo.height

        def render_eye(dx, dy, blink):
            if not canvas.winfo_exists():
                return
            frame = neutral
            if dx or dy or blink > 0.005:
                frame = logo_with_gaze(logo, dx, dy, blink=blink).resize((size, size), Image.Resampling.LANCZOS)
            photo.paste(frame)

        anim = EyeAnimationController(canvas, render_eye, allow_twitch_lock=False)
        anim.start()
        self._logo_eye_anim = anim

        def track_pointer(event):
            if not canvas.winfo_exists():
                return
            x = event.x_root - self.root.winfo_rootx()
            y = event.y_root - self.root.winfo_rooty()
            if not (0 <= x < self.root.winfo_width() and 0 <= y < self.root.winfo_height()):
                anim.set_pointer_gaze(0, 0)
            elif event.type != tk.EventType.Leave:
                dx = event.x_root - canvas.winfo_rootx() - center_x
                dy = event.y_root - canvas.winfo_rooty() - center_y
                distance = max(size, math.hypot(dx, dy))
                anim.set_pointer_gaze(round(9 * dx / distance), round(9 * dy / distance))

        self._logo_tracker = track_pointer
        if not getattr(self, "_logo_pointer_bound", False):
            self._logo_pointer_bound = True
            for sequence in ("<Enter>", "<Motion>", "<Leave>"):
                self.root.bind(sequence, self._dispatch_logo_pointer, add="+")
        canvas.bind("<Unmap>", lambda _event: anim.set_pointer_gaze(0, 0), add="+")
        canvas.bind("<Destroy>", lambda event: anim.stop() if event.widget is canvas else None, add="+")

    def _build_footer(self, footer):
        theme = self._app_theme()
        build_ornament_rail(footer, theme, height=4).pack(fill="x", pady=(0, 10))
        actions = tk.Frame(footer, bg=theme.bg)
        actions.pack(fill="x")
        self.overlay_btn = self._button(actions, "Start overlay", self._toggle_overlay, primary=True)
        self.overlay_btn.configure(width=17)
        self.overlay_btn.pack(side="left")
        self.overlay_test_btn = self._button(actions, "Test overlay", self.toggle_test_overlay)
        self.overlay_test_btn.pack(side="left", padx=(6, 0))
        self._button(actions, "Unlock layout", self._open_layout_editor).pack(side="left", padx=6)
        self.calibrate_btn = self._button(actions, "Recalibration", self.request_calibration)
        self.calibrate_btn.pack(side="right")
        self.setup_btn = self._button(actions, "Setup", lambda: self._select_settings_tab("Setup"))
        self.setup_btn.pack(side="right", padx=(0, 6))
        disclaimer = "This product isn't affiliated with or endorsed by Grinding Gear Games in any way."
        self.affiliation_note = tk.Label(
            actions,
            text="  ".join(disclaimer.split()),
            bg=theme.bg,
            fg=theme.muted,
            font=("Segoe UI", 10, "bold italic"),
            anchor="center",
            justify="center",
            width=1,
        )
        self.affiliation_note.pack(side="left", fill="both", expand=True, padx=10)

        def wrap_disclaimer(event):
            width = max(1, event.width - 4)
            if int(self.affiliation_note.cget("wraplength")) != width:
                self.affiliation_note.configure(wraplength=width)

        self.affiliation_note.bind("<Configure>", wrap_disclaimer)
        self.detection_note = self._label(footer, "", theme.muted, 8, anchor="w", justify="left", width=1)
        self.detection_note.pack(fill="x", pady=(4, 0))

        def wrap_note(event):
            if int(event.widget.cget("wraplength")) != event.width:
                event.widget.configure(wraplength=event.width)

        self.detection_note.bind("<Configure>", wrap_note)

    def _sync_overlay_button(self):
        if self.stop_event is None or self.stop_event.is_set():
            label = "Start overlay"
        elif self._calibration_only:
            label = "Cancel calibration"
        else:
            label = "Stop overlay"
        self.overlay_btn.configure(text=label)

    def _build_settings_tabs(self, parent):
        theme = self._app_theme()
        tabs = tk.Frame(parent, bg=theme.panel_2)
        tabs.pack(fill="x")
        self._settings_tabs = {}
        self._settings_tab_dividers = []
        pages = (("Bars", self._build_bar_settings), ("Skills", self._build_skill_settings),
                 ("Buffs", lambda parent: self._build_effect_settings(parent, "buffs")),
                 ("Debuffs", lambda parent: self._build_effect_settings(parent, "debuffs")),
                 ("Utility", self._build_utility_settings), ("Sounds", self._build_sound_settings))
        for index, (title, _) in enumerate(pages):
            if index > 0:
                sep_col = tk.Frame(tabs, bg=theme.panel_2, width=1)
                sep_col.pack(side="left", fill="y")
                sep_col.pack_propagate(False)
                tk.Frame(sep_col, bg=theme.line, height=2).pack(side="bottom", fill="x")
                divider = tk.Frame(sep_col, bg=theme.panel_border, width=1)
                divider.pack(side="top", fill="y", expand=True, pady=(7, 7))
                self._settings_tab_dividers.append(divider)
            holder = tk.Frame(tabs, bg=theme.panel_2)
            holder.pack(side="left", fill="x", expand=True)
            button = tk.Button(holder, text=title, font=("Segoe UI", 9, "bold"),
                               bg=theme.panel_2, fg=theme.muted, cursor="hand2", relief="flat", bd=0,
                               activeforeground=theme.text, activebackground=theme.panel_3, pady=10,
                               highlightthickness=1, highlightbackground=theme.panel_2, highlightcolor=theme.accent,
                               command=lambda page=title: self._select_settings_tab(page))
            button.pack(fill="x")
            rule = tk.Frame(holder, bg=theme.line, height=2)
            rule.pack(fill="x")
            self._settings_tabs[title] = button, rule

        scroll_wrap = tk.Frame(parent, bg=theme.panel)
        scroll_wrap.pack(fill="both", expand=True)
        self.scroll_canvas = tk.Canvas(scroll_wrap, bg=theme.panel, highlightthickness=0, bd=0, width=299)
        scrollbar = ttk.Scrollbar(scroll_wrap, orient="vertical", style="Vaal.Vertical.TScrollbar")
        self._scroll_controller = SmoothCanvasScroller(self.scroll_canvas, scrollbar)
        self.scroll_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.scroll_canvas.pack(side="left", fill="both", expand=True)
        self.scroll_inner = tk.Frame(self.scroll_canvas, bg=theme.panel)
        self.scroll_window_id = self.scroll_canvas.create_window((0, 0), window=self.scroll_inner, anchor="nw")
        self.scroll_inner.bind("<Configure>", lambda _e: self.scroll_canvas.configure(
            scrollregion=self.scroll_canvas.bbox("all")))
        self.scroll_canvas.bind("<Configure>", lambda event: self.scroll_canvas.itemconfigure(
            self.scroll_window_id, width=event.width))

        self._settings_pages = {}
        self._effect_bar_selectors = {}
        self._configured_effect_lists = {}
        for title, build in (*pages, ("Setup", self._build_setup_settings)):
            page = tk.Frame(self.scroll_inner, bg=theme.panel)
            self._settings_pages[title] = page
            build(page)
        self._select_settings_tab("Setup")

    def _scroll_settings_to(self, fraction=0):
        scroller = getattr(self, "_scroll_controller", None)
        if scroller is not None and scroller.canvas is self.scroll_canvas:
            scroller.moveto(fraction, immediate=True)
        elif self.scroll_canvas is not None:
            self.scroll_canvas.yview_moveto(fraction)

    def _select_settings_tab(self, selected):
        if getattr(self, "_settings_page", None) == selected:
            return
        theme = self._app_theme()
        self._settings_page = selected
        if selected == "Sounds":
            self._refresh_sound_settings()
        elif selected.lower() in self._configured_effect_lists:
            self._refresh_configured_effects(selected.lower())
        self.setup_btn.configure(highlightbackground=theme.accent if selected == "Setup" else theme.btn_border)
        active_fg = theme.text if theme.name == "Modern" else theme.accent_hi
        for title, (button, rule) in self._settings_tabs.items():
            active = selected == title
            button.config(bg=theme.panel if active else theme.panel_2,
                          fg=active_fg if active else theme.muted)
            rule.config(bg=theme.accent if active else theme.line)
        for title, page in self._settings_pages.items():
            if selected == title:
                page.pack(fill="both", padx=15, pady=(8, 14))
            else:
                page.pack_forget()
        self._scroll_settings_to()

    def _on_mousewheel(self, event):
        widget = self.root.winfo_containing(event.x_root, event.y_root)
        if widget is None or widget.winfo_class() in ("TScale", "Spinbox", "TCombobox", "Entry"):
            return
        while widget is not None:
            if widget == self.scroll_canvas:
                if getattr(event, "num", None) == 4:
                    notches = -1
                elif getattr(event, "num", None) == 5:
                    notches = 1
                else:
                    notches = -int(event.delta) if sys.platform == "darwin" else -int(event.delta / 120)
                if notches:
                    scroller = getattr(self, "_scroll_controller", None)
                    if scroller is not None and scroller.canvas is self.scroll_canvas:
                        scroller.scroll(notches, "units")
                    else:
                        self.scroll_canvas.yview_scroll(notches, "units")
                return
            widget = getattr(widget, "master", None)

    def _field(self, parent, title):
        theme = self._app_theme()
        row = tk.Frame(parent, bg=theme.panel)
        row.pack(fill="x", pady=4)
        self._label(row, title, theme.text, 9).pack(side="left", padx=(0, 8))
        return row

    def _choice(self, parent, title, variable, choices, callback, width=15, editable=False):
        row = self._field(parent, title)
        combo = ttk.Combobox(row, state="normal" if editable else "readonly", values=choices, textvariable=variable,
                             width=width, style="Vaal.TCombobox")
        combo.pack(side="right")
        combo.bind("<<ComboboxSelected>>", lambda _event: callback())
        return combo

    def _current_overlay_theme_label(self):
        themes = {overlay_theme(self.settings, module) for module in OVERLAY_THEME_MODULES}
        return next(iter(themes)) if len(themes) == 1 else MIXED_VALUE

    def _build_theme_settings(self, parent):
        overlay_var = tk.StringVar(value=self._current_overlay_theme_label())
        app_var = tk.StringVar(value=app_theme_name(self.settings))

        def update_wing_control():
            visible = overlay_theme(self.settings, "bars") == "Divinity"
            if visible:
                if not wings.winfo_manager():
                    wings.pack(fill="x", pady=2, after=overlay_row)
            else:
                wings.pack_forget()

        def change_overlay_theme():
            chosen = overlay_var.get()
            if chosen not in OVERLAY_GRAPHICS:
                overlay_var.set(self._current_overlay_theme_label())
                return
            self.settings["overlay_graphics"] = chosen
            self.settings["overlay_themes"].clear()
            update_wing_control()
            self._appearance_changed()
            self._refresh_preview()

        def change_app_theme():
            chosen = app_var.get()
            if chosen not in APP_THEMES:
                app_var.set(app_theme_name(self.settings))
                return
            if chosen == self.settings.get("app_theme"):
                return
            self.settings["app_theme"] = chosen
            self._apply_app_theme()
            self._schedule_save()

        self.overlay_theme_combo = self._choice(
            parent, "Overlay theme", overlay_var, OVERLAY_GRAPHICS, change_overlay_theme, width=16
        )
        overlay_row = self.overlay_theme_combo.master
        wings = self._check(parent, "Show wing ornaments", "show_divinity_wings")
        self.divinity_wings_check = wings
        update_wing_control()
        self.app_theme_combo = self._choice(
            parent, "App Theme", app_var, APP_THEMES, change_app_theme, width=16
        )

    def _apply_app_theme(self):
        self._apply_ttk_theme()
        self._style_windows_title_bar(self.root)
        tab = getattr(self, "_settings_page", None) or "Setup"
        mode = self.preview_mode.get() if hasattr(self, "preview_mode") else "Sample"
        note_text = self.detection_note.cget("text") if hasattr(self, "detection_note") else ""
        selected_bars = getattr(self, "_selected_bars", ("life",))
        inspected_bar = getattr(self, "_inspected_bar", "life")
        selected_effects = getattr(self, "_selected_effect_slots", ())
        selected_skill_elements = getattr(self, "_selected_skill_elements", ())

        menu = getattr(self, "_preview_layout_menu", None)
        if menu is not None:
            menu.dismiss(restore_focus=False)
        shell = getattr(self, "_shell", None)
        if shell is not None and shell.winfo_exists():
            shell.destroy()
        for controls in (
            getattr(self, "_layout_controls", None),
            getattr(self, "swatches", None),
            getattr(self, "_effect_ui", None),
            getattr(self, "_effect_add_buttons", None),
            getattr(self, "_skill_name_vars", None),
            getattr(self, "_skill_cd_vars", None),
            getattr(self, "_skill_key_labels", None),
            getattr(self, "_skill_key_vars", None),
            getattr(self, "_exerted_counter_widgets", None),
        ):
            if controls is not None:
                controls.clear()
        self._settings_page = None
        self._bar_drag = self._drag_source = self._drag_target = None
        self._preview_fit_key = self._last_preview_sig = None
        self._last_ui_status = None
        self._selected_bars = selected_bars
        self._inspected_bar = inspected_bar
        self._selected_effect_slots = selected_effects
        self._selected_skill_elements = selected_skill_elements

        self._build_ui()
        self._select_settings_tab(tab)
        if hasattr(self, "preview_mode"):
            self.preview_mode.set(mode)
        if hasattr(self, "_sync_monitor_controls"):
            self._sync_monitor_controls()
        if hasattr(self, "_sync_gpu_controls"):
            self._sync_gpu_controls()
        if hasattr(self, "stop_event"):
            self._sync_overlay_button()
        if hasattr(self, "overlay_test_btn"):
            self.overlay_test_btn.configure(
                text="Stop test" if getattr(self, "overlay_test_mode", False) else "Test overlay"
            )
        if hasattr(self, "status"):
            self._update_status()
        if hasattr(self, "detection_note"):
            self.detection_note.config(text=note_text)
        self._refresh_preview()

        hotkeys_window = getattr(self, "_hotkeys_window", None)
        if hotkeys_window is not None and hotkeys_window.winfo_exists():
            hotkeys_window._close_hotkeys_panel()
            self._open_hotkeys()

    def _build_layout_specific_switch(self, parent, module):
        theme = self._app_theme()
        card = tk.Frame(parent, bg=theme.panel_2, padx=8, pady=6,
                        highlightthickness=1, highlightbackground=theme.line)
        card.pack(fill="x", pady=(6, 4))
        scoped = self.settings.setdefault("layout_specific_config", {})
        var = tk.BooleanVar(value=bool(scoped.get(module, False)))
        state_badge = self._label(card, "", theme.muted, 8, True, bg=theme.panel_2)
        state_badge.pack(side="right")

        def sync_visual():
            enabled = bool(var.get())
            state_badge.configure(text="Per layout" if enabled else "Shared",
                                  fg=theme.accent_hi if enabled else theme.muted)
            card.configure(highlightbackground=theme.accent if enabled else theme.line)

        def toggle():
            scoped[module] = bool(var.get())
            sync_visual()
            self._schedule_save()

        check = tk.Checkbutton(
            card, text="Layout-specific config", variable=var, command=toggle,
            bg=theme.panel_2, fg=theme.text, selectcolor=theme.panel_3,
            activebackground=theme.panel_2, activeforeground=theme.accent_hi,
            font=("Segoe UI", 9, "bold"), bd=0, highlightthickness=0, cursor="hand2", anchor="w",
        )
        check.pack(side="left")
        sync_visual()
        return check

    def _build_bar_settings(self, parent):
        theme = self._app_theme()
        self._slider(parent, "Alpha", "overlay_alpha.bars", 0, 100, 1, "%")
        self._build_layout_specific_switch(parent, "bars")
        self._section_label(parent, "Appearance")
        self.bar_name = tk.StringVar()
        self.bar_border = tk.StringVar()
        self.bar_height = tk.StringVar()
        self.bar_width = tk.StringVar()
        self.bar_font = tk.StringVar()
        self.bar_font_size = tk.StringVar()
        self.bar_text_format = tk.StringVar()
        self.bar_text_alignment = tk.StringVar()
        self.bar_keep_width = tk.StringVar()
        self._choice(parent, "Bar", self.bar_name, tuple(BAR_LABELS.values()), self._select_bar_from_menu)
        self._choice(parent, "Border", self.bar_border, ("Rounded", "Square"),
                     lambda: self._apply_bar_style("border", self.bar_border.get()))
        height_row = self._field(parent, "Height (px)")
        height_picker = self._spinbox(height_row, self.bar_height, *BAR_HEIGHT_RANGE, 1,
                                      command=self._commit_bar_height)
        height_picker.bind("<Return>", self._commit_bar_height)
        height_picker.bind("<FocusOut>", self._commit_bar_height)
        width_picker = self._spinbox(self._field(parent, "Width (px, 0 = auto)"), self.bar_width,
                                     *BAR_WIDTH_RANGE, 1, command=self._commit_bar_width)
        width_picker.bind("<Return>", self._commit_bar_width)
        width_picker.bind("<FocusOut>", self._commit_bar_width)
        self._font_families = sorted({f for f in tkfont.families(self.root) if not f.startswith("@")}, key=str.casefold)
        font_picker = self._choice(parent, "Font", self.bar_font, self._font_families,
                                   self._commit_bar_font, editable=True)
        font_picker.configure(postcommand=lambda: font_picker.configure(values=self._font_matches_for_menu()))
        font_picker.bind("<Return>", self._commit_bar_font)
        font_picker.bind("<Escape>", lambda _event: self.bar_font.set(self._bar_style_value("font")))
        self._choice(parent, "Font size", self.bar_font_size, ("Auto", *range(8, 37)), self._commit_bar_font_size)
        self._choice(parent, "Text format", self.bar_text_format, BAR_TEXT_FORMATS,
                     lambda: self._apply_bar_style("text_format", self.bar_text_format.get()))
        self._choice(parent, "Text alignment", self.bar_text_alignment, tuple(BAR_TEXT_ANCHORS),
                     lambda: self._apply_bar_style("text_alignment", self.bar_text_alignment.get()))
        color_row = self._field(parent, "Fill color")
        self.bar_color = self._button(color_row, "", lambda: self._pick_color(self._bar_editor_selection()[-1]),
                                      compact=True)
        self.bar_color.pack(side="right")
        self.bar_fill_texture = tk.StringVar()
        self.bar_fill_texture_row = self._choice(
            parent, "Fill texture", self.bar_fill_texture, FILL_TEXTURES,
            lambda: self._apply_bar_style("fill_texture", self.bar_fill_texture.get()),
        ).master
        self.bar_overflow_controls = tk.Frame(parent, bg=theme.panel)
        overflow_row = self._field(self.bar_overflow_controls, "Overflow color")
        self.bar_overflow_color = self._button(overflow_row, "", self._pick_overflow_color, compact=True)
        self.bar_overflow_color.pack(side="right")
        self._button(overflow_row, "Reset", self._reset_overflow_color, compact=True).pack(side="right", padx=(0, 5))
        self.bar_overflow_texture = tk.StringVar()
        self._choice(self.bar_overflow_controls, "Overflow texture", self.bar_overflow_texture, OVERFLOW_TEXTURES,
                     self._commit_overflow_texture)
        self.bar_preview_overflow = tk.BooleanVar(value=False)
        self._themed_checkbox(self.bar_overflow_controls, "Preview overflow", self.bar_preview_overflow,
                              self._refresh_preview).pack(fill="x", pady=2)
        tk.Checkbutton(parent, text="Keep width when snapping", variable=self.bar_keep_width,
                       onvalue="1", offvalue="0", tristatevalue=MIXED_VALUE, command=self._set_keep_bar_width,
                       bg=theme.panel, fg=theme.text, selectcolor=theme.panel_2, activebackground=theme.panel,
                       activeforeground=theme.accent_hi, font=("Segoe UI", 9), bd=0,
                       highlightthickness=0, cursor="hand2", anchor="w").pack(fill="x", pady=2)
        self._sync_bar_editor()
        self._check(parent, "Show resource values", "show_text")
        self._slider(parent, "Low life threshold", "low_life", 0.05, 0.95, 0.05, "%")
        self._slider(parent, "Low mana threshold", "low_mana", 0.05, 0.95, 0.05, "%")
        self._section_label(parent, "Colors")
        color_grid = tk.Frame(parent, bg=theme.panel)
        color_grid.pack(fill="x")
        for index, (color, label, toggle) in enumerate((
            ("life_low", "Low life", "show_low_life_color"),
            ("mana_low", "Low mana", "show_low_mana_color"),
            ("rage_full", "Full Rage", "show_full_rage_color"),
            ("darkness_full", "Full Darkness", "show_full_darkness_color"),
        )):
            self._color_swatch(color_grid, color, label, index, toggle=toggle)
        self._color_swatch(color_grid, "bg", "Bar background", 4)
        self._section_label(parent, "Low resource border glow")
        self._check(parent, "Glow on low life", "life_low_glow")
        self._check(parent, "Glow on low mana", "mana_low_glow")
        glow_grid = tk.Frame(parent, bg=theme.panel)
        glow_grid.pack(fill="x")
        self._color_swatch(glow_grid, "life_low_glow", "Life glow", 0)
        self._color_swatch(glow_grid, "mana_low_glow", "Mana glow", 1)
        self.bar_controls = tk.Frame(parent, bg=theme.panel)
        self.bar_controls.pack(fill="x")
        self._bar_visibility_vars = {name: tk.BooleanVar() for name in STAT_NAMES}
        self._render_bar_controls()

    def _select_bar_from_menu(self):
        name = next(name for name, label in BAR_LABELS.items() if label == self.bar_name.get())
        self._select_bars((name,))
        self.preview.focus_set()

    def _select_bars(self, names):
        self._selected_effect_slots = ()
        self._selected_skill_elements = ()
        self._selected_bars = names
        self._sync_bar_editor()
        self._refresh_preview()

    @staticmethod
    def _common_value(values):
        values = iter(values)
        first = next(values)
        return first if all(value == first for value in values) else MIXED_VALUE

    def _bar_editor_selection(self):
        return self._selected_bars or (self._inspected_bar,)

    def _bar_style_value(self, field):
        return self._common_value(self.settings["bar_styles"][name][field] for name in self._bar_editor_selection())

    def _apply_bar_style(self, field, value):
        if value == self._bar_style_value(field):
            return
        for name in self._bar_editor_selection():
            self.settings["bar_styles"][name][field] = value
        if field == "height":
            self._render_bar_controls()
        self._appearance_changed()
        self._refresh_preview()

    def _commit_bar_height(self, _event=None):
        low, high = BAR_HEIGHT_RANGE
        try:
            height = max(low, min(high, int(self.bar_height.get())))
        except ValueError:
            height = self._bar_style_value("height")
        else:
            self._apply_bar_style("height", height)
        self.bar_height.set(str(height))

    def _commit_bar_width(self, _event=None):
        low, high = BAR_WIDTH_RANGE
        try:
            width = max(low, min(high, int(self.bar_width.get())))
        except ValueError:
            width = self._bar_style_value("fixed_width")
        else:
            self._apply_bar_style("fixed_width", width)
        self.bar_width.set(str(width))
        self._sync_bar_editor()

    def _set_keep_bar_width(self):
        keep = self.bar_keep_width.get() == "1"
        bars, _, _, _, _ = self._layout_geometry()
        for name in self._bar_editor_selection():
            style = self.settings["bar_styles"][name]
            if keep:
                style["fixed_width"] = style["fixed_width"] or bars.get(name, (0, 0, BAR_W))[2]
            else:
                style["fixed_width"] = 0
        self._sync_bar_editor()
        self._appearance_changed()
        self._refresh_preview()

    def _font_matches(self):
        query = self.bar_font.get().strip().casefold()
        matches = [font for font in self._font_families if query in font.casefold()]
        return sorted(matches, key=lambda font: (font.casefold() != query, not font.casefold().startswith(query)))

    def _font_matches_for_menu(self):
        query = self.bar_font.get().strip()
        if not query or query == self._bar_style_value("font"):
            return self._font_families
        return self._font_matches()

    def _commit_bar_font(self, _event=None):
        if self.bar_font.get().strip():
            matches = self._font_matches()
            if matches:
                self._apply_bar_style("font", matches[0])
        self.bar_font.set(self._bar_style_value("font"))
        return "break"

    def _commit_bar_font_size(self):
        size = self.bar_font_size.get()
        self._apply_bar_style("size", 0 if size == "Auto" else int(size))

    def _sync_bar_editor(self):
        names = self._bar_editor_selection()
        self._inspected_bar = names[-1]
        self.bar_name.set(BAR_LABELS[names[0]] if len(names) == 1 else f"{len(names)} selected")
        self.bar_border.set(self._bar_style_value("border"))
        self.bar_height.set(str(self._bar_style_value("height")))
        self.bar_width.set(str(self._bar_style_value("fixed_width")))
        self.bar_font.set(self._bar_style_value("font"))
        size = self._bar_style_value("size")
        self.bar_font_size.set(str(size) if size else "Auto")
        self.bar_text_format.set(self._bar_style_value("text_format"))
        self.bar_text_alignment.set(self._bar_style_value("text_alignment"))
        self.bar_fill_texture.set(self._bar_style_value("fill_texture"))
        if all(name in OVERFLOW_COLORS for name in names):
            self.bar_overflow_controls.pack(fill="x", after=self.bar_fill_texture_row)
            self.bar_overflow_texture.set(self._bar_style_value("overflow_texture"))
        else:
            self.bar_overflow_controls.pack_forget()
            self.bar_preview_overflow.set(False)
        keep_width = self._common_value(bool(self.settings["bar_styles"][name]["fixed_width"]) for name in names)
        self.bar_keep_width.set(MIXED_VALUE if keep_width == MIXED_VALUE else str(int(keep_width)))
        self._update_bar_swatch()

    def _update_bar_swatch(self):
        theme = self._app_theme()
        value = self._common_value(self.settings["colors"][name] for name in self._bar_editor_selection())
        color = theme.panel_2 if value == MIXED_VALUE else value
        r, g, b = self.root.winfo_rgb(color)
        ink = "#160e0e" if (299 * r + 587 * g + 114 * b) > 36000000 else "#ffffff"
        self.bar_color.config(text=MIXED_VALUE if value == MIXED_VALUE else color.upper(),
                              bg=color, activebackground=color, fg=ink, activeforeground=ink)
        self.bar_color.bind("<Leave>", lambda _e: self.bar_color.config(bg=color))
        self.bar_color.bind("<Enter>", lambda _e: self.bar_color.config(bg=color))
        self._update_overflow_swatch()

    def _update_overflow_swatch(self):
        if not self.bar_overflow_controls.winfo_manager():
            return
        value = self._common_value(_resource_overflow_color(self.settings, name)
                                   for name in self._bar_editor_selection())
        color = self._app_theme().panel_2 if value == MIXED_VALUE else value
        r, g, b = self.root.winfo_rgb(color)
        ink = "#160e0e" if 299 * r + 587 * g + 114 * b > 36000000 else "#ffffff"
        swatch = self.bar_overflow_color
        swatch.config(text=MIXED_VALUE if value == MIXED_VALUE else color.upper(),
                      bg=color, activebackground=color, fg=ink, activeforeground=ink)
        for event in ("<Enter>", "<Leave>"):
            swatch.bind(event, lambda _, shade=color: swatch.config(bg=shade))

    def _preview_bar_overflow(self):
        self.bar_preview_overflow.set(True)
        self._update_overflow_swatch()
        self._refresh_preview()

    def _commit_overflow_texture(self):
        self.bar_preview_overflow.set(True)
        texture = self.bar_overflow_texture.get()
        if texture == self._bar_style_value("overflow_texture"):
            self._refresh_preview()
        else:
            self._apply_bar_style("overflow_texture", texture)

    def _pick_overflow_color(self):
        names = self._bar_editor_selection()
        color = ask_themed_color(
            self.root, initial_color=_resource_overflow_color(self.settings, names[-1]),
            title="Choose overflow color", theme=self._app_theme(),
            style_window=self._style_windows_title_bar,
        )
        if color:
            for name in names:
                self.settings["bar_styles"][name]["overflow_color"] = color
            self._appearance_changed()
            self._preview_bar_overflow()

    def _reset_overflow_color(self):
        for name in self._bar_editor_selection():
            self.settings["bar_styles"][name]["overflow_color"] = OVERFLOW_COLORS[name]
        self._appearance_changed()
        self._preview_bar_overflow()

    def _build_setup_settings(self, parent):
        theme = self._app_theme()
        self._section_label(parent, "Themes")
        self._build_theme_settings(parent)
        self._section_label(parent, "Overlay position")
        self._slider(parent, "Center gap", "gap", 0, 600, 5, " px")
        self._spin(parent, "Horizontal center", "center_x", 0, 3840, 10)
        self._spin(parent, "Vertical position", "frame_y", 0, 2160, 10)
        self._check(parent, "Show overlay in hideouts & towns", "show_overlay_in_hideouts")
        self._section_label(parent, "Detection")
        row = self._field(parent, "Monitor")
        self.monitor_combo = ttk.Combobox(row, state="readonly", width=16, style="Vaal.TCombobox")
        self.monitor_combo.pack(side="right")
        self.monitor_combo.bind("<<ComboboxSelected>>", self._monitor_changed)
        sys_row = self._field(parent, "Detection System")
        self.detection_system_combo = ttk.Combobox(
            sys_row, state="readonly", width=16,
            values=available_detection_systems(gpus=getattr(self, "gpu_options", None)),
            style="Vaal.TCombobox",
        )
        self.detection_system_combo.pack(side="right")
        self.detection_system_combo.bind("<<ComboboxSelected>>", self._detection_system_changed)
        gpu_row = self._field(parent, "GPU")
        self.gpu_combo = ttk.Combobox(gpu_row, state="readonly", width=22, style="Vaal.TCombobox")
        self.gpu_combo.pack(side="right")
        self.gpu_combo.bind("<<ComboboxSelected>>", self._gpu_changed)
        self.detection_system_hint = self._label(
            parent, "", theme.accent, 8, wraplength=250, justify="left"
        )
        self._sync_gpu_controls()
        self._slider(parent, "Reading interval", "poll_delay", 0.02, 2.00, 0.01, " s")
        self._button(parent, "Debug dump", self.debug_dump_zones, compact=True).pack(anchor="w", pady=(8, 0))

        self._section_label(parent, "Performance & Session")
        perf_cfg = self.settings.get("perf_monitor", {})
        self._perf_enabled_var = tk.BooleanVar(value=bool(perf_cfg.get("enabled", False)))
        self._perf_overlay_var = tk.BooleanVar(value=bool(perf_cfg.get("show_overlay", False)))
        self._perf_pos_var = tk.StringVar(value=perf_cfg.get("overlay_position", PERF_OVERLAY_POSITIONS[0]))
        self._perf_enabled_chk = self._themed_checkbox(
            parent, "Enable performance graph", self._perf_enabled_var, self._on_perf_settings_changed,
        )
        self._perf_enabled_chk.pack(anchor="w", pady=2)
        self._perf_overlay_chk = self._themed_checkbox(
            parent, "Show on in-game overlay", self._perf_overlay_var,
            lambda: self._on_perf_settings_changed(enable_if_overlay=True),
        )
        self._perf_overlay_chk.pack(anchor="w", pady=2)
        pos_row = self._field(parent, "Overlay corner")
        self.perf_pos_combo = ttk.Combobox(
            pos_row, state="readonly", width=14, values=PERF_OVERLAY_POSITIONS,
            textvariable=self._perf_pos_var, style="Vaal.TCombobox",
        )
        self.perf_pos_combo.pack(side="right")
        self.perf_pos_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_perf_settings_changed())
        perf_actions = tk.Frame(parent, bg=theme.panel)
        perf_actions.pack(fill="x", pady=(2, 4))
        self.save_session_btn = self._button(perf_actions, "Save session log", self.save_session_log, compact=True)
        self.save_session_btn.pack(side="left")
        self.reset_perf_btn = self._button(perf_actions, "Reset stats", self._reset_perf_session, compact=True)
        self.reset_perf_btn.pack(side="left", padx=(6, 0))
        self._perf_session_note = self._label(
            parent, "", theme.muted, 8, wraplength=250, justify="left",
        )
        self._perf_session_note.pack(anchor="w", pady=(2, 4))

        self._section_label(parent, "Updates")
        upd_row = tk.Frame(parent, bg=theme.panel)
        upd_row.pack(fill="x", pady=(2, 4))
        self._label(upd_row, f"Version v{APP_VERSION}", theme.text, 9, True).pack(side="left")
        self.check_updates_btn = self._button(
            upd_row,
            "Check for updates",
            lambda: self._check_for_updates_async(manual=True),
            compact=True,
        )
        self.check_updates_btn.pack(side="right")
        avail = getattr(self, "_available_update", None)
        init_status = f"Update v{avail.version} available!" if avail is not None else "Checks automatically for new releases."
        self._update_status_label = self._label(
            parent, init_status, theme.accent_hi if avail is not None else theme.muted, 8, wraplength=250, justify="left",
        )
        self._update_status_label.pack(anchor="w", pady=(2, 4))
        self._sync_update_check_button()

    def _build_utility_settings(self, parent):
        self._build_layout_specific_switch(parent, "utility")
        self._slider(parent, "Alpha", "overlay_alpha.utility", 0, 100, 1, "%")
        self._section_label(parent, "Charms")
        self._build_charm_settings(parent)
        self._section_label(parent, "Flasks")
        self._build_flask_settings(parent)

    def _build_charm_settings(self, parent):
        self._check(parent, "Show charms", "show_charms")
        for label, field in (("Icon size", "slot_size"), ("Spacing", "gap")):
            self._slider(parent, label, f"charms.{field}", *CHARM_LAYOUT_RANGES[field], 1, " px")
        self._button(parent, "Reset charm positions", lambda: self._reset_effect_positions("charms"),
                     compact=True).pack(anchor="w", pady=(8, 6))

    def _build_flask_settings(self, parent):
        theme = self._app_theme()
        self._check(parent, "Show flasks", "show_flasks")
        self._check(parent, "Show percentage", "flasks.show_text", nested=True)
        border = tk.StringVar(value=self.settings["flasks"].get("border", "Rounded"))

        def change_border():
            self.settings["flasks"]["border"] = border.get()
            self._appearance_changed()
            self._refresh_preview()

        self._choice(parent, "Border", border, ("Rounded", "Square"), change_border, width=16)
        orientation = tk.StringVar(value=self.settings["flasks"]["orientation"])

        def change_orientation():
            self.settings["flasks"]["orientation"] = orientation.get()
            self._appearance_changed()
            self._refresh_preview()

        self._choice(parent, "Fill direction", orientation, FLASK_ORIENTATIONS, change_orientation, width=16)
        self._layout_controls["flasks.orientation"] = orientation.set
        for label, field in (("Bar thickness", "width"), ("Bar length", "height"), ("Spacing", "gap")):
            self._slider(parent, label, f"flasks.{field}", *FLASK_LAYOUT_RANGES[field], 1, " px")
        self._section_label(parent, "Colors")
        color_grid = tk.Frame(parent, bg=theme.panel)
        color_grid.pack(fill="x")
        self._color_swatch(color_grid, "flask_life", "Life flask", 0)
        self._color_swatch(color_grid, "flask_mana", "Mana flask", 1)
        self._button(parent, "Reset flask positions", lambda: self._reset_effect_positions("flasks"),
                     compact=True).pack(anchor="w", pady=(8, 6))

    def _build_sound_settings(self, parent):
        theme = self._app_theme()
        self._build_layout_specific_switch(parent, "sounds")
        panel = tk.Frame(parent, bg=theme.panel)
        panel.pack(fill="x")
        event = tk.StringVar(value=next(iter(SOUND_EVENTS)))
        target = tk.StringVar()
        search = tk.StringVar()
        sound = tk.StringVar()
        volume = tk.DoubleVar(value=DEFAULT_ALERT_VOLUME)
        options = {}
        presets = {}
        flask_names = {key: name for name, key in FLASK_TARGETS.items()}

        def assigned_skills(group):
            return {key: name for slot in self.settings["skills"]["slots"]
                    if (name := slot["name"].strip()) and (key := _skill_name_key(name))
                    and (key in _GLORY_SKILLS) == (group == "glory")}

        def selection():
            return SOUND_EVENTS[event.get()], options.get(target.get())

        def show_sound():
            group, key = selection()
            reference = self.settings["sound_alerts"].get(group, {}).get(key, {})
            saved = reference.get("preset")
            choices = {"Off": None, **{name: name for name in presets}}
            if saved and saved not in presets:
                choices[f"Missing preset ({saved})"] = saved
            if "file" in reference:
                choices[f"File ({Path(reference['file']).name})"] = None
                sound.set(next(reversed(choices)))
            else:
                sound.set(next((label for label, name in choices.items() if name == saved), "Off"))
            sound_picker.configure(values=tuple(choices), state="readonly" if key else "disabled")
            browse.configure(state="normal" if key else "disabled")
            preview.configure(state="normal" if reference else "disabled")
            level = reference.get("volume", DEFAULT_ALERT_VOLUME)
            volume.set(level)
            volume_label.configure(text=f"{level}%" if reference else "")
            volume_slider.configure(state="normal" if reference else "disabled")
            self._sound_presets = presets

        def set_sound(group, key, reference):
            if not key:
                return
            if reference and group in ("skills", "glory") and key not in assigned_skills(group):
                filter_targets()
                self._sound_alert_notice.set("Assign this ability in Skills first.")
                return
            alerts = self.settings["sound_alerts"]
            targets = alerts.setdefault(group, {})
            if reference:
                previous = targets.get(key, {})
                if "volume" in previous:
                    reference = {**reference, "volume": previous["volume"]}
                targets[key] = reference
            else:
                targets.pop(key, None)
                if not targets:
                    alerts.pop(group)
            self._sound_alert_state.reset(group)
            self._layout_version += 1
            self._schedule_save()
            self._sound_alert_notice.set("")
            show_sound()
            show_saved_alerts()

        def change_volume(value):
            group, key = selection()
            targets = self.settings["sound_alerts"].get(group, {})
            if key not in targets:
                return
            level = round(float(value))
            volume.set(level)
            volume_label.configure(text=f"{level}%")
            if targets[key].get("volume", DEFAULT_ALERT_VOLUME) != level:
                targets[key] = {**targets[key], "volume": level}
                self._schedule_save()

        def choose_sound():
            selected = sound.get()
            if selected == "Off":
                set_sound(*selection(), None)
            elif selected in presets:
                set_sound(*selection(), {"preset": selected})

        def browse_sound():
            group, key = selection()
            if not key:
                return
            filename = filedialog.askopenfilename(parent=self.root, title="Choose an alert sound",
                                                  filetypes=(("Ogg audio", "*.ogg"),))
            if filename:
                path = Path(filename)
                if path.suffix.lower() != ".ogg":
                    self._sound_alert_notice.set("Choose an .ogg file.")
                    return
                try:
                    self._sound_player.load(path)
                except RuntimeError as error:
                    self._sound_alert_notice.set(str(error))
                else:
                    set_sound(group, key, {"file": str(path)})

        def filter_targets(*_args):
            group = SOUND_EVENTS[event.get()]
            if group in ("skills", "glory"):
                options_by_name = {name: key for key, name in assigned_skills(group).items()}
            elif group in self._effect_sound_names:
                options_by_name = self._effect_sound_names[group].copy()
                saved = self.settings["sound_alerts"].get(group, {})
                for key in saved.keys() - options_by_name.values():
                    options_by_name[key] = key
            else:
                options_by_name = FLASK_TARGETS if group == "flasks" else {BAR_LABELS[group]: group}
            query = search.get().strip().casefold()
            options.clear()
            for name in sorted(options_by_name, key=str.casefold):
                if query in name.casefold():
                    options[name] = options_by_name[name]
            target_picker.configure(values=tuple(options), state="readonly" if options else "disabled")
            if target.get() not in options:
                target.set(next(iter(options), ""))
            show_sound()

        def choose_event():
            target.set("")
            search.set("")
            group = SOUND_EVENTS[event.get()]
            search_entry.configure(state="normal" if group in ("skills", "glory", "buffs", "debuffs") else "disabled")
            help_text = {
                "glory": "Assign a Glory skill in Skills. The sound plays when it reaches 100% Glory.",
                "life": "Uses the Low life threshold setting in Bars.",
                "mana": "Uses the Low mana threshold setting in Bars.",
            }.get(group)
            if help_text:
                note.configure(text=help_text)
                note.pack(anchor="w", before=notice)
            else:
                note.pack_forget()

        def edit_alert(event_name, key):
            event.set(event_name)
            choose_event()
            if options.get(key) == key:
                name = key
            else:
                name = next((name for name, value in options.items() if value == key), "")
            if name:
                target.set(name)
                show_sound()
                self._scroll_settings_to()
                sound_picker.focus_set()

        def show_saved_alerts():
            for child in saved_list.winfo_children():
                child.destroy()
            alerts = self.settings["sound_alerts"]
            if not alerts:
                self._label(saved_list, "No sound alerts set.", theme.muted, 9).pack(anchor="w")
                return
            for event_name, group in SOUND_EVENTS.items():
                skill_event = group in ("skills", "glory")
                skills = assigned_skills(group) if skill_event else {}
                for key, reference in sorted(alerts.get(group, {}).items(), key=lambda entry: entry[0].casefold()):
                    available = not skill_event or key in skills
                    if skill_event:
                        name = skills.get(key) or self.skill_catalog.names.get(key, key)
                    elif group == "flasks":
                        name = flask_names[key]
                    elif group in RESOURCE_SOUND_STATS:
                        name = BAR_LABELS[key]
                    else:
                        name = key
                    filename = reference.get("preset") or Path(reference["file"]).name
                    details = f"{event_name} · {filename}" if available else f"Unassigned in Skills · {filename}"
                    if available:
                        self._configured_alert_row(saved_list, name, details, "Edit",
                                                   lambda event=event_name, key=key: edit_alert(event, key))
                    else:
                        self._configured_alert_row(saved_list, name, details, "Remove",
                                                   lambda group=group, key=key: set_sound(group, key, None))

        def refresh():
            presets.clear()
            presets.update(sound_presets(DATA_DIR, APP_DIR))
            filter_targets()
            show_saved_alerts()

        self._choice(panel, "Event", event, tuple(SOUND_EVENTS), choose_event, width=22)
        search_entry = tk.Entry(self._field(panel, "Search"), textvariable=search, bg=theme.panel_2, fg=theme.text,
                                insertbackground=theme.text, relief="flat", font=("Segoe UI", 9))
        search_entry.pack(side="right", fill="x", expand=True, ipady=3)
        target_picker = self._choice(panel, "Target", target, (), show_sound, width=22)
        sound_picker = self._choice(panel, "Sound", sound, (), choose_sound, width=22)
        volume_row = self._field(panel, "Volume")
        volume_label = self._label(volume_row, "", theme.accent_hi, 9, True, width=5, anchor="e")
        volume_label.pack(side="right")
        volume_slider = ttk.Scale(volume_row, from_=0, to=DEFAULT_ALERT_VOLUME, orient="horizontal",
                                  variable=volume, command=change_volume, style="Vaal.Horizontal.TScale", length=150)
        volume_slider.pack(side="right", fill="x", expand=True, padx=(8, 3))
        row = tk.Frame(panel, bg=theme.panel)
        row.pack(fill="x", pady=(4, 8))
        browse = self._button(row, "Browse .ogg", browse_sound, compact=True)
        browse.pack(side="left", padx=(0, 6))
        preview = self._button(row, "Preview sound", lambda: self._play_sound_alert(*selection()), compact=True)
        preview.pack(side="left")
        note = self._label(panel, "", theme.muted, 8, wraplength=250, justify="left")
        self._sound_alert_notice = tk.StringVar()
        notice = self._label(panel, "", theme.red, 8, textvariable=self._sound_alert_notice, wraplength=250, justify="left")
        notice.pack(anchor="w")
        self._section_label(panel, "Saved alerts")
        saved_list = tk.Frame(panel, bg=theme.panel)
        saved_list.pack(fill="x")
        search.trace_add("write", filter_targets)
        self._refresh_sound_settings = refresh
        choose_event()

    def _confirm_delete_bar(self, name):
        theme = self._app_theme()
        previous_focus = self.root.focus_get()
        prompt = tk.Frame(self.root, bg=theme.panel, padx=14, pady=12,
                          highlightbackground=theme.accent, highlightthickness=1)
        confirmed = False

        def close(delete=False):
            nonlocal confirmed
            confirmed = delete
            prompt.destroy()

        self._label(prompt, "Delete bar", theme.accent_hi, 10, True).pack(anchor="w")
        tk.Frame(prompt, bg=theme.line, height=1).pack(fill="x", pady=(8, 10))
        self._label(prompt, f"Delete {name} and its rules?", theme.text, 9,
                    wraplength=245, justify="left").pack(anchor="w")
        actions = tk.Frame(prompt, bg=theme.panel)
        actions.pack(anchor="e", pady=(14, 0))
        cancel = self._button(actions, "Cancel", close, compact=True)
        delete = self._button(actions, "Delete", lambda: close(True), primary=True, compact=True)
        cancel.pack(side="left", padx=(0, 6))
        delete.pack(side="left")
        for button, other in ((cancel, delete), (delete, cancel)):
            def change_focus(_event, target=other):
                target.focus_set()
                return "break"

            button.bind("<Tab>", change_focus)
            button.bind("<Shift-Tab>", change_focus)
            button.bind("<Return>", lambda _event, target=button: target.invoke())
            button.bind("<Escape>", lambda _event: close())

        prompt.place(relx=0.5, rely=0.5, anchor="center")
        prompt.lift()
        prompt.update_idletasks()
        prompt.grab_set()
        cancel.focus_set()
        self.root.wait_window(prompt)
        if previous_focus is not None and previous_focus.winfo_exists():
            previous_focus.focus_set()
        return confirmed

    def _build_effect_settings(self, parent, kind):
        theme = self._app_theme()
        self._build_layout_specific_switch(parent, kind)
        self._slider(parent, "Alpha", f"overlay_alpha.{kind}", 0, 100, 1, "%")
        self._section_label(parent, "Slot layout")
        selection = tk.StringVar()
        body = tk.Frame(parent, bg=theme.panel)
        selected = kind
        detector = DebuffDetector if kind == "debuffs" else BuffDetector
        catalog_error = None
        try:
            entries, aliases = detector.load_icons(*EFFECT_CATALOGS[kind])
        except (OSError, ValueError) as error:
            entries, aliases = (), {}
            catalog_error = str(error)
        self._effect_catalog_icons[kind] = {name: path for name, path, _ in entries}
        self._effect_sound_names[kind] = aliases

        def options():
            return {effect_bar_label(key, source): key for key, source in
                    effect_bars(self.settings, kind)}

        def choose(group, *, clear_selection=True):
            nonlocal selected
            for key in tuple(self._layout_controls):
                if key.startswith(selected + "."):
                    self._layout_controls.pop(key)
            self._effect_ui.pop(selected, None)
            for child in body.winfo_children():
                child.destroy()
            selected = group
            if clear_selection:
                self._selected_effect_slots = ()
            picker.config(values=tuple(options()))
            selection.set(effect_bar_label(group, kind))
            for bar_kind, button in self._effect_add_buttons.items():
                available = available_custom_effect_bar(self.settings, bar_kind) is not None
                button.config(state="normal" if available else "disabled")
            delete_button.config(state="normal" if group != kind else "disabled")
            self._build_effect_bar_controls(body, group, kind, aliases, catalog_error)

        def select():
            choose(options().get(selection.get(), kind))
            self._refresh_preview()

        def add():
            group = available_custom_effect_bar(self.settings, kind)
            if group is not None:
                self.settings[group] = new_effect_bar(kind)
                choose(group)
                self._appearance_changed()

        def delete():
            if selected in CUSTOM_EFFECT_BARS:
                if not self._confirm_delete_bar(effect_bar_label(selected, kind)):
                    return
                keys = set(EFFECT_SLOT_KEYS[selected].values())
                sources = [self.settings, *self.settings["layout_presets"].values()]
                for source in sources:
                    anchors = source.get("layout_anchors", {})
                    for key in tuple(anchors):
                        links = anchors[key]
                        if key in keys or links["primary"]["target"] in keys:
                            anchors.pop(key)
                        elif links.get("fallback", {}).get("target") in keys:
                            links.pop("fallback")
                    if source is not self.settings:
                        source.pop(selected, None)
                self.settings[selected] = new_effect_bar()
                if not effect_capture_enabled(self.settings, kind):
                    self._effect_trackers[kind].clear()
                choose(kind)
                self._refresh_configured_effects(kind)
                self._appearance_changed()

        picker = self._choice(parent, "Bar", selection, (), select, width=19)
        row = tk.Frame(parent, bg=theme.panel)
        row.pack(fill="x")
        add_button = self._button(row, "Add bar", add, compact=True)
        self._effect_add_buttons[kind] = add_button
        delete_button = self._button(row, "Delete bar", delete, compact=True)
        add_button.pack(side="left", padx=(0, 5))
        delete_button.pack(side="left")
        body.pack(fill="x")
        self._section_label(parent, f"Configured {kind.title()}")
        configured_list = tk.Frame(parent, bg=theme.panel)
        configured_list.pack(fill="x")
        self._configured_effect_lists[kind] = configured_list
        self._effect_bar_selectors[kind] = choose
        choose(kind)

    def _refresh_configured_effects(self, kind):
        parent = self._configured_effect_lists[kind]
        for child in parent.winfo_children():
            child.destroy()
        rows = []
        positions = {value: label for label, value in EFFECT_DISPLAY_CHOICES.items()}
        for group, _ in effect_bars(self.settings, kind):
            for name, rule in self.settings[group]["rules"].items():
                details = [effect_bar_label(group, kind), positions.get(rule.get("display"), "Automatic")]
                glow = configured_glow_style(rule, rule.get("glow_enabled"))
                if glow != "Off":
                    details.append(glow)
                rows.append((name, group, " · ".join(details)))
        if not rows:
            self._label(parent, f"No configured {kind}.", self._app_theme().muted, 9).pack(anchor="w")
        for name, group, details in sorted(rows, key=lambda row: row[0].casefold()):
            self._configured_alert_row(
                parent, name, details, "Edit", lambda group=group, name=name: self._open_effect_rule(group, name),
                delete=lambda name=name: self._delete_effect_rules(kind, name),
            )

    def _delete_effect_rules(self, kind, name):
        for group, _ in effect_bars(self.settings, kind):
            removed = self.settings[group]["rules"].pop(name, None)
            if removed is not None and group in self._effect_ui:
                self._select_catalog_effect(group)
        self._refresh_configured_effects(kind)
        self._appearance_changed()

    def _build_effect_bar_controls(self, parent, group, kind, aliases, catalog_error):
        theme = self._app_theme()
        singular = kind[:-1]
        ui = self._effect_ui[group] = SimpleNamespace(kind=kind)
        is_debuff = kind == "debuffs"
        self._check(parent, "Show this bar", f"{group}.enabled", nested=True)
        if group == kind:
            self._check(parent, f"Show unconfigured {kind}", f"{group}.show_unconfigured", nested=True)
        self._check(parent, "Show timer swipe", f"{group}.show_swipe", nested=True)
        for label, key, suffix in (("Maximum displayed", "slot_count", ""), ("Icons per row", "icons_per_row", ""),
                                   ("Icon size", "slot_size", " px"),
                                   ("Horizontal gap", "column_gap", " px"), ("Row gap", "row_gap", " px")):
            self._slider(parent, label, f"{group}.{key}", *DEBUFF_LAYOUT_RANGES[key], 1, suffix)
        self._button(parent, "Reset slot positions", lambda: self._reset_effect_positions(group),
                     compact=True).pack(anchor="w", pady=(8, 6))
        self._build_timer_text_settings(parent, group, "Timer text")
        self._slider(parent, "Number box opacity", f"{group}.badge_opacity", *BADGE_OPACITY_RANGE, 1, "%")
        ui.rules_heading = self._section_label(parent, f"{singular.title()} rules")
        if catalog_error is not None:
            self._label(parent, f"{singular.title()} catalog could not load: {catalog_error}", theme.red, 8,
                        wraplength=250, justify="left").pack(anchor="w")
        ui.aliases = aliases.copy()
        for name in self.settings[group]["rules"].keys() - ui.aliases.values():
            ui.aliases.setdefault(name, name)
        ui.display_choices = EFFECT_DISPLAY_CHOICES.copy()
        if group != kind:
            ui.display_choices.update({"Automatic": "auto", "Not on this bar": ""})
        if is_debuff:
            ui.metadata = sorted(
                ((name, debuff_categories(name), debuff_damage_types(name)) for name in ui.aliases),
                key=lambda entry: (DEBUFF_CATEGORIES.index(entry[1][0]), entry[0].casefold()),
            )
            categories = DEBUFF_CATEGORIES
        else:
            catalog_categories = _read_buff_categories()
            for name in catalog_categories:
                ui.aliases.setdefault(name, name)
            ui.metadata = [(name, catalog_categories.get(name, catalog_categories.get(ui.aliases[name], ())), ())
                           for name in sorted(ui.aliases, key=str.casefold)]
            categories = sorted({category for _, tags, _ in ui.metadata for category in tags}, key=str.casefold)
        ui.category = tk.StringVar(value="All categories")
        ui.damage = tk.StringVar(value="Any type")
        ui.search = tk.StringVar()
        ui.choice = tk.StringVar()
        ui.display = tk.StringVar()
        ui.glow = tk.StringVar(value="Off")
        self._choice(parent, "Category", ui.category, ("All categories", *categories),
                     lambda: self._filter_effect_catalog(group), width=21)
        if is_debuff:
            self._choice(parent, "Damage type", ui.damage, ("Any type", *DAMAGE_TYPES, "Unspecified"),
                         lambda: self._filter_effect_catalog(group), width=15)
        row = self._field(parent, "Search")
        tk.Entry(row, textvariable=ui.search, bg=theme.panel_2, fg=theme.text, insertbackground=theme.text,
                 relief="flat", highlightthickness=1, highlightbackground=theme.line, highlightcolor=theme.accent,
                 font=("Segoe UI", 9)).pack(side="right", fill="x", expand=True, ipady=3)
        ui.picker = self._choice(parent, singular.title(), ui.choice, (),
                                 lambda: self._select_catalog_effect(group), width=23)
        ui.display_picker = self._choice(parent, "Overlay position", ui.display,
                                         tuple(ui.display_choices), lambda: self._set_effect_display(group), width=12)
        row = tk.Frame(parent, bg=theme.panel)
        row.pack(fill="x", pady=(2, 4))
        self._label(row, "Glow while active", theme.text, 9).pack(side="left")
        ui.glow_picker = ttk.Combobox(row, textvariable=ui.glow, values=GLOW_STYLES,
                                      state="readonly", width=6, style="Vaal.TCombobox")
        ui.glow_picker.pack(side="left", padx=5)
        ui.glow_picker.bind("<<ComboboxSelected>>", lambda _: self._save_effect_rule(
            group, glow_style=ui.glow.get()
        ))
        ui.glow_color = self._button(row, "Color", lambda: self._choose_effect_glow(group), compact=True)
        ui.glow_color.pack(side="right")
        ui.rule_note = self._label(parent, "", theme.muted, 8, wraplength=250, justify="left")
        ui.search.trace_add("write", lambda *_: self._filter_effect_catalog(group))
        self._filter_effect_catalog(group)

    def _open_effect_rule(self, group, name):
        kind = self.settings[group].get("kind", group)
        self._select_settings_tab(kind.title())
        if group not in self._effect_ui:
            self._effect_bar_selectors[kind](group, clear_selection=False)
        ui = self._effect_ui[group]
        names = [label for label, canonical in ui.aliases.items() if canonical == name]
        if not names:
            return
        available = [label for label in ui.picker.cget("values") if label in names]
        if not available:
            ui.category.set("All categories")
            ui.damage.set("Any type")
            ui.search.set("")
            available = names
        ui.choice.set(name if name in available else available[0])
        self._select_catalog_effect(group)
        self.root.update_idletasks()
        bounds = self.scroll_canvas.bbox("all")
        if bounds and bounds[3] > bounds[1]:
            offset = ui.rules_heading.winfo_rooty() - self.scroll_inner.winfo_rooty()
            self._scroll_settings_to(offset / (bounds[3] - bounds[1]))

    def _filter_effect_catalog(self, group):
        ui = self._effect_ui[group]
        category = ui.category.get()
        damage = ui.damage.get()
        search = ui.search.get().strip().casefold().replace("_", " ")
        names = tuple(name for name, categories, types in ui.metadata
                      if (category == "All categories" or category in categories)
                      and (damage == "Any type" or damage in types or (damage == "Unspecified" and not types))
                      and search in name.casefold())
        ui.picker.config(values=names, state="readonly" if names else "disabled")
        selected = ui.choice.get()
        exact_match = next((name for name in names if name.casefold() == search), None)
        if exact_match is not None:
            ui.choice.set(exact_match)
        elif selected not in names:
            ui.choice.set(names[0] if names else "")
        self._select_catalog_effect(group)

    def _select_catalog_effect(self, group):
        ui = self._effect_ui[group]
        selected = ui.choice.get()
        name = ui.aliases.get(selected)
        cfg = self.settings[group]
        rule = cfg["rules"].get(name, {})
        display = rule.get("display", "")
        inactive_slots = DEBUFF_SLOTS[cfg["slot_count"]:]
        ui.display.set(next((label for label, value in ui.display_choices.items() if value == display),
                            "Automatic"))
        ui.display_picker.config(state="readonly" if name else "disabled",
                                 values=tuple(label for label, slot in ui.display_choices.items()
                                              if slot not in inactive_slots))
        ui.glow_picker.config(state="readonly" if name else "disabled")
        ui.glow.set(configured_glow_style(rule, rule.get("glow_enabled")))
        color = rule.get("glow", EFFECT_GLOW_COLORS[ui.kind])
        r, g, b = self.root.winfo_rgb(color)
        ink = "#160e0e" if 299 * r + 587 * g + 114 * b > 36000000 else "#ffffff"
        ui.glow_color.config(text=color.upper(), bg=color, activebackground=color, fg=ink,
                                       activeforeground=ink, state="normal" if name else "disabled")
        for event in ("<Enter>", "<Leave>"):
            ui.glow_color.bind(event, lambda _event: ui.glow_color.config(bg=color))
        aliases = sorted(alias for alias, canonical in ui.aliases.items()
                         if canonical == name and alias != selected)
        note = ""
        if aliases:
            note = "Shares this rule with " + ", ".join(aliases) + " because the HUD icons match."
        if display in inactive_slots:
            note = f"Slot {display} is outside the current display limit."
        if name and name not in self._effect_catalog_icons[ui.kind]:
            note = "Automatic tracking requires a HUD icon."
        if not name:
            note = f"No {group} match these filters." if ui.aliases else f"{group[:-1].title()} catalog unavailable."
        ui.rule_note.config(text=note)
        if note:
            ui.rule_note.pack(anchor="w")
        else:
            ui.rule_note.pack_forget()

    def _set_effect_display(self, group):
        ui = self._effect_ui[group]
        display = ui.display_choices.get(ui.display.get())
        if display is None:
            return
        self._save_effect_rule(group, display=display)
        slot = EFFECT_SLOT_KEYS[group].get(display)
        self._selected_effect_slots = (slot,) if slot else ()
        if slot:
            self._selected_skill_elements = ()
        self._refresh_preview()

    def _choose_effect_glow(self, group):
        ui = self._effect_ui[group]
        name = ui.aliases.get(ui.choice.get())
        rule = self.settings[group]["rules"].get(name, {})
        color = ask_themed_color(
            self.root,
            initial_color=rule.get("glow", EFFECT_GLOW_COLORS[ui.kind]),
            title=f"{group[:-1].title()} glow color",
            theme=self._app_theme(),
            style_window=self._style_windows_title_bar,
        )
        if color:
            style = configured_glow_style(rule, rule.get("glow_enabled"))
            self._save_effect_rule(group, glow=color, glow_style=DEFAULT_GLOW_STYLE if style == "Off" else style)

    def _save_effect_rule(self, group, **changes):
        ui = self._effect_ui[group]
        name = ui.aliases.get(ui.choice.get())
        if name is None:
            return
        rules = self.settings[group]["rules"]
        rule = rules.setdefault(name, {})
        display = changes.get("display")
        if display in DEBUFF_SLOTS and rule.get("display") != display:
            for other_name, other_rule in rules.items():
                if other_rule.get("display") == display:
                    old_slot = rule.get("display")
                    if old_slot in DEBUFF_SLOTS:
                        other_rule["display"] = old_slot
                        message = f"Moved {other_name} to slot {old_slot}."
                    else:
                        other_rule.pop("display")
                        message = f"{other_name} will now be placed automatically."
                    self.detection_note.config(text=message)
                    break
        if display == "" and group in CUSTOM_EFFECT_BARS:
            rules.pop(name, None)
        else:
            rule.update(changes)
        self.settings[group]["rules"] = normalize_debuff_rules(rules)
        self._select_catalog_effect(group)
        self._refresh_configured_effects(ui.kind)
        self._appearance_changed()

    def _reset_effect_positions(self, group):
        for key in ICON_SLOT_KEYS[group].values():
            self.settings["layout_anchors"].pop(key, None)
        self.settings[group]["positions"].clear()
        self._appearance_changed()
        self._cancel_preview_drag()

    def _build_timer_text_settings(self, parent, group, heading):
        self._section_label(parent, heading)
        self._check(parent, "Show timer", f"{group}.show_cd_text", nested=True)
        if group == "skills":
            self._check(parent, "Whole seconds only", "skills.cd_whole_seconds", nested=True)
        for label, field in (("Font size", "cd_text_size"), ("Horizontal offset", "cd_text_x"),
                             ("Vertical offset", "cd_text_y")):
            low, high = TIMER_TEXT_RANGES[field]
            self._slider(parent, label, f"{group}.{field}", low, high, 1, " px")

    def _build_skill_settings(self, parent):
        theme = self._app_theme()
        self._slider(parent, "Alpha", "overlay_alpha.skills", 0, 100, 1, "%")
        self._build_layout_specific_switch(parent, "skills")
        self._section_label(parent, "Skill rows")
        self._check(parent, "Show skills", "skills.enabled", nested=True)
        self._check(parent, "Separate skill icons", "skills.separate_slots", nested=True)
        self._slider(parent, "Slot size", "skills.slot_size", 32, 72, 2, " px")
        self._slider(parent, "Slot gap", "skills.gap", 1, 16, 1, " px")
        self._button(parent, "Reset skill positions", self._reset_skill_positions,
                     compact=True).pack(anchor="w", pady=(6, 4))

        self._section_label(parent, "Keybind text")
        self._check(parent, "Show keybinds", "skills.show_key_text", nested=True)
        key_anchor_var = tk.StringVar(value=self.settings["skills"].get("key_text_anchor", "Bottom"))

        def change_key_anchor():
            chosen = key_anchor_var.get()
            if chosen in KEY_TEXT_ANCHORS:
                self.settings["skills"]["key_text_anchor"] = chosen
                self._appearance_changed()
                self._refresh_preview()

        self._choice(parent, "Position", key_anchor_var, KEY_TEXT_ANCHORS, change_key_anchor, width=14)
        self._layout_controls["skills.key_text_anchor"] = key_anchor_var.set
        for label, field in (("Font size", "key_text_size"), ("Horizontal offset", "key_text_x"),
                             ("Vertical offset", "key_text_y")):
            low, high = KEY_TEXT_RANGES[field]
            self._slider(parent, label, f"skills.{field}", low, high, 1, " px")

        self._build_timer_text_settings(parent, "skills", "Cooldown text")

        self._section_label(parent, "Assignments")
        self._check(parent, "Auto-identify skills", "skills.auto_identify", nested=True)
        glow_colors = tk.Frame(parent, bg=theme.panel)
        glow_colors.pack(fill="x")
        self._color_swatch(glow_colors, "early_glow", "Glow color", 0)
        detect_row = tk.Frame(parent, bg=theme.panel)
        detect_row.pack(fill="x", pady=(2, 6))
        self._button(detect_row, "Detect keybinds", self._detect_and_apply_keybinds, compact=True).pack(side="left")

        self._skill_key_vars = {}
        self._skill_name_vars = {}
        self._skill_cd_vars = {}
        self._skill_key_labels = {}
        for i, slot in enumerate(self.settings["skills"]["slots"]):
            sid = slot["id"]
            key_var = tk.StringVar(value=slot.get("key", ""))
            key_var.trace_add("write", lambda *_, idx=i, var=key_var: self._on_skill_key_changed(idx, var.get()))
            self._skill_key_vars[sid] = key_var

            name_var = tk.StringVar(value=slot.get("name", ""))
            name_var.trace_add("write", lambda *_, idx=i, var=name_var: self._on_skill_name_changed(idx, var.get()))
            self._skill_name_vars[sid] = name_var

            cooldown = slot.get("cooldown", 0.0)
            cd_var = tk.StringVar(value=str(cooldown) if cooldown else "")
            cd_var.trace_add("write", lambda *_, idx=i, var=cd_var: self._on_skill_cd_changed(idx, var.get()))
            self._skill_cd_vars[sid] = cd_var

        self._skill_assignments_frame = tk.Frame(parent, bg=theme.panel)
        self._skill_assignments_frame.pack(fill="x")
        self._skill_restore_frame = tk.Frame(parent, bg=theme.panel)
        self._skill_restore_frame.pack(fill="x", pady=(6, 0))
        self._render_skill_assignment_rows()

        self._section_label(parent, "Exerted Attack Counter")
        self._exerted_counters_frame = tk.Frame(parent, bg=theme.panel)
        self._exerted_counters_frame.pack(fill="x", pady=(2, 4))
        self._exerted_counter_widgets = {}
        self._rendered_warcry_keys = ()
        self._render_exerted_counter_controls()

    def _render_skill_assignment_rows(self):
        frame = getattr(self, "_skill_assignments_frame", None)
        restore_frame = getattr(self, "_skill_restore_frame", None)
        if frame is None or not frame.winfo_exists():
            return
        theme = self._app_theme()
        for child in frame.winfo_children():
            child.destroy()
        if restore_frame is not None and restore_frame.winfo_exists():
            for child in restore_frame.winfo_children():
                child.destroy()
        self._skill_key_labels.clear()

        deleted = []
        for slot in self.settings["skills"]["slots"]:
            sid = slot["id"]
            if not slot.get("enabled", True):
                deleted.append(slot)
                continue

            card = tk.Frame(frame, bg=theme.panel, highlightthickness=1, highlightbackground=theme.line,
                            padx=6, pady=5)
            card.pack(fill="x", pady=(0, 5))
            card.columnconfigure(1, weight=1)
            key_entry = tk.Entry(
                card, textvariable=self._skill_key_vars[sid], width=5,
                bg=theme.panel_2, fg=theme.accent_hi, insertbackground=theme.accent_hi,
                relief="flat", bd=0, highlightthickness=1, highlightbackground=theme.line,
                highlightcolor=theme.accent, font=("Segoe UI", 8, "bold"), justify="center",
            )
            key_entry.grid(row=0, column=0, sticky="ns")
            self._skill_key_labels[sid] = key_entry

            name_var = self._skill_name_vars[sid]
            picker = ttk.Combobox(card, textvariable=name_var, width=13, style="Vaal.TCombobox")
            picker.configure(postcommand=lambda combo=picker, var=name_var: combo.configure(
                values=self.skill_catalog.suggestions(var.get())
            ))
            picker.grid(row=0, column=1, sticky="ew", padx=5)

            options = tk.Frame(card, bg=theme.panel)
            options.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(4, 0))
            options.columnconfigure(1, weight=1)
            cooldown = tk.Frame(options, bg=theme.panel)
            cooldown.grid(row=0, column=0, sticky="w")
            self._label(cooldown, "CD", theme.muted, 8).pack(side="left", padx=(0, 3))
            tk.Entry(cooldown, textvariable=self._skill_cd_vars[sid], width=5, bg=theme.panel_2, fg=theme.text,
                     insertbackground=theme.text, relief="flat", bd=0,
                     highlightthickness=1, highlightbackground=theme.line,
                     highlightcolor=theme.accent, font=("Segoe UI", 8), justify="center").pack(side="left")
            dynamic = tk.BooleanVar(card, value=slot.get("dynamic_cd", False))
            switch = tk.Checkbutton(options, text="Dynamic CD", variable=dynamic, bg=theme.panel, fg=theme.text,
                                    font=("Segoe UI", 8), padx=0, pady=0, highlightthickness=0, bd=0,
                                    selectcolor=theme.panel_2, activebackground=theme.panel,
                                    activeforeground=theme.text,
                                    command=lambda skill=slot, var=dynamic: self._set_skill_dynamic_cd(skill, var.get()))
            switch.grid(row=0, column=1, padx=3)
            glow = tk.Frame(options, bg=theme.panel)
            glow.grid(row=0, column=2, sticky="e")
            self._label(glow, "Glow", theme.muted, 8).pack(side="left", padx=(0, 3))
            glow_picker = ttk.Combobox(glow, width=6, values=GLOW_STYLES,
                                        state="readonly", style="Vaal.TCombobox")
            glow_picker.set(self._skill_glow_style(slot))
            glow_picker.pack(side="left")
            glow_picker.bind("<<ComboboxSelected>>", lambda _, skill=slot, combo=glow_picker:
                             self._set_skill_glow_style(skill, combo.get()))
            tk.Button(
                card, text="×", width=2, command=lambda slot_id=sid: self._set_skill_slot_enabled(slot_id, False),
                bg=theme.panel, fg=theme.muted, activebackground=theme.primary, activeforeground=theme.primary_fg,
                relief="flat", bd=0, font=("Segoe UI", 8, "bold"), cursor="hand2",
                highlightthickness=1, highlightbackground=theme.panel, highlightcolor=theme.accent,
            ).grid(row=0, column=2, sticky="ns")

        if not frame.winfo_children():
            self._label(frame, "All CDM icons are deleted.", theme.muted, 8).pack(anchor="w", pady=4)

        if deleted and restore_frame is not None and restore_frame.winfo_exists():
            hdr = tk.Frame(restore_frame, bg=theme.panel)
            hdr.pack(fill="x", pady=(2, 4))
            self._label(hdr, "Deleted icons", theme.muted, 8, True).pack(side="left")
            self._button(hdr, "Restore all", self._restore_all_skill_slots, compact=True).pack(side="right")
            chips = tk.Frame(restore_frame, bg=theme.panel)
            chips.pack(fill="x")
            for idx, slot in enumerate(deleted):
                tag = slot.get("key") or slot.get("name") or slot.get("detect_id") or slot["id"]
                btn = self._button(
                    chips, f"+ {tag[:10]}",
                    lambda slot_id=slot["id"]: self._set_skill_slot_enabled(slot_id, True),
                    compact=True,
                )
                btn.grid(row=idx // 3, column=idx % 3, padx=(0, 4), pady=2, sticky="w")

    def _render_exerted_counter_controls(self):
        frame = getattr(self, "_exerted_counters_frame", None)
        if frame is None or not frame.winfo_exists():
            return
        theme = self._app_theme()
        for child in frame.winfo_children():
            child.destroy()
        self._exerted_counter_widgets = {}
        warcry_skills = active_warcry_skills(self.settings)
        self._rendered_warcry_keys = tuple(warcry_skills)
        if not warcry_skills:
            self._label(
                frame,
                "Assign a Warcry skill above (e.g. Infernal Cry, Fortifying Cry, Seismic Cry) to configure its Exerted Attack Counter.",
                theme.muted, 8, wraplength=250, justify="left",
            ).pack(anchor="w", pady=(0, 4))
            return

        def update_counter(skill_key, **changes):
            counters = self.settings["skills"].setdefault("exerted_counters", {})
            merged = {**exerted_counter_config(self.settings, skill_key), **changes}
            counters[skill_key] = clean_exerted_counter(merged)
            # Appearance-only update: never bump _layout_version or reset live cooldown trackers.
            self._appearance_changed()
            if hasattr(self, "preview"):
                self._refresh_preview()

        bar_configs = exerted_bar_configs(self.settings)
        for skill_key, display_name in warcry_skills:
            cfg = exerted_counter_config(self.settings, skill_key)
            card = tk.Frame(
                frame, bg=theme.panel_2, padx=8, pady=7,
                highlightthickness=1, highlightbackground=theme.line,
            )
            card.pack(fill="x", pady=(0, 6))

            header = tk.Frame(card, bg=theme.panel_2)
            header.pack(fill="x", pady=(0, 4))
            self._label(header, display_name, theme.accent_hi, 9, True, bg=theme.panel_2).pack(side="left")
            mode_label = self._label(
                header, cfg["mode"], theme.accent if cfg["mode"] != "Off" else theme.muted, 8, True, bg=theme.panel_2
            )
            mode_label.pack(side="right")

            def card_field(title, parent_card=card):
                row = tk.Frame(parent_card, bg=theme.panel_2)
                row.pack(fill="x", pady=2)
                self._label(row, title, theme.text, 8, bg=theme.panel_2).pack(side="left", padx=(0, 6))
                return row

            mode_var = tk.StringVar(value=cfg["mode"])

            def on_mode_change(_event=None, sk=skill_key, var=mode_var):
                chosen = var.get()
                if chosen in EXERTED_DISPLAY_MODES:
                    update_counter(sk, mode=chosen)
                    self._render_exerted_counter_controls()

            mode_combo = ttk.Combobox(
                card_field("Display"), state="readonly", values=EXERTED_DISPLAY_MODES,
                textvariable=mode_var, width=11, style="Vaal.TCombobox",
            )
            mode_combo.pack(side="right")
            mode_combo.bind("<<ComboboxSelected>>", on_mode_change)

            widgets = {"card": card, "mode_var": mode_var, "mode_combo": mode_combo}
            if cfg["mode"] == "Bar":
                seg_var = tk.StringVar(value=str(cfg["segments"]))
                h_var = tk.StringVar(value=str(cfg["height"]))
                w_var = tk.StringVar(value=str(cfg["width"]))

                def commit_int(field, var, bounds, sk=skill_key):
                    low, high = bounds
                    try:
                        value = max(low, min(high, int(var.get().strip())))
                    except ValueError:
                        value = exerted_counter_config(self.settings, sk)[field]
                    else:
                        if value != exerted_counter_config(self.settings, sk)[field]:
                            update_counter(sk, **{field: value})
                    var.set(str(value))

                seg_spin = self._spinbox(
                    card_field("Divisions"), seg_var, *EXERTED_SEGMENTS_RANGE, 1,
                    command=lambda s=skill_key, v=seg_var: commit_int("segments", v, EXERTED_SEGMENTS_RANGE, s),
                )
                seg_spin.bind("<Return>", lambda _e, s=skill_key, v=seg_var: commit_int("segments", v, EXERTED_SEGMENTS_RANGE, s))
                seg_spin.bind("<FocusOut>", lambda _e, s=skill_key, v=seg_var: commit_int("segments", v, EXERTED_SEGMENTS_RANGE, s))

                h_spin = self._spinbox(
                    card_field("Height (px)"), h_var, *EXERTED_HEIGHT_RANGE, 1,
                    command=lambda s=skill_key, v=h_var: commit_int("height", v, EXERTED_HEIGHT_RANGE, s),
                )
                h_spin.bind("<Return>", lambda _e, s=skill_key, v=h_var: commit_int("height", v, EXERTED_HEIGHT_RANGE, s))
                h_spin.bind("<FocusOut>", lambda _e, s=skill_key, v=h_var: commit_int("height", v, EXERTED_HEIGHT_RANGE, s))

                w_spin = self._spinbox(
                    card_field("Width (px, 0 = auto)"), w_var, *EXERTED_WIDTH_RANGE, 5,
                    command=lambda s=skill_key, v=w_var: commit_int("width", v, EXERTED_WIDTH_RANGE, s),
                )
                w_spin.bind("<Return>", lambda _e, s=skill_key, v=w_var: commit_int("width", v, EXERTED_WIDTH_RANGE, s))
                w_spin.bind("<FocusOut>", lambda _e, s=skill_key, v=w_var: commit_int("width", v, EXERTED_WIDTH_RANGE, s))

                color_row = card_field("Fill color")
                color = bar_configs[skill_key]["color"]
                r, g, b = self.root.winfo_rgb(color)
                ink = "#160e0e" if (299 * r + 587 * g + 114 * b) > 36000000 else "#ffffff"

                def pick_exerted_color(sk=skill_key, title_name=display_name, current=color):
                    picked = ask_themed_color(
                        self.root,
                        initial_color=current,
                        title=f"Choose {title_name} bar color",
                        theme=self._app_theme(),
                        style_window=self._style_windows_title_bar,
                    )
                    if picked:
                        update_counter(sk, color=picked)
                        self._render_exerted_counter_controls()

                color_btn = tk.Button(
                    color_row, text=color.upper(), command=pick_exerted_color,
                    bg=color, activebackground=color, fg=ink, activeforeground=ink,
                    relief="flat", bd=0, padx=8, pady=2, font=("Segoe UI", 8, "bold"),
                    cursor="hand2", highlightthickness=1, highlightbackground=theme.line,
                )
                color_btn.pack(side="right")
                widgets.update({
                    "segments_var": seg_var, "segments_spin": seg_spin,
                    "height_var": h_var, "height_spin": h_spin,
                    "width_var": w_var, "width_spin": w_spin,
                    "color_btn": color_btn,
                })
            elif cfg["mode"] == "Number":
                self._label(
                    card, "Displays the active exerted count above this skill on CDM.",
                    theme.muted, 8, bg=theme.panel_2, wraplength=230, justify="left",
                ).pack(anchor="w", pady=(3, 0))
            self._exerted_counter_widgets[skill_key] = widgets

    def _reset_skill_positions(self):
        anchors = self.settings["layout_anchors"]
        for key in tuple(anchors):
            if key.startswith(("row:", "skill:", "exerted:")):
                anchors.pop(key, None)
        self._selected_skill_elements = ()
        self._appearance_changed()
        self._cancel_preview_drag()

    def _set_skill_slot_enabled(self, slot_id, enabled):
        for slot in self.settings["skills"]["slots"]:
            if slot["id"] == slot_id:
                slot["enabled"] = bool(enabled)
                break
        if not enabled:
            self._selected_skill_elements = tuple(key for key in self._selected_skill_elements if key != f"skill:{slot_id}")
        self._render_skill_assignment_rows()
        self._render_exerted_counter_controls()
        self._settings_changed()
        self._refresh_preview()

    def _restore_all_skill_slots(self):
        for slot in self.settings["skills"]["slots"]:
            slot["enabled"] = True
        self._render_skill_assignment_rows()
        self._render_exerted_counter_controls()
        self._settings_changed()
        self._refresh_preview()

    def _on_skill_key_changed(self, idx, key_text):
        if getattr(self, "_syncing_skill_controls", False):
            return
        slots = self.settings["skills"]["slots"]
        if idx >= len(slots):
            return
        cleaned = " ".join(key_text.split())[:10]
        if slots[idx].get("key", "") == cleaned:
            return
        slots[idx]["key"] = cleaned
        slots[idx]["key_custom"] = True
        self._ui_dirty_counter += 1
        self._layout_version += 1
        self._schedule_save()
        if hasattr(self, "preview"):
            self._refresh_preview()

    def _apply_detected_keybinds(self, detected, *, force=False):
        if not detected:
            return 0
        updated = 0
        self._syncing_skill_controls = True
        try:
            key_vars = getattr(self, "_skill_key_vars", {})
            for slot in self.settings["skills"]["slots"]:
                detect_id = slot.get("detect_id") or slot.get("key", "")
                if detect_id not in detected:
                    continue
                if not force and slot.get("key_custom"):
                    continue
                new_key = detected[detect_id]
                if force:
                    slot.pop("key_custom", None)
                if slot.get("key", "") != new_key:
                    slot["key"] = new_key
                    updated += 1
                if slot["id"] in key_vars and key_vars[slot["id"]].get() != new_key:
                    key_vars[slot["id"]].set(new_key)
        finally:
            self._syncing_skill_controls = False
        if updated or force:
            self._render_skill_assignment_rows()
            self._ui_dirty_counter += 1
            self._layout_version += 1
            self._schedule_save()
            if hasattr(self, "preview"):
                self._refresh_preview()
        return updated

    def _detect_and_apply_keybinds(self):
        detected = detect_skill_keybinds()
        if not detected:
            if hasattr(self, "detection_note"):
                self.detection_note.config(text="Couldn’t find saved skill keys. Start the overlay to read them from the game.")
            return
        updated = self._apply_detected_keybinds(detected, force=True)
        if hasattr(self, "detection_note"):
            self.detection_note.config(
                text=(f"Found {len(detected)} skill keys. Updated {updated}." if updated
                      else f"All {len(detected)} skill keys already match.")
            )

    def _set_skill_glow_style(self, slot, style):
        slot["glow_style"] = style
        slot["show_early_glow"] = style != "Off"
        self._sample_glow_slot_id = slot["id"] if style != "Off" else None
        self._sample_glow_start = time.monotonic()
        self._appearance_changed()
        self._refresh_preview()

    def _on_skill_name_changed(self, idx, name):
        slots = self.settings["skills"]["slots"]
        if idx >= len(slots):
            return
        path = self.skill_catalog.icon_path(name)
        slots[idx]["name"] = name
        slots[idx]["icon"] = os.path.basename(path) if path else ""
        if tuple(active_warcry_skills(self.settings)) != getattr(self, "_rendered_warcry_keys", ()):
            self._render_exerted_counter_controls()
        self._ui_dirty_counter += 1
        self._layout_version += 1
        self._schedule_save()
        if hasattr(self, "preview"):
            self._refresh_preview()
        if self._settings_page == "Sounds":
            self._refresh_sound_settings()

    def _apply_detected_skills(self, matches):
        if not self.settings["skills"]["auto_identify"]:
            return
        changed_with_cd = []
        for idx, slot in enumerate(self.settings["skills"]["slots"]):
            if not slot.get("enabled", True):
                continue
            name = matches.get(slot.get("detect_id") or slot["key"])
            if name and _skill_name_key(name) != _skill_name_key(slot["name"]):
                old_name = slot.get("name", "").strip()
                old_cd = float(slot.get("cooldown", 0.0) or 0.0)
                if old_name and old_cd > 0:
                    tag = slot.get("key") or slot.get("detect_id") or slot["id"]
                    changed_with_cd.append((slot["id"], tag, old_name, name, old_cd))
                if slot["id"] in self._skill_name_vars:
                    self._skill_name_vars[slot["id"]].set(name)
                else:
                    self._on_skill_name_changed(idx, name)
        if changed_with_cd:
            self._prompt_reset_changed_cooldowns(changed_with_cd)

    def _reset_skill_cooldowns(self, slot_ids):
        targets = set(slot_ids)
        if not targets:
            return
        changed = False
        for slot in self.settings["skills"]["slots"]:
            sid = slot["id"]
            if sid not in targets:
                continue
            if float(slot.get("cooldown", 0.0) or 0.0) > 0:
                slot["cooldown"] = 0.0
                changed = True
            cd_var = getattr(self, "_skill_cd_vars", {}).get(sid)
            if cd_var is not None and cd_var.get() != "":
                cd_var.set("")
        if changed:
            self._ui_dirty_counter += 1
            self._layout_version += 1
            self._schedule_save()
            if hasattr(self, "preview"):
                self._refresh_preview()

    def _prompt_reset_changed_cooldowns(self, changed):
        existing = getattr(self, "_cd_reset_prompt", None)
        if existing is not None:
            try:
                if existing.winfo_exists():
                    existing.destroy()
            except tk.TclError:
                pass
            self._cd_reset_prompt = None

        theme = self._app_theme()
        win = tk.Toplevel(self.root, bg=theme.bg)
        self._cd_reset_prompt = win
        win.withdraw()
        win.title("Skills changed")
        win.resizable(False, False)
        try:
            win.attributes("-topmost", True)
        except tk.TclError:
            pass

        def close():
            if getattr(self, "_cd_reset_prompt", None) is win:
                self._cd_reset_prompt = None
            if win.winfo_exists():
                win.destroy()

        def reset_and_close():
            self._reset_skill_cooldowns([entry[0] for entry in changed])
            close()

        win.protocol("WM_DELETE_WINDOW", close)
        build_ornament_rail(win, theme, height=7).pack(fill="x")
        body = tk.Frame(win, bg=theme.panel, padx=16, pady=14)
        body.pack(fill="both", expand=True)
        self._label(body, "Skills changed", theme.accent_hi, 11, True).pack(anchor="w")
        tk.Frame(body, bg=theme.line, height=1).pack(fill="x", pady=(8, 10))
        self._label(
            body,
            "Skill assignments changed on slots with saved cooldowns.\nReset cooldowns for only the changed skills?",
            theme.text, 9, wraplength=330, justify="left",
        ).pack(anchor="w")

        list_box = tk.Frame(body, bg=theme.panel_2, padx=10, pady=8,
                            highlightthickness=1, highlightbackground=theme.line)
        list_box.pack(fill="x", pady=(10, 12))
        for _sid, tag, old_name, new_name, old_cd in changed:
            cd_str = f"{old_cd:g}s"
            self._label(
                list_box, f"{tag}:  {old_name}  →  {new_name}  ({cd_str})",
                theme.accent_hi, 8, True, bg=theme.panel_2, wraplength=310, justify="left",
            ).pack(anchor="w", pady=1)

        actions = tk.Frame(body, bg=theme.panel)
        actions.pack(fill="x")
        reset_btn = self._button(actions, "Reset cooldowns", reset_and_close, primary=True, compact=True)
        reset_btn.pack(side="right")
        keep_btn = self._button(actions, "Keep cooldowns", close, compact=True)
        keep_btn.pack(side="right", padx=(0, 8))
        win._reset_btn = reset_btn
        win._keep_btn = keep_btn

        win.bind("<Return>", lambda _e: reset_and_close())
        win.bind("<Escape>", lambda _e: close())
        win.update_idletasks()
        w, h = win.winfo_reqwidth(), win.winfo_reqheight()
        try:
            sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
            x = max(0, (sw - w) // 2)
            y = max(0, (sh - h) // 2)
        except tk.TclError:
            x, y = 200, 200
        win.geometry(f"{w}x{h}+{x}+{y}")
        self._style_windows_title_bar(win)
        win.deiconify()
        win.lift()
        return win

    def _prompt_restart_after_cuda_switch(self, new_system, *, was_running=False, cuda_active=False):
        existing = getattr(self, "_cuda_restart_prompt", None)
        if existing is not None:
            try:
                if existing.winfo_exists():
                    existing.destroy()
            except tk.TclError:
                pass
            self._cuda_restart_prompt = None

        theme = self._app_theme()
        win = tk.Toplevel(self.root, bg=theme.bg)
        self._cuda_restart_prompt = win
        win.withdraw()
        win.title("Restart VaalAuras")
        win.resizable(False, False)
        try:
            win.attributes("-topmost", True)
        except tk.TclError:
            pass

        def close(*, resume_worker=True):
            if getattr(self, "_cuda_restart_prompt", None) is win:
                self._cuda_restart_prompt = None
            if win.winfo_exists():
                win.destroy()
            if resume_worker and was_running:
                self._restart_worker_if_running()

        def restart_now():
            if getattr(self, "_cuda_restart_prompt", None) is win:
                self._cuda_restart_prompt = None
            if win.winfo_exists():
                win.destroy()
            self._restart_application()

        win.protocol("WM_DELETE_WINDOW", close)
        build_ornament_rail(win, theme, height=7).pack(fill="x")
        body = tk.Frame(win, bg=theme.panel, padx=16, pady=14)
        body.pack(fill="both", expand=True)
        self._label(body, "Restart recommended", theme.accent_hi, 11, True).pack(anchor="w")
        tk.Frame(body, bg=theme.line, height=1).pack(fill="x", pady=(8, 10))
        if cuda_active:
            detail = (
                f"Switched from CUDA NVIDIA to {new_system}.\n\n"
                "NVIDIA's CUDA driver keeps ~300+ MB of VRAM and memory reserved until "
                "VaalAuras restarts. Restart now to fully release CUDA resources?"
            )
        else:
            detail = (
                f"Switched from CUDA NVIDIA to {new_system}.\n\n"
                "Restart VaalAuras now to start cleanly on the new detection backend?"
            )
        self._label(
            body, detail, theme.text, 9, wraplength=340, justify="left",
        ).pack(anchor="w", pady=(0, 14))

        actions = tk.Frame(body, bg=theme.panel)
        actions.pack(fill="x")
        restart_btn = self._button(actions, "Restart now", restart_now, primary=True, compact=True)
        restart_btn.pack(side="right")
        later_btn = self._button(actions, "Later", close, compact=True)
        later_btn.pack(side="right", padx=(0, 8))
        win._restart_btn = restart_btn
        win._later_btn = later_btn

        win.bind("<Return>", lambda _e: restart_now())
        win.bind("<Escape>", lambda _e: close())
        win.update_idletasks()
        w, h = win.winfo_reqwidth(), win.winfo_reqheight()
        try:
            sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
            x = max(0, (sw - w) // 2)
            y = max(0, (sh - h) // 2)
        except tk.TclError:
            x, y = 200, 200
        win.geometry(f"{w}x{h}+{x}+{y}")
        self._style_windows_title_bar(win)
        win.deiconify()
        win.lift()
        return win

    def _prompt_update_available(self, release):
        import queue
        import threading
        from va_updater import (
            launch_staged_update_and_relaunch,
            plan_delta_update,
            stage_delta_update,
        )

        existing = getattr(self, "_update_prompt", None)
        if existing is not None:
            try:
                if existing.winfo_exists():
                    existing.destroy()
            except tk.TclError:
                pass
            self._update_prompt = None

        theme = self._app_theme()
        win = tk.Toplevel(self.root, bg=theme.bg)
        self._update_prompt = win
        win.withdraw()
        win.title(f"VaalAuras Update v{release.version}")
        win.resizable(False, False)
        try:
            win.attributes("-topmost", True)
        except tk.TclError:
            pass

        cancel_event = threading.Event()
        events = queue.SimpleQueue()
        state = {"plan": None, "busy": False, "poll_job": None}

        def close():
            cancel_event.set()
            progress_bar.stop()
            poll_job = state.get("poll_job")
            if poll_job is not None:
                state["poll_job"] = None
                try:
                    win.after_cancel(poll_job)
                except tk.TclError:
                    pass
            if getattr(self, "_update_prompt", None) is win:
                self._update_prompt = None
            try:
                if win.winfo_exists():
                    win.destroy()
            except tk.TclError:
                pass

        def skip_version():
            self.settings["skipped_update_version"] = release.version
            self._schedule_save()
            close()

        win.protocol("WM_DELETE_WINDOW", close)
        build_ornament_rail(win, theme, height=7).pack(fill="x")
        body = tk.Frame(win, bg=theme.panel, padx=18, pady=14)
        body.pack(fill="both", expand=True)
        self._label(body, f"VaalAuras v{release.version} is available", theme.accent_hi, 12, True).pack(anchor="w")
        self._label(body, f"Installed version: v{APP_VERSION}", theme.muted, 9).pack(anchor="w", pady=(2, 0))
        tk.Frame(body, bg=theme.line, height=1).pack(fill="x", pady=(8, 10))

        notes_text = (release.notes or "A new release of VaalAuras is ready to install.").strip()
        if len(notes_text) > 480:
            notes_text = notes_text[:477].rstrip() + "..."
        self._label(body, notes_text, theme.text, 9, wraplength=380, justify="left").pack(anchor="w", pady=(0, 10))

        delta_lbl = self._label(
            body, "Calculating minimal update download...", theme.accent, 8, True, wraplength=380, justify="left",
        )
        delta_lbl.pack(anchor="w", pady=(0, 8))

        progress_bar = _BloodProgressBar(body, width=380, bg=theme.panel)

        actions = tk.Frame(body, bg=theme.panel)
        actions.pack(fill="x", pady=(4, 0))

        def start_install():
            if state["busy"]:
                return
            plan = state["plan"]
            if plan is None:
                return
            if plan.needs_full_installer:
                target_url = (
                    plan.installer_asset.download_url
                    if (plan.installer_asset is not None
                        and str(plan.installer_asset.download_url).lower().startswith("https://"))
                    else "https://vaalauras.com"
                )
                webbrowser.open_new_tab(target_url)
                close()
                return

            state["busy"] = True
            delta_lbl.configure(fg=theme.accent)
            update_btn.configure(state="disabled", text="Downloading...")
            skip_btn.configure(state="disabled")
            later_btn.configure(text="Cancel")
            progress_bar.pack(fill="x", pady=(0, 10), before=actions)
            progress_bar.start()

            def _on_status(text, pct):
                events.put(("status", (text, pct)))

            def _dl_worker():
                import shutil
                try:
                    staging = stage_delta_update(plan, on_status=_on_status, cancel_event=cancel_event)
                    if cancel_event.is_set():
                        shutil.rmtree(staging, ignore_errors=True)
                        return
                    launch_staged_update_and_relaunch(plan, staging)
                    events.put(("done", None))
                except InterruptedError:
                    pass
                except Exception as err:
                    events.put(("error", str(err)))

            threading.Thread(target=_dl_worker, name="VaalAurasUpdateDownload", daemon=True).start()

        update_btn = self._button(actions, "Update & Restart", start_install, primary=True, compact=True)
        update_btn.configure(state="disabled")
        update_btn.pack(side="right")
        later_btn = self._button(actions, "Later", close, compact=True)
        later_btn.pack(side="right", padx=(0, 8))
        skip_btn = self._button(actions, f"Skip v{release.version}", skip_version, compact=True)
        skip_btn.pack(side="left")

        win._update_btn = update_btn
        win._later_btn = later_btn
        win._skip_btn = skip_btn
        win._progress_bar = progress_bar

        def _drain_events():
            state["poll_job"] = None
            try:
                if not win.winfo_exists():
                    return
            except tk.TclError:
                return
            try:
                while True:
                    kind, payload = events.get_nowait()
                    if kind == "plan":
                        plan = payload
                        state["plan"] = plan
                        mb = plan.estimated_download_bytes / 1_048_576.0
                        if plan.needs_full_installer:
                            delta_lbl.configure(
                                text=f"Installer update ({mb:.1f} MB) — existing Python & GPU runtime will be reused."
                                if mb > 0 else "Installer update ready to download from vaalauras.com."
                            )
                            update_btn.configure(state="normal", text="Download Installer")
                        else:
                            scope = "compiled app + updated assets" if plan.need_assets_pak else "compiled app only (assets unchanged)"
                            delta_lbl.configure(
                                text=f"Delta update: {mb:.1f} MB — {scope}. Python & GPU runtime reused."
                            )
                            update_btn.configure(state="normal", text="Update & Restart")
                    elif kind == "status":
                        text, pct = payload
                        delta_lbl.configure(text=text)
                        progress_bar.set(pct)
                    elif kind == "plan_error":
                        state["busy"] = False
                        progress_bar.stop()
                        delta_lbl.configure(text=f"Update verification failed: {payload}", fg=theme.red)
                        update_btn.configure(state="disabled", text="Update Blocked")
                        skip_btn.configure(state="normal")
                        later_btn.configure(text="Close")
                    elif kind == "error":
                        state["busy"] = False
                        progress_bar.stop()
                        delta_lbl.configure(text=f"Update failed: {payload}", fg=theme.red)
                        update_btn.configure(state="normal", text="Retry Update")
                        skip_btn.configure(state="normal")
                        later_btn.configure(text="Close")
                    elif kind == "done":
                        progress_bar.set(100.0)
                        progress_bar.stop()
                        self._close()
                        return
            except queue.Empty:
                pass
            try:
                if win.winfo_exists():
                    state["poll_job"] = win.after(50, _drain_events)
            except tk.TclError:
                pass

        def _plan_worker():
            try:
                plan = plan_delta_update(release)
                events.put(("plan", plan))
            except Exception as err:
                events.put(("plan_error", str(err)))

        threading.Thread(target=_plan_worker, name="VaalAurasUpdatePlan", daemon=True).start()
        state["poll_job"] = win.after(50, _drain_events)

        win.bind("<Escape>", lambda _e: close())
        win.update_idletasks()
        w, h = win.winfo_reqwidth(), win.winfo_reqheight()
        try:
            sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
            rx, ry = self.root.winfo_rootx(), self.root.winfo_rooty()
            rw, rh = self.root.winfo_width(), self.root.winfo_height()
            px = max(0, min(sw - w, rx + (rw - w) // 2)) if rw > 40 else (sw - w) // 2
            py = max(0, min(sh - h, ry + (rh - h) // 2)) if rh > 40 else (sh - h) // 2
            win.geometry(f"+{px}+{py}")
        except tk.TclError:
            pass
        self._style_windows_title_bar(win)
        win.deiconify()
        win.lift()
        return win

    def _set_skill_dynamic_cd(self, slot, enabled):
        slot["dynamic_cd"] = enabled
        self._skill_cooldown_states.pop(slot["id"], None)
        self._settings_changed()

    def _on_skill_cd_changed(self, idx, val_str):
        slots = self.settings["skills"]["slots"]
        if idx >= len(slots): return
        try:
            val = float(val_str.strip()) if val_str.strip() else 0.0
        except ValueError:
            val = 0.0
        slots[idx]["cooldown"] = max(0.0, val) if math.isfinite(val) else 0.0
        self._ui_dirty_counter += 1
        self._layout_version += 1
        self._schedule_save()

    def _check(self, parent, label, key, nested=False, *, inline=False):
        get = (lambda: self._get_nested(key)) if nested else (lambda: bool(self.settings[key]))
        def set_(v):
            if key == "skills.separate_slots" and v:
                migrate_skill_row_anchors(self.settings)
                self._selected_skill_elements = ()
            elif key == "skills.separate_slots":
                self._selected_skill_elements = ()
            elif key == "skills.auto_identify" and not v:
                self._clear_skill_switch()
            if nested: self._set_nested(key, v)
            else: self.settings[key] = v
            if key == "show_overlay_in_hideouts":
                self._layout_version += 1
                self._schedule_save()
            elif key == "preview_snap":
                self._schedule_save()
            elif (key in ("show_text", "show_charms", "show_flasks", "flasks.show_text", "show_divinity_wings",
                          "skills.show_cd_text", "skills.cd_whole_seconds", "skills.auto_identify",
                          "skills.separate_slots", "skills.show_key_text")
                  or key in (*RESOURCE_BORDER_GLOW_KEYS, *RESOURCE_CONDITIONAL_COLOR_KEYS)
                  or key.split(".", 1)[0] in EFFECT_SLOT_KEYS):
                group, _, field = key.partition(".")
                if key in ("show_charms", "show_flasks") and not v:
                    self._prune_effect_selection()
                if group in EFFECT_SLOT_KEYS and field == "enabled":
                    kind = self._effect_ui[group].kind
                    if not effect_capture_enabled(self.settings, kind):
                        self._effect_trackers[kind].clear()
                    self._prune_effect_selection()
                self._appearance_changed()
            else:
                self._settings_changed()
        variable = tk.BooleanVar(value=bool(get()))
        group, _, field = key.partition(".")
        if (key in ("skills.enabled", "skills.separate_slots", "skills.show_key_text")
                or key in (*RESOURCE_BORDER_GLOW_KEYS, *RESOURCE_CONDITIONAL_COLOR_KEYS)
                or group in EFFECT_SLOT_KEYS and field == "show_cd_text"):
            self._layout_controls[key] = variable.set
        check = self._themed_checkbox(parent, label, variable, lambda: set_(variable.get()))
        if inline:
            check.pack(side="right", padx=(0, 4))
        else:
            check.pack(fill="x", pady=2)
        return check

    def _themed_checkbox(self, parent, label, variable, command):
        theme = self._app_theme()
        return tk.Checkbutton(
            parent, text=label, variable=variable, command=command,
            bg=theme.panel, fg=theme.text, disabledforeground=theme.muted,
            selectcolor=theme.panel_2, activebackground=theme.panel,
            activeforeground=theme.accent_hi, font=("Segoe UI", 9), bd=0,
            highlightthickness=0, cursor="hand2", anchor="w",
        )

    def _slider(self, parent, label, key, low, high, resolution, suffix=""):
        theme = self._app_theme()
        nested = "." in key
        get_val = (lambda: self._get_nested(key)) if nested else (lambda: self.settings[key])
        gap_directions = None

        def begin_gap_drag(_event):
            nonlocal gap_directions
            elements, _ = _layout_elements(self.settings)
            gap_directions = _center_gap_directions(elements)

        def end_gap_drag(_event):
            nonlocal gap_directions
            gap_directions = None

        def set_val(v):
            group, _, field = key.partition(".")
            if group in ICON_SLOT_KEYS and field in ("slot_size", "icons_per_row", "column_gap", "row_gap", "gap", "width", "height"):
                _set_effect_geometry(self.settings, group, field, v)
            elif key == "gap":
                _move_center_gap(self.settings, v, directions=gap_directions)
            elif nested:
                self._set_nested(key, v)
            else:
                self.settings[key] = v
            if group in EFFECT_SLOT_KEYS and field == "slot_count":
                self._prune_effect_selection()
                self._select_catalog_effect(group)
            if (group in ICON_SLOT_KEYS or group == "overlay_alpha"
                    or key.startswith(("skills.cd_text_", "skills.key_text_"))
                    or key in ("low_life", "low_mana")):
                self._appearance_changed()
            else:
                self._settings_changed()

        row = tk.Frame(parent, bg=theme.panel)
        row.pack(fill="x", pady=3)
        top = tk.Frame(row, bg=theme.panel)
        top.pack(fill="x")
        self._label(top, label, theme.text, 9).pack(side="left")
        value_label = self._label(top, "", theme.accent_hi, 9, True)
        value_label.pack(side="right")

        def display(value):
            v = float(value)
            if key in ("low_life", "low_mana"): return f"{round(v * 100)}%"
            if key == "poll_delay": return f"{v:.2f} s"
            if key.endswith((".cd_text_size", ".key_text_size")) and not v: return "Auto"
            return f"{int(round(v))}{suffix}"
        def changed(value):
            number = round(float(value) / resolution) * resolution
            if isinstance(get_val(), int): number = int(round(number))
            else: number = round(number, 4)
            variable.set(number)
            set_val(number)
            value_label.config(text=display(number))
        value_label.config(text=display(get_val()))

        variable = tk.DoubleVar(value=float(get_val()))
        group, _, field = key.partition(".")
        if (key in POSITION_FIELDS or group == "skills" and field in SKILL_LAYOUT_FIELDS
                or group in EFFECT_SLOT_KEYS and field in EFFECT_LAYOUT_FIELDS
                or group == "charms" and field in CHARM_LAYOUT_FIELDS
                or group == "flasks" and field in FLASK_LAYOUT_FIELDS):
            def sync(value):
                variable.set(value)
                value_label.configure(text=display(value))
            self._layout_controls[key] = sync
        scale = ttk.Scale(row, from_=low, to=high, orient="horizontal", variable=variable,
                          command=changed, style="Vaal.Horizontal.TScale", length=245)
        if key == "gap":
            scale.bind("<ButtonPress-1>", begin_gap_drag)
            scale.bind("<ButtonRelease-1>", end_gap_drag)
        scale.pack(fill="x", pady=(3, 2))

    def _spin(self, parent, label, key, low, high, step):
        theme = self._app_theme()
        row = tk.Frame(parent, bg=theme.panel)
        row.pack(fill="x", pady=3)
        self._label(row, label, theme.text, 9).pack(side="left")
        variable = tk.StringVar(value=str(self.settings[key]))
        def changed(*_):
            try: number = int(variable.get())
            except ValueError: return
            number = max(low, min(high, number))
            if number != self.settings[key]:
                _move_layout_origin(self.settings, key, number)
                self._settings_changed()
        variable.trace_add("write", changed)
        if key in POSITION_FIELDS:
            self._layout_controls[key] = lambda value: variable.set(str(value))
        self._spinbox(row, variable, low, high, step)

    def _spinbox(self, parent, variable, low, high, step, **options):
        theme = self._app_theme()
        spinbox = tk.Spinbox(parent, from_=low, to=high, increment=step, textvariable=variable, width=8,
                             bg=theme.panel_2, fg=theme.text, insertbackground=theme.text,
                             buttonbackground=theme.panel_3,
                             relief="flat", bd=0, highlightthickness=1, highlightbackground=theme.line,
                             highlightcolor=theme.accent, font=("Segoe UI", 9), **options)
        spinbox.pack(side="right")
        return spinbox

    def _color_swatch(self, parent, key, label, index, *, toggle=None):
        theme = self._app_theme()
        row = tk.Frame(parent, bg=theme.panel)
        row.grid(row=index // 2, column=index % 2, sticky="ew", padx=(0, 10), pady=4)
        parent.columnconfigure(index % 2, weight=1)
        self._label(row, label, theme.text, 8).pack(side="left")
        swatch = tk.Button(row, bg=self.settings["colors"][key], width=3, height=1,
                           relief="flat", bd=0, cursor="hand2",
                           command=lambda k=key: self._pick_color(k),
                           highlightthickness=1, highlightbackground=theme.line)
        swatch.pack(side="right")
        if toggle is not None:
            self._check(row, "", toggle, inline=True)
        self.swatches[key] = swatch

    def _pick_color(self, key):
        color = ask_themed_color(
            self.root,
            initial_color=self.settings["colors"][key],
            title=f"Choose {key.replace('_', ' ')} color",
            theme=self._app_theme(),
            style_window=self._style_windows_title_bar,
        )
        if color:
            if key in STAT_NAMES:
                for name in self._bar_editor_selection():
                    self.settings["colors"][name] = color
                self._update_bar_swatch()
            else:
                self.settings["colors"][key] = color
                self.swatches[key].config(bg=color)
                if key == "early_glow":
                    self._sample_glow_start = time.monotonic()
            self._appearance_changed()
            self._refresh_preview()


    def _bar_control_order(self, side, bars):
        order = self.settings[f"bar_order_{side}"]
        visible = iter(sorted((name for name in order if name in bars), key=lambda name: bars[name][1]))
        return [next(visible) if name in bars else name for name in order]

    def _render_bar_controls(self):
        theme = self._app_theme()
        for child in self.bar_controls.winfo_children(): child.destroy()
        self._label(self.bar_controls, "RESOURCE VISIBILITY & ORDER", theme.accent, 8, True).pack(anchor="w", pady=(0, 6))
        columns = tk.Frame(self.bar_controls, bg=theme.panel)
        columns.pack(fill="x")
        bars, _, _, _, _ = self._layout_geometry()
        for col, (side, title) in enumerate((("left", "LEFT STACK"), ("right", "RIGHT STACK"))):
            panel = tk.Frame(columns, bg=theme.panel_2, highlightbackground=theme.line, highlightthickness=1)
            panel.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 7, 0))
            columns.columnconfigure(col, weight=1)
            self._label(panel, title, theme.muted, 7, True, bg=theme.panel_2).pack(anchor="w", padx=8, pady=(6, 3))
            order = self._bar_control_order(side, bars)
            visible = [name for name in order if name in bars]
            for name in order:
                row = tk.Frame(panel, bg=theme.panel_2)
                row.pack(fill="x", padx=6, pady=1)
                variable = self._bar_visibility_vars[name]
                variable.set(name in bars)
                tk.Checkbutton(row, text=BAR_LABELS[name], variable=variable,
                               command=lambda n=name, v=variable: self._set_bar_visible(n, v.get()),
                               bg=theme.panel_2, fg=theme.text, selectcolor=theme.panel_3,
                               activebackground=theme.panel_2,
                               activeforeground=theme.accent_hi, font=("Segoe UI", 8), bd=0,
                               highlightthickness=0, cursor="hand2", anchor="w").pack(side="left", fill="x", expand=True)
                up = tk.Button(row, text="↑", width=2, command=lambda s=side, n=name: self._move_bar(s, n, -1),
                               bg=theme.panel_3, fg=theme.text, activebackground=theme.accent, relief="flat", bd=0,
                               font=("Segoe UI", 8, "bold"), cursor="hand2",
                               state="normal" if name in bars and name != visible[0] else "disabled")
                down = tk.Button(row, text="↓", width=2, command=lambda s=side, n=name: self._move_bar(s, n, 1),
                                 bg=theme.panel_3, fg=theme.text, activebackground=theme.accent, relief="flat", bd=0,
                                 font=("Segoe UI", 8, "bold"), cursor="hand2",
                                 state="normal" if name in bars and name != visible[-1] else "disabled")
                up.pack(side="left", padx=(2, 1)); down.pack(side="left")

    def _set_bar_visible(self, name, visible):
        self.settings["bar_visibility"][name] = bool(visible)
        self._render_bar_controls()
        self._settings_changed()
        self._refresh_preview()

    def _move_bar(self, side, name, delta):
        bars, _, _, _, _ = self._layout_geometry()
        order = self._bar_control_order(side, bars)
        visible = [bar for bar in order if bar in bars]
        if name not in visible:
            return
        target = visible.index(name) + delta
        if not 0 <= target < len(visible):
            return
        other = visible[target]
        rename = {name: other, other: name}
        self.settings[f"bar_order_{side}"] = [rename.get(bar, bar) for bar in order]
        # Swap the two positions and keep the dock links attached to those positions.
        positions = {}
        for bar, placement in self.settings["bar_positions"].items():
            parent = placement.get("bar")
            if parent in rename:
                placement = {**placement, "bar": rename[parent]}
            positions[rename.get(bar, bar)] = placement
        self.settings["bar_positions"] = positions
        self.settings["layout_anchors"] = {
            rename.get(key, key): {role: {**link, "target": rename.get(link["target"], link["target"])}
                                   for role, link in links.items()}
            for key, links in self.settings["layout_anchors"].items()
        }
        self._render_bar_controls()
        self._appearance_changed()
        self._refresh_preview()


    def _update_status(self):
        if self.status == self._last_ui_status:
            return
        theme = self._app_theme()
        self._last_ui_status = self.status
        color, label = {"stopped": (theme.muted, "Stopped"), "calibrating": (theme.accent, "Calibrating"),
                        "running": (theme.green, "Tracking"), "warning": (theme.accent, "Partial detection"),
                        "error": (theme.red, "Detection error")}.get(self.status, (theme.muted, self.status.upper()))
        self.status_dot.delete("all")
        self.status_dot.create_oval(1, 1, 9, 9, fill=color, outline="")
        self.status_text.config(text=label, fg=color)
        layout_actions = getattr(self, "_layout_header_actions", None)
        if layout_actions is not None:
            layout_actions()
