"""App-themed PoE2 color picker dialog replacing the unstyled native OS color chooser."""

import colorsys
import re
import tkinter as tk

import numpy as np
from PIL import Image, ImageTk

from va_theme import (
    AppTheme,
    build_ornament_rail,
    build_panel_sheen,
    get_app_theme,
    render_header_backdrop,
)

HEX_COLOR_RE = re.compile(r"^#?([0-9a-fA-F]{6})$")

# Curated Path of Exile 2 HUD & theme quick-pick swatches (2 rows x 10 columns).
PRESET_SWATCHES = (
    # Row 1: Classic PoE2 resources, status & theme accents
    "#c83b35", "#e05a2b", "#d99b38", "#e8c87a", "#67c93c",
    "#35a86b", "#2db7c4", "#3d78d8", "#7d56e6", "#d459a8",
    # Row 2: Deep atmospheric tones, crisp alerts & neutrals
    "#7f1d24", "#8a3e1a", "#7a5b24", "#285e2e", "#1e5e68",
    "#1d3f7a", "#48297a", "#ffffff", "#b8b0a8", "#201c1c",
)


def parse_hex_color(value: str | None, fallback: str = "#c83b35") -> tuple[int, int, int]:
    """Parse a #rrggbb hex string into an (r, g, b) tuple in 0..255."""
    match = HEX_COLOR_RE.match((value or "").strip())
    if not match:
        match = HEX_COLOR_RE.match(fallback)
    raw = match.group(1) if match else "c83b35"
    return int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)


def format_hex_color(r: int, g: int, b: int) -> str:
    """Format an (r, g, b) triplet as a lowercase #rrggbb hex string."""
    return f"#{max(0, min(255, int(r))):02x}{max(0, min(255, int(g))):02x}{max(0, min(255, int(b))):02x}"


def render_sv_square(hue: float, width: int, height: int) -> Image.Image:
    """Render an RGB saturation-by-value gradient square for a given hue in [0, 1]."""
    s = np.linspace(0.0, 1.0, max(2, width), dtype=np.float32)[None, :]
    v = np.linspace(1.0, 0.0, max(2, height), dtype=np.float32)[:, None]
    r0, g0, b0 = colorsys.hsv_to_rgb(hue % 1.0, 1.0, 1.0)
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[:, :, 0] = np.clip(v * (1.0 - s + s * r0) * 255.0, 0, 255).astype(np.uint8)
    rgb[:, :, 1] = np.clip(v * (1.0 - s + s * g0) * 255.0, 0, 255).astype(np.uint8)
    rgb[:, :, 2] = np.clip(v * (1.0 - s + s * b0) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, "RGB")


def render_hue_bar(width: int, height: int) -> Image.Image:
    """Render a vertical 0..360 degree hue rainbow strip."""
    h_vals = np.linspace(0.0, 1.0, max(2, height), endpoint=False, dtype=np.float32)
    h6 = h_vals * 6.0
    sector = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    q = 1.0 - f
    r = np.select([sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5],
                  [1.0, q, 0.0, 0.0, f, 1.0])
    g = np.select([sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5],
                  [f, 1.0, 1.0, q, 0.0, 0.0])
    b = np.select([sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5],
                  [0.0, 0.0, f, 1.0, 1.0, q])
    col = np.stack([r, g, b], axis=1)
    bar = np.repeat(col[:, None, :], max(1, width), axis=1)
    return Image.fromarray(np.clip(bar * 255.0, 0, 255).astype(np.uint8), "RGB")


class ThemedColorPicker:
    """Modal color chooser styled with the active VaalAuras AppTheme."""

    SV_W = 246
    SV_H = 186
    HUE_W = 22

    def __init__(self, parent, *, initial_color: str = "#c83b35", title: str = "Choose color",
                 theme: AppTheme | None = None, style_window=None):
        self.parent = parent
        self.theme = theme or get_app_theme()
        self.result: str | None = None
        self._syncing = False

        r, g, b = parse_hex_color(initial_color)
        self._initial_hex = format_hex_color(r, g, b)
        self._h, self._s, self._v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
        self._current_hex = self._initial_hex

        t = self.theme
        win = tk.Toplevel(parent, bg=t.bg)
        self.window = win
        win.withdraw()
        win.title("")
        win.resizable(False, False)
        win.transient(parent)
        win.protocol("WM_DELETE_WINDOW", self.cancel)

        # Full-bleed themed ornament rail + painted/textured header banner
        build_ornament_rail(win, t, height=7).pack(fill="x")
        self._build_banner(win, title, t)
        build_panel_sheen(win, t, height=3).pack(fill="x") if t.name == "Modern" else tk.Frame(win, bg=t.panel_border, height=1).pack(fill="x")

        body = tk.Frame(win, bg=t.panel, padx=14, pady=12)
        body.pack(fill="both", expand=True)

        # Top picker area: SV square + Hue strip + Side preview/inputs
        top = tk.Frame(body, bg=t.panel)
        top.pack(fill="x")

        sv_wrap = tk.Frame(top, bg=t.panel_border, padx=1, pady=1)
        sv_wrap.pack(side="left")
        self.sv_canvas = tk.Canvas(sv_wrap, width=self.SV_W, height=self.SV_H, bg=t.ink,
                                   bd=0, highlightthickness=0, cursor="crosshair")
        self.sv_canvas.pack()
        self._sv_img_id = self.sv_canvas.create_image(0, 0, anchor="nw")
        self._sv_ring_outer = self.sv_canvas.create_oval(0, 0, 0, 0, outline="#0a0808", width=3)
        self._sv_ring_inner = self.sv_canvas.create_oval(0, 0, 0, 0, outline="#ffffff", width=1.5)
        self.sv_canvas.bind("<Button-1>", self._on_sv_drag)
        self.sv_canvas.bind("<B1-Motion>", self._on_sv_drag)

        hue_wrap = tk.Frame(top, bg=t.panel_border, padx=1, pady=1)
        hue_wrap.pack(side="left", padx=(10, 0))
        self.hue_canvas = tk.Canvas(hue_wrap, width=self.HUE_W, height=self.SV_H, bg=t.ink,
                                    bd=0, highlightthickness=0, cursor="sb_v_double_arrow")
        self.hue_canvas.pack()
        self._hue_photo = ImageTk.PhotoImage(render_hue_bar(self.HUE_W, self.SV_H), master=win)
        self.hue_canvas.create_image(0, 0, image=self._hue_photo, anchor="nw")
        self._hue_bar_outer = self.hue_canvas.create_rectangle(0, 0, self.HUE_W, 4, outline="#0a0808", width=2)
        self._hue_bar_inner = self.hue_canvas.create_rectangle(1, 1, self.HUE_W - 1, 3, outline="#ffffff", width=1)
        self.hue_canvas.bind("<Button-1>", self._on_hue_drag)
        self.hue_canvas.bind("<B1-Motion>", self._on_hue_drag)

        # Right column: Old/New comparison + Hex & RGB fields
        side = tk.Frame(top, bg=t.panel)
        side.pack(side="left", fill="y", padx=(14, 0))

        preview_frame = tk.Frame(side, bg=t.panel_border, padx=1, pady=1)
        preview_frame.pack(fill="x")
        preview_row = tk.Frame(preview_frame, bg=t.panel_2)
        preview_row.pack(fill="x")
        self.new_swatch = tk.Frame(preview_row, bg=self._current_hex, width=58, height=40)
        self.new_swatch.pack(side="left", fill="both", expand=True)
        self.new_swatch.pack_propagate(False)
        tk.Frame(preview_row, bg=t.panel_border, width=1).pack(side="left", fill="y")
        self.orig_swatch = tk.Frame(preview_row, bg=self._initial_hex, width=58, height=40, cursor="hand2")
        self.orig_swatch.pack(side="left", fill="both", expand=True)
        self.orig_swatch.pack_propagate(False)
        self.orig_swatch.bind("<Button-1>", lambda _e: self.set_hex(self._initial_hex))

        cap_row = tk.Frame(side, bg=t.panel)
        cap_row.pack(fill="x", pady=(3, 8))
        tk.Label(cap_row, text="New", bg=t.panel, fg=t.muted, font=("Segoe UI", 8)).pack(side="left", expand=True)
        tk.Label(cap_row, text="Current", bg=t.panel, fg=t.muted, font=("Segoe UI", 8)).pack(side="left", expand=True)

        # Hex input
        hex_row = tk.Frame(side, bg=t.panel)
        hex_row.pack(fill="x", pady=(0, 6))
        tk.Label(hex_row, text="Hex", bg=t.panel, fg=t.muted, font=("Segoe UI", 9, "bold"),
                 width=4, anchor="w").pack(side="left")
        self.hex_var = tk.StringVar(win, self._current_hex.upper())
        self.hex_entry = tk.Entry(hex_row, textvariable=self.hex_var, width=9, bg=t.panel_3, fg=t.text,
                                  insertbackground=t.accent_hi, relief="flat", font=("Consolas", 9, "bold"),
                                  highlightthickness=1, highlightbackground=t.line, highlightcolor=t.accent)
        self.hex_entry.pack(side="right", ipady=2)
        self.hex_var.trace_add("write", self._on_hex_typed)
        self.hex_entry.bind("<Return>", lambda _e: self.confirm())

        # R / G / B inputs
        self.rgb_vars = {}
        self.rgb_entries = {}
        for channel, label in (("r", "R"), ("g", "G"), ("b", "B")):
            row = tk.Frame(side, bg=t.panel)
            row.pack(fill="x", pady=2)
            tk.Label(row, text=label, bg=t.panel, fg=t.muted, font=("Segoe UI", 9, "bold"),
                     width=4, anchor="w").pack(side="left")
            var = tk.StringVar(win)
            entry = tk.Entry(row, textvariable=var, width=9, bg=t.panel_3, fg=t.text,
                             insertbackground=t.accent_hi, relief="flat", font=("Consolas", 9),
                             highlightthickness=1, highlightbackground=t.line, highlightcolor=t.accent)
            entry.pack(side="right", ipady=2)
            var.trace_add("write", self._on_rgb_typed)
            entry.bind("<Return>", lambda _e: self.confirm())
            self.rgb_vars[channel] = var
            self.rgb_entries[channel] = entry

        # Quick-pick PoE2 Swatches section
        swatch_hdr = tk.Frame(body, bg=t.panel)
        swatch_hdr.pack(fill="x", pady=(12, 5))
        if t.name == "Modern":
            tk.Frame(swatch_hdr, bg=t.accent, width=3, height=10).pack(side="left", padx=(0, 6))
        tk.Label(swatch_hdr, text="PRESETS", bg=t.panel, fg=t.accent, font=("Segoe UI", 8, "bold")).pack(side="left")
        tk.Frame(swatch_hdr, bg=t.line, height=1).pack(side="left", fill="x", expand=True, padx=(8, 0), pady=1)

        grid_frame = tk.Frame(body, bg=t.panel)
        grid_frame.pack(fill="x")
        self.preset_buttons = []
        for idx, swatch_hex in enumerate(PRESET_SWATCHES):
            btn = tk.Button(grid_frame, bg=swatch_hex, activebackground=swatch_hex,
                            width=3, height=1, relief="flat", bd=0, cursor="hand2",
                            highlightthickness=1, highlightbackground=t.line, highlightcolor=t.accent_hi,
                            command=lambda c=swatch_hex: self.set_hex(c))
            btn.bind("<Enter>", lambda _e, b=btn: b.configure(highlightbackground=t.accent_hi))
            btn.bind("<Leave>", lambda _e, b=btn: b.configure(highlightbackground=t.line))
            btn.grid(row=idx // 10, column=idx % 10, padx=2, pady=2, sticky="ew")
            grid_frame.columnconfigure(idx % 10, weight=1)
            self.preset_buttons.append(btn)

        # Action bar
        if t.name == "Modern":
            build_panel_sheen(body, t, height=2).pack(fill="x", pady=(12, 10))
        else:
            tk.Frame(body, bg=t.line, height=1).pack(fill="x", pady=(12, 10))
        actions = tk.Frame(body, bg=t.panel)
        actions.pack(fill="x")
        self.apply_btn = self._action_button(actions, "Apply color", self.confirm, primary=True)
        self.apply_btn.pack(side="right")
        self.cancel_btn = self._action_button(actions, "Cancel", self.cancel, primary=False)
        self.cancel_btn.pack(side="right", padx=(0, 8))
        if t.name == "Modern":
            build_panel_sheen(win, t, height=2).pack(fill="x")

        win.bind("<Escape>", lambda _e: self.cancel())
        self._redraw_sv()
        self._sync_controls()

        win.update_idletasks()
        self._paint_banner(win.winfo_reqwidth())
        self._center_on_parent()
        if style_window is not None:
            try:
                style_window(win)
            except Exception:
                pass
        win.deiconify()
        win.lift()
        win.grab_set()
        self.hex_entry.focus_set()

    def _build_banner(self, parent, title: str, theme: AppTheme):
        banner_h = 34
        canvas = tk.Canvas(parent, height=banner_h, bg=theme.bg, bd=0, highlightthickness=0)
        canvas.pack(fill="x")
        self._banner_canvas = canvas
        self._banner_bg_id = canvas.create_image(0, 0, anchor="nw")
        self._banner_height = banner_h
        self._banner_width = 0
        title_x = 22 if theme.name == "Modern" else 14
        title_fg = theme.text if theme.name == "Modern" else theme.accent_hi
        if theme.name == "Modern":
            canvas.create_rectangle(12, 9, 15, banner_h - 9, fill=theme.accent, outline="")
        canvas.create_text(title_x + 1, banner_h // 2 + 1, text=title, fill="#050404",
                           font=(theme.title_font, 11, "bold"), anchor="w")
        canvas.create_text(title_x, banner_h // 2, text=title, fill=title_fg,
                           font=(theme.title_font, 11, "bold"), anchor="w")
        canvas.bind("<Configure>", lambda e: self._paint_banner(e.width))

    def _paint_banner(self, width: int):
        width = max(1, int(width))
        if width <= 1 or width == self._banner_width:
            return
        self._banner_width = width
        art = render_header_backdrop(self.theme, width, self._banner_height)
        if art is not None:
            photo = ImageTk.PhotoImage(art, master=self.window)
            self._banner_photo = photo
            self._banner_canvas.itemconfigure(self._banner_bg_id, image=photo)

    def _action_button(self, parent, text: str, command, *, primary: bool = False):
        t = self.theme
        normal = t.primary if primary else t.panel_3
        hover = t.primary_hover if primary else t.btn_hover
        border = t.primary_border if primary else t.btn_border
        hover_border = t.accent_hi if (t.name == "Modern" and primary) else (t.panel_glow if t.name == "Modern" else border)
        fg = t.primary_fg if primary else t.text
        btn = tk.Button(parent, text=text, command=command, bg=normal, fg=fg,
                        activebackground=hover, activeforeground=fg,
                        relief="flat", bd=0, padx=14, pady=6,
                        font=("Segoe UI", 9, "bold"), cursor="hand2",
                        highlightthickness=1, highlightbackground=border, highlightcolor=t.accent)
        btn.bind("<Enter>", lambda _e: btn.configure(bg=hover, highlightbackground=hover_border))
        btn.bind("<Leave>", lambda _e: btn.configure(bg=normal, highlightbackground=border))
        return btn

    def _center_on_parent(self):
        win = self.window
        w, h = win.winfo_reqwidth(), win.winfo_reqheight()
        try:
            pw, ph = self.parent.winfo_width(), self.parent.winfo_height()
            if pw > 1 and ph > 1:
                px, py = self.parent.winfo_rootx(), self.parent.winfo_rooty()
                x = px + (pw - w) // 2
                y = py + (ph - h) // 2
            else:
                x, y = 120, 120
        except tk.TclError:
            x, y = 120, 120
        win.geometry(f"{w}x{h}+{x}+{y}")

    def _redraw_sv(self):
        img = render_sv_square(self._h, self.SV_W, self.SV_H)
        self._sv_photo = ImageTk.PhotoImage(img, master=self.window)
        self.sv_canvas.itemconfigure(self._sv_img_id, image=self._sv_photo)

    def _sync_controls(self, *, update_hex: bool = True, update_rgb: bool = True):
        r, g, b = (round(c * 255) for c in colorsys.hsv_to_rgb(self._h, self._s, self._v))
        self._current_hex = format_hex_color(r, g, b)
        self.new_swatch.configure(bg=self._current_hex)

        sx = max(0.0, min(self.SV_W - 1, self._s * (self.SV_W - 1)))
        sy = max(0.0, min(self.SV_H - 1, (1.0 - self._v) * (self.SV_H - 1)))
        self.sv_canvas.coords(self._sv_ring_outer, sx - 6, sy - 6, sx + 6, sy + 6)
        self.sv_canvas.coords(self._sv_ring_inner, sx - 5, sy - 5, sx + 5, sy + 5)

        hy = max(1.0, min(self.SV_H - 3, self._h * (self.SV_H - 1)))
        self.hue_canvas.coords(self._hue_bar_outer, 0, hy - 2, self.HUE_W, hy + 2)
        self.hue_canvas.coords(self._hue_bar_inner, 1, hy - 1, self.HUE_W - 1, hy + 1)

        self._syncing = True
        try:
            if update_hex:
                self.hex_var.set(self._current_hex.upper())
            if update_rgb:
                for ch, val in (("r", r), ("g", g), ("b", b)):
                    self.rgb_vars[ch].set(str(val))
        finally:
            self._syncing = False

    def _on_sv_drag(self, event):
        self._s = max(0.0, min(1.0, event.x / max(1, self.SV_W - 1)))
        self._v = max(0.0, min(1.0, 1.0 - event.y / max(1, self.SV_H - 1)))
        self._sync_controls()

    def _on_hue_drag(self, event):
        self._h = max(0.0, min(0.9999, event.y / max(1, self.SV_H - 1)))
        self._redraw_sv()
        self._sync_controls()

    def _on_hex_typed(self, *_args):
        if self._syncing:
            return
        match = HEX_COLOR_RE.match(self.hex_var.get().strip())
        if not match:
            return
        r, g, b = parse_hex_color(match.group(1))
        self.set_rgb(r, g, b, update_hex=False)

    def _on_rgb_typed(self, *_args):
        if self._syncing:
            return
        try:
            r = int(self.rgb_vars["r"].get())
            g = int(self.rgb_vars["g"].get())
            b = int(self.rgb_vars["b"].get())
        except ValueError:
            return
        if not all(0 <= c <= 255 for c in (r, g, b)):
            return
        self.set_rgb(r, g, b, update_rgb=False)

    def set_hex(self, color: str):
        r, g, b = parse_hex_color(color, self._current_hex)
        self.set_rgb(r, g, b)

    def set_rgb(self, r: int, g: int, b: int, *, update_hex: bool = True, update_rgb: bool = True):
        h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
        if s > 0.0:
            self._h = h
        self._s, self._v = s, v
        self._redraw_sv()
        self._sync_controls(update_hex=update_hex, update_rgb=update_rgb)

    def _close(self):
        try:
            self.window.grab_release()
        except tk.TclError:
            pass
        if self.window.winfo_exists():
            self.window.destroy()

    def confirm(self):
        self.result = self._current_hex
        self._close()

    def cancel(self):
        self.result = None
        self._close()


def ask_themed_color(parent, *, initial_color: str = "#c83b35", title: str = "Choose color",
                     theme: AppTheme | None = None, style_window=None) -> str | None:
    """Open the modal themed color picker and return #rrggbb on confirm or None on cancel."""
    dialog = ThemedColorPicker(parent, initial_color=initial_color, title=title,
                               theme=theme, style_window=style_window)
    parent.wait_window(dialog.window)
    return dialog.result
