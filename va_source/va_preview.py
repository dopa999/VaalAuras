"""Interactive HUD preview and drag-and-drop editing in the main window."""

import math
import time
import tkinter as tk
from collections import defaultdict
from tkinter import ttk

from va_charms import sample_charms
from va_config import (
    BAR_COLORS,
    BAR_LABELS,
    CHARM_SLOT_KEYS,
    CONTROL_MASK,
    CUSTOM_EFFECT_BARS,
    DEFAULT_SETTINGS,
    EFFECT_GROUPS,
    EFFECT_SLOT_GROUPS,
    FLASK_LABELS,
    FLASK_SLOT_KEYS,
    ICON_SLOT_GROUPS,
    ICON_SLOT_KEYS,
    LAYOUT_GRID,
    OVERLAY_ALPHA_MODULES,
    REFERENCE_SIZE,
    SIDE_ORDER,
    active_warcry_skills,
    app_theme_name,
    effect_bar_label,
    exerted_counter_config,
    is_warcry_skill,
)
from va_effect_glow import effect_glow_frame
from va_flasks import sample_flasks
from va_hud_layout import (
    _editable_layout, _hidden_live_bars, _layout_selection_group, _move_layout_group, _toggle_layout_selection,
    divinity_wing_layout,
)
from va_layout_anchors import centered_position_origin, limit_group_delta, snap_drag, snap_targets
from va_layout_menu import LayoutMenu
from va_layout_presets import SKILL_BINDING_FIELDS
from va_overlay import (
    ImageTk, _animate_resource_glows, _animate_resource_textures, _create_resource_bar, _draw_divinity_wings,
    _update_resource_bar,
)
from va_perf_monitor import PerfGraphWidget
from va_preview_layer import PreviewOpacityLayer
from va_theme import get_app_theme, render_modern_canvas_backdrop


def _preview_axis_pixels(rects, scale, axis):
    """Snap shared edges together and keep one-pixel seams between adjacent elements."""
    across = 1 - axis
    starts = defaultdict(list)
    ends = defaultdict(list)
    for rect, minimum in rects:
        start, end = rect[axis], rect[axis] + rect[axis + 2]
        low = rect[across]
        starts[start].append((low, low + rect[across + 2]))
        ends[end].append((start, minimum[axis]))
    seams = {
        rect[axis] + rect[axis + 2]
        for rect, _ in rects
        if any(low < rect[across] + rect[across + 2] and high > rect[across]
               for low, high in starts.get(rect[axis] + rect[axis + 2] + 1, ()))
    }
    step = max(1, round(scale))
    pixels = {}
    group = []
    last = -math.inf
    for edge in sorted(starts.keys() | ends.keys()):
        group.append(edge)
        if edge in seams:
            continue
        # Center a chain of protected seams on its original scaled position.
        span = (len(group) - 1) * step
        origin = max(last, round(((group[0] + edge) * scale - span) / 2))
        for i, coord in enumerate(group):
            for start, minimum in ends.get(coord, ()):
                if start in pixels:
                    origin = max(origin, pixels[start] + minimum - i * step)
        for i, coord in enumerate(group):
            pixels[coord] = origin + i * step
        last = pixels[edge]
        group.clear()
    return pixels


class LayoutPreview:
    """Draw the preview and handle edits to its layout."""

    def _preview_theme(self):
        return get_app_theme(app_theme_name(getattr(self, "settings", None)))

    def _layout_geometry(self, **kwargs):
        return _editable_layout(self.settings, **kwargs)

    def _build_preview(self, parent):
        theme = self._preview_theme()
        toolbar = tk.Frame(parent, bg=theme.panel)
        toolbar.pack(fill="x", padx=15, pady=12)
        actions = tk.Frame(toolbar, bg=theme.panel)
        actions.pack(fill="x")
        tk.Label(actions, text="Edit Mode", bg=theme.panel, fg=theme.text,
                 font=(theme.title_font, 17, "bold")).pack(side="left", pady=(0, 4) if theme.name == "Modern" else 0)
        self._button(actions, "Reset placements", self._reset_bar_layout, compact=True).pack(side="right")
        layouts = self._button(actions, "Layouts", self._open_preview_layouts, compact=True)
        layouts.pack(side="right", padx=(0, 6))
        self._preview_layout_button = layouts
        self.preview_mode = tk.StringVar(value="Sample")
        mode = ttk.Combobox(actions, state="readonly", values=("Sample", "Live"), width=7,
                            textvariable=self.preview_mode, style="Vaal.TCombobox")
        mode.pack(side="right", padx=8)
        snap = self._check(toolbar, "Snap", "preview_snap")
        snap.pack_configure(side="right", fill="none")
        status_row, position_controls = self._build_preview_position(toolbar)

        def fit_toolbar(event):
            button_width = sum(widget.winfo_reqwidth() for widget in actions.winfo_children())
            # Layouts has a 6 px gap and the mode selector has 8 px on each side.
            action_width = button_width + 22 + snap.winfo_reqwidth()
            snap_row = actions if event.width >= action_width else status_row
            if snap.pack_info()["in"] != snap_row:
                snap.pack_forget()
                snap.pack(in_=snap_row, side="right")
            controls_width = position_controls.winfo_reqwidth() + 16
            controls_row = actions if event.width >= action_width + controls_width else toolbar
            if position_controls.pack_info()["in"] != controls_row:
                position_controls.pack_forget()
                if controls_row == actions:
                    position_controls.pack(in_=actions, side="right", padx=8)
                else:
                    position_controls.pack(before=status_row, anchor="w", pady=(4, 0))

        toolbar.bind("<Configure>", fit_toolbar)

        self.preview = tk.Canvas(parent, bg=theme.ink, bd=0, width=120, height=120, takefocus=True,
                                 highlightthickness=1, highlightbackground=theme.line, highlightcolor=theme.line)
        self._preview_alpha_layers = {}
        self._preview_layout_menu = LayoutMenu(self.root, self.preview, theme=theme)
        self.preview.bind("<ButtonPress-1>", self._preview_press)
        self.preview.bind("<Shift-ButtonPress-1>", lambda event: self._preview_press(event, extend=True))
        self.preview.bind("<Control-Shift-ButtonPress-1>", self._preview_select_module)
        self.preview.bind("<B1-Motion>", self._preview_drag)
        self.preview.bind("<ButtonRelease-1>", self._preview_release)
        self.preview.bind("<Motion>", self._preview_hover)
        self.preview.bind("<Leave>", lambda _event: self.preview.config(cursor=""))
        self.preview.bind("<Escape>", self._preview_escape)
        for key, (dx, dy) in {"Left": (-1, 0), "Right": (1, 0), "Up": (0, -1), "Down": (0, 1)}.items():
            self.preview.bind(f"<{key}>", lambda _event, dx=dx, dy=dy: self._nudge_bars(dx, dy))

        self.stats_panel = tk.Frame(parent, bg=theme.panel)
        self.stats_panel.pack(side="bottom", fill="x", padx=15, pady=(10, 13))
        self.stat_labels = {}
        self.stat_tiles = []
        self._stat_columns = None
        for name, title in BAR_LABELS.items():
            tile = tk.Frame(self.stats_panel, bg=theme.panel_2, highlightbackground=theme.line, highlightthickness=1)
            tile.pack_propagate(False)
            tile.config(height=48)
            tk.Frame(tile, bg=BAR_COLORS[name], height=2).pack(fill="x")
            self._label(tile, title, theme.muted, 8, True).pack(anchor="w", padx=7, pady=(3, 1))
            value = self._label(tile, "—", theme.text, 9, True)
            value.pack(anchor="w", padx=7)
            self.stat_labels[name] = value
            self.stat_tiles.append(tile)
        self.stats_panel.bind("<Configure>", self._arrange_stat_tiles)
        self._arrange_stat_tiles()

        perf_cfg = self.settings.get("perf_monitor", {})
        perf_unit = "pct" if perf_cfg.get("unit") == "pct" else "ms"
        self._perf_dock = tk.Frame(
            parent, bg=theme.panel_2, highlightbackground=theme.line, highlightthickness=1, padx=8, pady=6,
        )
        self._perf_graph = PerfGraphWidget(
            self._perf_dock, width=264, height=136, bg="#0b0a0e", border=theme.line, show_border=True,
            unit_mode=perf_unit,
        )
        self._perf_graph.pack(side="left")
        perf_side = tk.Frame(self._perf_dock, bg=theme.panel_2)
        perf_side.pack(side="left", fill="both", expand=True, padx=(10, 2))
        self._label(perf_side, "Performance", theme.accent_hi, 9, True, bg=theme.panel_2).pack(anchor="w")
        self._perf_engine_label = self._label(perf_side, "Engine: Idle", theme.text, 8, True, bg=theme.panel_2)
        self._perf_engine_label.pack(anchor="w", pady=(2, 0))
        self._perf_mode_label = self._label(
            perf_side,
            "System load (%)" if perf_unit == "pct" else "Frame equivalent (ms)",
            theme.muted, 8, bg=theme.panel_2,
        )
        self._perf_mode_label.pack(anchor="w", pady=(1, 6))
        perf_btns = tk.Frame(perf_side, bg=theme.panel_2)
        perf_btns.pack(anchor="w", fill="x")
        self._button(perf_btns, "Save session", self.save_session_log, compact=True).pack(side="left")
        self._button(perf_btns, "Reset", self._reset_perf_session, compact=True).pack(side="left", padx=(6, 0))
        self._perf_pct_var = tk.BooleanVar(value=(perf_unit == "pct"))
        self._perf_pct_chk = tk.Checkbutton(
            perf_side, text="Show in %", variable=self._perf_pct_var,
            command=self._on_perf_settings_changed,
            bg=theme.panel_2, fg=theme.text, disabledforeground=theme.muted,
            selectcolor=theme.panel, activebackground=theme.panel_2,
            activeforeground=theme.accent_hi, font=("Segoe UI", 8), bd=0,
            highlightthickness=0, cursor="hand2", anchor="w",
        )
        self._perf_pct_chk.pack(anchor="w", pady=(6, 0))

        self.preview.pack(fill="both", expand=True, padx=15)
        if perf_cfg.get("enabled", False):
            self._perf_dock.pack(side="bottom", fill="x", padx=15, pady=(6, 0), before=self.preview)

    def _build_preview_position(self, parent):
        theme = self._preview_theme()
        row = tk.Frame(parent, bg=theme.panel)
        row.pack(fill="x", pady=(4, 0))
        self._preview_position = None
        self._position_label = self._label(row, "Select one element", theme.muted, 9, anchor="w")
        self._position_label.pack(side="left", padx=(0, 8))
        self._label(row, f"{REFERENCE_SIZE[0]}×{REFERENCE_SIZE[1]}", theme.muted, 8).pack(side="right")
        controls = tk.Frame(parent, bg=theme.panel)
        controls.pack(before=row, anchor="w", pady=(4, 0))
        fields = []
        self._label(controls, "From screen center", theme.muted, 8).pack(side="left", padx=(0, 6))
        for axis in ("X", "Y"):
            self._label(controls, axis, theme.muted, 8).pack(side="left", padx=(0, 3))
            value = tk.StringVar()
            entry = tk.Entry(controls, width=6, font=("Segoe UI", 9), textvariable=value,
                             bg=theme.panel_2, fg=theme.text,
                             insertbackground=theme.text,
                             disabledbackground=theme.panel, disabledforeground=theme.muted,
                             relief="flat", state="disabled")
            entry.pack(side="left", padx=(0, 6))
            entry.bind("<Return>", self._apply_preview_position)
            entry.bind("<Escape>", self._preview_escape)
            fields.append((entry, value))
        self._position_fields = tuple(fields)
        self._position_apply = self._button(controls, "Apply", self._apply_preview_position, compact=True)
        self._position_apply.configure(state="disabled", padx=7)
        self._position_apply.pack(side="left")
        return row, controls

    @staticmethod
    def _preview_elements(layout):
        bars, rows, slots, icons, _ = layout
        skill_items = ({f"row:{row}": rect for row, rect in rows.items()}
                       if rows else {f"skill:{sid}": rect for sid, rect in slots.items()})
        return {**bars, **skill_items, **icons}

    def _preview_position_key(self, rects):
        selected = self._selected_effect_slots or self._selected_skill_elements or self._selected_bars
        return selected[0] if len(selected) == 1 and selected[0] in rects else None

    def _preview_position_label(self, key):
        if key is None:
            return "Select one element"
        if key in BAR_LABELS:
            return BAR_LABELS[key]
        if key in FLASK_LABELS:
            return FLASK_LABELS[key]
        if key.startswith("row:"):
            return f"Skill row {int(key[4:]) + 1}"
        if key.startswith("skill:"):
            sid = key[6:]
            slot = next((s for s in self.settings["skills"]["slots"] if s["id"] == sid), None)
            if slot is not None:
                tag = slot.get("key") or slot.get("name") or slot.get("detect_id") or sid
                return f"Skill {tag}"
            return "Skill"
        if key.startswith("exerted:"):
            skey = key[8:]
            name = next((n for k, n in active_warcry_skills(self.settings) if k == skey), skey.title())
            return f"{name} exerted bar"
        group, slot = ICON_SLOT_GROUPS[key]
        if group in CUSTOM_EFFECT_BARS:
            return f"{effect_bar_label(group, self.settings[group]['kind'])} · {slot}"
        return f"{group[:-1].title()} {slot}"

    def _sync_preview_position(self, layout):
        rects = self._preview_elements(layout)
        key = self._preview_position_key(rects)
        position = None
        if key is not None:
            rect = rects[key]
            ax, ay = centered_position_origin(rect, self._preview_screen())
            position = key, rect[0] - ax, rect[1] - ay
        if position != self._preview_position:
            self._preview_position = position
            state = "normal" if position else "disabled"
            self._position_label.configure(text=self._preview_position_label(key))
            for (entry, value), coordinate in zip(self._position_fields, position[1:] if position else ("", "")):
                value.set(str(coordinate))
                entry.configure(state=state)
            self._position_apply.configure(state=state)

    def _apply_preview_position(self, _event=None):
        layout = self._layout_geometry(hidden_bars=self._preview_hidden_bars)
        rects = self._preview_elements(layout)
        key = self._preview_position_key(rects)
        if key is None:
            return "break"
        try:
            x, y = (int(value.get().strip()) for _, value in self._position_fields)
        except ValueError:
            self.root.bell()
            return "break"
        rect = rects[key]
        move = self._preview_move_context(layout, (key,))
        ax, ay = centered_position_origin(rect, move["screen"])
        anchors = self._preview_move_anchors(move, ax + x - rect[0], ay + y - rect[1])
        if anchors:
            self.settings["layout_anchors"].update(anchors)
            self._appearance_changed()
        self._preview_position = None
        self._last_preview_sig = None
        self._refresh_preview()
        self.preview.focus_set()
        return "break"

    def _open_preview_layouts(self):
        button = self._preview_layout_button
        x = button.winfo_rootx() - self.root.winfo_rootx()
        y = button.winfo_rooty() - self.root.winfo_rooty() + button.winfo_height() + 3
        menu = self._preview_layout_menu
        menu.open(x, y, "Layouts", self._layout_entries(self.settings, self._apply_saved_layout, menu=menu))

    def _arrange_stat_tiles(self, event=None):
        columns = len(self.stat_tiles) if event and event.width >= 650 else 4
        if columns == self._stat_columns:
            return
        self._stat_columns = columns
        for col in range(len(self.stat_tiles)):
            self.stats_panel.columnconfigure(col, weight=int(col < columns), uniform="stat")
        for i, tile in enumerate(self.stat_tiles):
            row, col = divmod(i, columns)
            tile.grid(row=row, column=col, sticky="ew", padx=(0, 5 if col < columns - 1 else 0),
                      pady=(5 if row else 0, 0))

    def _reset_bar_layout(self):
        self.settings["layout_anchors"].clear()
        self.settings["bar_positions"].clear()
        for group in ICON_SLOT_KEYS:
            self.settings[group]["positions"].clear()
        for side in SIDE_ORDER:
            key = f"bar_order_{side}"
            self.settings[key] = DEFAULT_SETTINGS[key].copy()
        self._render_bar_controls()
        self._appearance_changed()
        self._cancel_preview_drag()

    def _preview_fit(self, width, height, hidden_bars):
        bars, rows, slots, icons, _ = self._layout_geometry(hidden_bars=hidden_bars)
        wings = divinity_wing_layout(self.settings, bars)
        rects = [*bars.values(), *rows.values(), *slots.values(), *icons.values(), *(rect for _, rect in wings)]
        # Leave room around the HUD as drop space.
        left = min([-420] + [rect[0] - 45 for rect in rects])
        right = max([420] + [rect[0] + rect[2] + 45 for rect in rects])
        top = min([-160] + [rect[1] - 65 for rect in rects])
        bottom = max([250] + [rect[1] + rect[3] + 65 for rect in rects])
        scale = min(width / (right - left), height / (bottom - top), 1.35)
        return round((width - (left + right) * scale) / 2), round((height - (top + bottom) * scale) / 2), scale

    @staticmethod
    def _scale_preview_rect(rect, scale, minimum=(1, 1), edge_pixels=None):
        x, y, w, h = rect
        xs, ys = edge_pixels if edge_pixels is not None else ({}, {})
        left, top = xs.get(x, round(x * scale)), ys.get(y, round(y * scale))
        right = xs.get(x + w, round((x + w) * scale))
        bottom = ys.get(y + h, round((y + h) * scale))
        return left, top, max(minimum[0], right - left), max(minimum[1], bottom - top)

    def _preview_icon_minimum(self, slot):
        if slot in FLASK_SLOT_KEYS.values():
            return (16, 6) if self.settings["flasks"].get("orientation") == "Horizontal" else (6, 16)
        if slot in CHARM_SLOT_KEYS.values():
            return 14, 14
        if slot.startswith("exerted:"):
            return 16, 4
        return 8, 8

    def _draw_preview_grid(self, width, height, ox, oy, scale):
        theme = self._preview_theme()
        canvas = self.preview
        shape = theme.reticle_shape
        if shape == "crosshair" and ImageTk is not None and width > 1 and height > 1:
            bg_key = (theme.name, width, height)
            if getattr(self, "_preview_bg_key", None) != bg_key:
                art = render_modern_canvas_backdrop(theme, width, height)
                self._preview_bg_photo = ImageTk.PhotoImage(art, master=canvas) if art is not None else None
                self._preview_bg_key = bg_key
            if getattr(self, "_preview_bg_photo", None) is not None:
                canvas.create_image(0, 0, anchor="nw", image=self._preview_bg_photo)
        step = 20 if scale < 0.6 else 10
        for i in range(math.floor(-ox / (scale * step)), math.ceil((width - ox) / (scale * step)) + 1):
            x = round(ox + i * step * scale)
            ink = theme.grid_axis if i == 0 else (theme.grid_major if i * step % 50 == 0 else theme.grid_minor)
            canvas.create_line(x, 0, x, height, fill=ink)
        for i in range(math.floor(-oy / (scale * step)), math.ceil((height - oy) / (scale * step)) + 1):
            y = round(oy + i * step * scale)
            ink = theme.grid_axis if i == 0 else (theme.grid_major if i * step % 50 == 0 else theme.grid_minor)
            canvas.create_line(0, y, width, y, fill=ink)

        cy = oy + 45 * scale
        rings = ((98, theme.reticle_outer), (86, theme.reticle_mid), (75, theme.reticle_inner))
        if shape == "crosshair":
            for radius, ink in rings:
                r = radius * scale
                canvas.create_oval(ox - r, cy - r, ox + r, cy + r, fill="", outline=ink, width=1)
            tick = 110 * scale
            canvas.create_line(ox - tick, cy, ox - 70 * scale, cy, fill=theme.reticle_mid)
            canvas.create_line(ox + 70 * scale, cy, ox + tick, cy, fill=theme.reticle_mid)
            canvas.create_line(ox, cy - tick, ox, cy - 70 * scale, fill=theme.reticle_mid)
            canvas.create_line(ox, cy + 70 * scale, ox, cy + tick, fill=theme.reticle_mid)
        elif shape == "halo":
            for radius, ink in rings:
                r = radius * scale
                canvas.create_oval(ox - r, cy - r, ox + r, cy + r, fill="", outline=ink, width=1)
            outer, inner = 108 * scale, 24 * scale
            star = (
                ox, cy - outer, ox + inner, cy - inner, ox + outer, cy, ox + inner, cy + inner,
                ox, cy + outer, ox - inner, cy + inner, ox - outer, cy, ox - inner, cy - inner,
            )
            canvas.create_polygon(*star, fill="", outline=theme.reticle_mid, width=1)
            diag = 74 * scale
            canvas.create_line(ox - diag, cy - diag, ox + diag, cy + diag, fill=theme.reticle_outer)
            canvas.create_line(ox - diag, cy + diag, ox + diag, cy - diag, fill=theme.reticle_outer)
        elif shape == "fissure":
            for radius, ink in rings:
                r = radius * scale
                c = r * 0.72
                pts = (
                    ox, cy - r, ox + c, cy - c * 0.65, ox + r, cy, ox + c, cy + c * 0.65,
                    ox, cy + r, ox - c, cy + c * 0.65, ox - r, cy, ox - c, cy - c * 0.65,
                )
                canvas.create_polygon(*pts, fill="", outline=ink, width=1)
            # Jagged subterranean Abyssal fissure veins radiating from center
            for ang_deg in (20, 115, 205, 300):
                ang = math.radians(ang_deg)
                x1, y1 = ox + math.cos(ang) * 44 * scale, cy + math.sin(ang) * 44 * scale
                x2, y2 = ox + math.cos(ang + 0.18) * 76 * scale, cy + math.sin(ang + 0.18) * 76 * scale
                x3, y3 = ox + math.cos(ang - 0.10) * 104 * scale, cy + math.sin(ang - 0.10) * 104 * scale
                canvas.create_line(ox, cy, x1, y1, x2, y2, x3, y3, fill=theme.reticle_mid, width=1)
        elif shape == "compass":
            for radius, ink in rings:
                r = radius * scale
                oct_pts = []
                for idx in range(8):
                    ang = math.radians(idx * 45 + 22.5)
                    oct_pts.extend((ox + r * math.cos(ang), cy + r * math.sin(ang)))
                canvas.create_polygon(*oct_pts, fill="", outline=ink, width=1)
            r = 86 * scale
            canvas.create_polygon(ox, cy - r, ox + r, cy, ox, cy + r, ox - r, cy,
                                  fill="", outline=theme.reticle_mid, width=1)
            # Verisium star-chart cardinal nodes
            for nx, ny in ((ox, cy - 102 * scale), (ox, cy + 102 * scale),
                           (ox - 102 * scale, cy), (ox + 102 * scale, cy)):
                canvas.create_oval(nx - 4, ny - 4, nx + 4, ny + 4, outline=theme.corner_accent, width=1)
        else:
            for radius, ink in rings:
                r = radius * scale
                canvas.create_polygon(ox, cy - r, ox + r, cy, ox, cy + r, ox - r, cy,
                                      fill="", outline=ink, width=1)
            # Stepped Vaal inner temple cross
            s = 32 * scale
            canvas.create_line(ox - s, cy, ox + s, cy, fill=theme.reticle_mid)
            canvas.create_line(ox, cy - s, ox, cy + s, fill=theme.reticle_mid)

        for x, dx in ((10, 1), (width - 11, -1)):
            for y, dy in ((10, 1), (height - 11, -1)):
                canvas.create_line(x + 22 * dx, y, x, y, x, y + 22 * dy, fill=theme.corner_accent, width=1)
                if shape == "halo":
                    canvas.create_line(x + 15 * dx, y + 5 * dy, x + 5 * dx, y + 5 * dy,
                                       x + 5 * dx, y + 15 * dy, fill=theme.reticle_mid)
                    canvas.create_polygon(x + 9 * dx, y + 7 * dy, x + 11 * dx, y + 9 * dy,
                                          x + 9 * dx, y + 11 * dy, x + 7 * dx, y + 9 * dy,
                                          fill=theme.corner_accent, outline="")
                elif shape == "compass":
                    canvas.create_line(x + 16 * dx, y + 6 * dy, x + 6 * dx, y + 6 * dy,
                                       x + 6 * dx, y + 16 * dy, fill=theme.reticle_mid)
                    canvas.create_oval(x + 4 * dx - 2, y + 4 * dy - 2, x + 4 * dx + 2, y + 4 * dy + 2,
                                       outline=theme.corner_accent, width=1)
                    canvas.create_line(x + 18 * dx, y + 3 * dy, x + 18 * dx, y - 1 * dy, fill=theme.corner_accent)
                    canvas.create_line(x + 3 * dx, y + 18 * dy, x - 1 * dx, y + 18 * dy, fill=theme.corner_accent)
                elif shape == "fissure":
                    canvas.create_line(x + 2 * dx, y + 2 * dy, x + 10 * dx, y + 7 * dy,
                                       x + 16 * dx, y + 14 * dy, fill=theme.corner_accent)
                    canvas.create_line(x + 10 * dx, y + 7 * dy, x + 18 * dx, y + 5 * dy, fill=theme.reticle_mid)
                    canvas.create_line(x + 7 * dx, y + 10 * dy, x + 5 * dx, y + 18 * dy, fill=theme.reticle_mid)
                elif shape == "crosshair":
                    canvas.create_line(x + 15 * dx, y + 4 * dy, x + 4 * dx, y + 4 * dy,
                                       x + 4 * dx, y + 15 * dy, fill=theme.reticle_mid)
                    canvas.create_rectangle(x + 6 * dx, y + 6 * dy, x + 8 * dx, y + 8 * dy,
                                            fill=theme.corner_accent, outline="")
                else:
                    # Stepped Vaal Mesoamerican corner fret
                    canvas.create_line(x + 14 * dx, y + 4 * dy, x + 14 * dx, y + 8 * dy,
                                       x + 8 * dx, y + 8 * dy, x + 8 * dx, y + 14 * dy,
                                       x + 4 * dx, y + 14 * dy, fill=theme.reticle_mid)

    def _preview_module_canvas(self, module, opacity):
        if opacity == 0:
            return None
        if opacity == 100:
            return self.preview
        layer = self._preview_alpha_layers[module] = PreviewOpacityLayer(self.preview, opacity)
        return layer

    def _draw_preview(self, width, height, hidden_bars):
        theme = self._preview_theme()
        canvas = self.preview
        drag = self._bar_drag
        fit_key = (width, height, hidden_bars)
        if drag is None and self._preview_fit_key != fit_key:
            self._preview_transform = self._preview_fit(width, height, hidden_bars)
            self._preview_fit_key = fit_key
        ox, oy, scale = self._preview_transform
        for layer in self._preview_alpha_layers.values():
            layer.destroy()
        self._preview_alpha_layers.clear()
        canvas.delete("all")
        self._draw_preview_grid(width, height, ox, oy, scale)
        alpha = self.settings["overlay_alpha"]
        canvases = self._preview_module_canvases = {}
        bar_canvas = canvases["bars"] = self._preview_module_canvas("bars", alpha["bars"])

        settings = self.settings
        anchors = {**settings["layout_anchors"], **drag["placement"]} if drag and drag["placement"] else None
        layout = self._layout_geometry(anchors=anchors, hidden_bars=hidden_bars)
        bars, rows, slots, icon_slots, _ = layout
        bar_minimum, skill_minimum = (1, 3), (8, 8)
        icon_minimums = {key: self._preview_icon_minimum(key) for key in icon_slots}
        rects = (
            *((rect, bar_minimum) for rect in bars.values()),
            *((rect, skill_minimum) for rect in slots.values()),
            *((rect, icon_minimums[key]) for key, rect in icon_slots.items()),
        )
        edge_pixels = tuple(_preview_axis_pixels(rects, scale, axis) for axis in (0, 1))

        def scale_rect(rect, minimum=(1, 1)):
            return self._scale_preview_rect(rect, scale, minimum, edge_pixels)

        wings = divinity_wing_layout(settings, bars)
        if bar_canvas is not None:
            _draw_divinity_wings(
                bar_canvas, ((kind, scale_rect(rect)) for kind, rect in wings), ox, oy
            )
        if drag and drag.get("guides"):
            gx, gy = drag["guides"]
            if gx is not None:
                x = ox + edge_pixels[0].get(gx.coordinate, round(gx.coordinate * scale))
                canvas.create_line(x, 0, x, height, fill=theme.accent)
            if gy is not None:
                y = oy + edge_pixels[1].get(gy.coordinate, round(gy.coordinate * scale))
                canvas.create_line(0, y, width, y, fill=theme.accent)
            targets = {guide.element for guide in (gx, gy) if guide is not None and guide.edge is not None}
            if targets:
                elements = self._preview_elements(layout)
                for name in targets & elements.keys():
                    minimum = icon_minimums.get(name, bar_minimum if name in bars else skill_minimum)
                    x, y, w, h = scale_rect(elements[name], minimum)
                    canvas.create_rectangle(ox + x - 3, oy + y - 3, ox + x + w + 3, oy + y + h + 3,
                                            outline=theme.accent, dash=(3, 3))
        self._preview_bars = {}
        self._preview_bar_views = {}
        self._preview_skills = {}
        for name, bar in bars.items():
            x, y, w, h = scale_rect(bar, bar_minimum)
            rect = x + ox, y + oy, w, h
            selected = not (self._selected_effect_slots or self._selected_skill_elements) and name in self._selected_bars
            border = theme.accent_hi if selected else "#000000"
            if bar_canvas is not None:
                self._preview_bar_views[name] = _create_resource_bar(
                    bar_canvas, name, rect, self.settings, scale, scale, border_color=border
                )
            elif selected:
                canvas.create_rectangle(x + ox, y + oy, x + ox + w, y + oy + h, outline=border, dash=(3, 3))
            self._preview_bars[name] = rect

        skill_canvas = canvases["skills"] = self._preview_module_canvas("skills", alpha["skills"])
        self._preview_skill_rows = {}
        if rows:
            for row, row_rect in rows.items():
                x, y, w, h = scale_rect(row_rect, skill_minimum)
                self._preview_skill_rows[f"row:{row}"] = x + ox, y + oy, w, h
        else:
            for sid, slot_rect in slots.items():
                x, y, w, h = scale_rect(slot_rect, skill_minimum)
                self._preview_skill_rows[f"skill:{sid}"] = x + ox, y + oy, w, h
        for key in self._selected_skill_elements:
            if rect := self._preview_skill_rows.get(key):
                x, y, w, h = rect
                canvas.create_rectangle(x - 2, y - 2, x + w + 1, y + h + 1, outline=theme.accent_hi)
        self._skill_slot_rects = {}
        for slot in self.settings["skills"]["slots"]:
            sid = slot["id"]
            if sid not in slots:
                continue
            x, y, w, h = scale_rect(slots[sid], skill_minimum)
            rect = x + ox, y + oy, w, h
            if skill_canvas is not None:
                info = self._create_skill_slot(skill_canvas, slot, rect)
                self._preview_skills[sid] = info
                if sid in (self._drag_source, self._drag_target):
                    skill_canvas.itemconfigure(info["outline_id"], outline=theme.accent_hi, width=2)
            self._skill_slot_rects[sid] = rect

        self._effect_slot_rects = {}
        for slot, slot_rect in icon_slots.items():
            x, y, w, h = scale_rect(slot_rect, icon_minimums[slot])
            self._effect_slot_rects[slot] = x + ox, y + oy, w, h
        self._preview_exerted = {}
        if skill_canvas is not None:
            for key, rect in self._effect_slot_rects.items():
                if key.startswith("exerted:"):
                    selected = key in self._selected_effect_slots or key in self._selected_skill_elements
                    border = theme.accent_hi if selected else "#000000"
                    self._preview_exerted[key] = self._create_exerted_bar(
                        skill_canvas, key[8:], rect, self.settings, scale, scale, preview=True, border_color=border
                    )
        self._preview_effects = {}
        for module in EFFECT_GROUPS:
            surface = canvases[module] = self._preview_module_canvas(module, alpha[module])
            if surface is not None:
                self._preview_effects[module] = {
                    slot: self._create_effect_slot(surface, rect, slot, preview=True)
                    for slot, rect in self._effect_slot_rects.items()
                    if slot in EFFECT_SLOT_GROUPS and self._effect_module(slot) == module
                }
        utility_canvas = canvases["utility"] = self._preview_module_canvas("utility", alpha["utility"])
        self._preview_charms, self._preview_flasks = [], []
        if utility_canvas is not None:
            charms = {key: self._effect_slot_rects[key] for key in CHARM_SLOT_KEYS.values() if key in icon_slots}
            flasks = {key: self._effect_slot_rects[key] for key in FLASK_SLOT_KEYS.values() if key in icon_slots}
            self._preview_charms = self._create_charm_slots(utility_canvas, charms, 0, 0, preview=True)
            self._preview_flasks = self._create_flask_bars(utility_canvas, flasks, 0, 0, scale, scale, preview=True)
        for surface in set(canvases.values()) - {None}:
            surface.tag_raise("cooldown_text")
            surface.tag_raise("exerted_number")
            surface.tag_raise("effect_timer")
        for slot in (*self._selected_effect_slots, *self._selected_skill_elements):
            if slot not in self._effect_slot_rects:
                continue
            if slot.startswith("exerted:"):
                module = "skills"
            elif slot in EFFECT_SLOT_GROUPS:
                module = self._effect_module(slot)
            else:
                module = "utility"
            if canvases[module] is None:
                x, y, w, h = self._effect_slot_rects[slot]
                canvas.create_rectangle(x, y, x + w, y + h, outline=theme.accent_hi, dash=(3, 3))
        self._sync_preview_position(layout)

    def _refresh_preview(self, effect_views=None, glow_phase=None):
        width, height = self.preview.winfo_width(), self.preview.winfo_height()
        if width < 2 or height < 2:
            return
        sample = self.preview_mode.get() == "Sample"
        values = self._sample_resource_values() if sample else self._values()
        if sample and self._settings_page == "Bars" and self.bar_preview_overflow.get():
            name = self._bar_editor_selection()[-1]
            _, maximum = values[name]
            values[name] = (maximum + max(1, maximum // 4), maximum)
        hidden_bars = () if sample else _hidden_live_bars(self.settings, values)
        self._preview_hidden_bars = hidden_bars
        drag = self._bar_drag
        drag_view = (drag["name"], drag["placement"], drag.get("guides")) if drag else None
        signature = (
            width, height, sample, hidden_bars,
            self._drag_source, self._drag_target, drag_view, self._selected_bars, self._selected_effect_slots,
            self._selected_skill_elements, self._ui_dirty_counter,
            tuple(self.settings["overlay_alpha"][module] for module in OVERLAY_ALPHA_MODULES),
        )
        if signature != self._last_preview_sig:
            self._last_preview_sig = signature
            self._draw_preview(width, height, hidden_bars)
        canvases = self._preview_module_canvases
        for name, info in self._preview_bar_views.items():
            _update_resource_bar(canvases["bars"], name, info, values, self.settings)
        for name, label in self.stat_labels.items():
            current, maximum = values[name]
            text = f"{current:,} / {maximum:,}" if current is not None and maximum is not None else "?"
            if label.cget("text") != text:
                label.configure(text=text)
        now = time.monotonic()
        exerted_by_skill, exerted_by_slot = (
            self._sample_exerted_counts() if sample else self._live_exerted_counts()
        )
        skill_canvas = canvases.get("skills")
        for slot in self.settings["skills"]["slots"]:
            sid = slot["id"]
            if sid in self._preview_skills and skill_canvas is not None:
                view = self._sample_cooldown(slot, now) if sample else self._slot_cd_view(slot, now)
                count = None if sample else self._slot_ammo_count(slot)
                slot_name = slot.get("name", "")
                show_num = is_warcry_skill(slot_name) and exerted_counter_config(self.settings, slot_name)["mode"] == "Number"
                ex_val = exerted_by_slot.get(sid) if show_num else None
                self._update_skill_slot(skill_canvas, self._preview_skills[sid], view, count,
                                        dimmed=not sample and self._glory_dimmed(sid),
                                        glow_style=self._skill_glow_style(slot), exerted=ex_val)
        if skill_canvas is not None:
            for key, info in getattr(self, "_preview_exerted", {}).items():
                self._update_exerted_bar(skill_canvas, info, exerted_by_skill.get(key[8:], 0))
        if sample or effect_views is None:
            effect_views = self._effect_views(sample=sample, include_examples=False)
        if glow_phase is None:
            glow_phase = effect_glow_frame(now)
        effects_active = False
        for module, slots in self._preview_effects.items():
            self._update_effect_slots(canvases[module], slots, effect_views)
            effects_active |= self._animate_canvas_effect_glows(canvases[module], slots, glow_phase)
        utility_canvas = canvases["utility"]
        self._update_charm_slots(utility_canvas, self._preview_charms, sample_charms() if sample else self._charm_views)
        self._update_flask_bars(utility_canvas, self._preview_flasks, sample_flasks() if sample else self._flask_views)
        bars_active = _animate_resource_glows(
            canvases["bars"], self._preview_bar_views, values, self.settings, glow_phase
        )
        if bars_active and (layer := self._preview_alpha_layers.get("bars")) is not None:
            for info in self._preview_bar_views.values():
                if info["glow_key"] is not None:
                    layer.invalidate_photo(info["glow_photo"])
        textures_active = _animate_resource_textures(canvases["bars"], self._preview_bar_views, now)
        for layer in self._preview_alpha_layers.values():
            layer.paint(width, height)
        return effects_active or bars_active or textures_active

    def _preview_hit(self, event, rects):
        for name, (x, y, w, h) in reversed(tuple(rects.items())):
            if x <= event.x < x + w and y <= event.y < y + h:
                return name
        return None

    def _preview_hover(self, event):
        item = (self._preview_hit(event, self._effect_slot_rects) or self._preview_hit(event, self._preview_skill_rows)
                or self._preview_hit(event, self._preview_bars))
        self.preview.config(cursor="fleur" if item else "")

    def _preview_select_module(self, event):
        key = (self._preview_hit(event, self._effect_slot_rects) or self._preview_hit(event, self._preview_skill_rows)
               or self._preview_hit(event, self._preview_bars))
        if key and (group := _layout_selection_group(key)):
            self.preview.focus_set()
            if group == "bars":
                current = () if self._selected_effect_slots or self._selected_skill_elements else self._selected_bars
                selected = _toggle_layout_selection(current, self._preview_bars, key)
                self._select_bars(selected)
            else:
                if group == "skills":
                    keys = (*self._preview_skill_rows, *self._effect_slot_rects)
                    self._selected_skill_elements = _toggle_layout_selection(self._selected_skill_elements, keys, key)
                    self._selected_effect_slots = ()
                else:
                    self._selected_effect_slots = _toggle_layout_selection(self._selected_effect_slots,
                                                                           self._effect_slot_rects, key)
                    self._selected_skill_elements = ()
                self._selected_bars = ()
                self._sync_bar_editor()
                self._refresh_preview()
        return "break"

    def _preview_press(self, event, extend=False):
        self.preview.focus_set()
        effect = self._preview_hit(event, self._effect_slot_rects)
        if extend:
            if effect:
                self._selected_skill_elements = ()
                selected = self._selected_effect_slots
                self._selected_effect_slots = (tuple(slot for slot in selected if slot != effect)
                                               if effect in selected else (*selected, effect))
                self._refresh_preview()
            elif name := self._preview_hit(event, self._preview_bars):
                selected = self._selected_bars
                if self._selected_effect_slots or self._selected_skill_elements:
                    self._select_bars((name,))
                elif name not in selected:
                    self._select_bars((*selected, name))
                elif len(selected) > 1:
                    self._select_bars(tuple(bar for bar in selected if bar != name))
            return
        if effect:
            if effect in self._selected_skill_elements:
                selected = self._selected_skill_elements
            else:
                self._selected_skill_elements = ()
                if effect not in self._selected_effect_slots:
                    self._selected_effect_slots = (effect,)
                selected = self._selected_effect_slots
            self._start_preview_drag(event, effect, selected)
            self._refresh_preview()
            return
        if event.state & CONTROL_MASK:
            self._drag_source = self._preview_hit(event, self._skill_slot_rects)
            if self._drag_source:
                self._selected_skill_elements = ()
                self._refresh_preview()
                return
        if row := self._preview_hit(event, self._preview_skill_rows):
            self._selected_effect_slots = ()
            if row not in self._selected_skill_elements:
                self._selected_skill_elements = (row,)
            self._start_preview_drag(event, row, self._selected_skill_elements)
            self._refresh_preview()
            return
        name = self._preview_hit(event, self._preview_bars)
        if name:
            if name not in self._selected_bars or self._selected_effect_slots or self._selected_skill_elements:
                self._select_bars((name,))
            self._start_preview_drag(event, name, self._selected_bars)

    def _start_preview_drag(self, event, name, selected):
        layout = self._layout_geometry(hidden_bars=self._preview_hidden_bars)
        drag = self._preview_move_context(layout, selected)
        if name not in drag["rects"]:
            return
        targets = snap_targets(drag["rects"], drag["selected"], self.settings["layout_anchors"], drag["parents"])
        self._bar_drag = {**drag, "name": name, "start": (event.x, event.y),
                          "placement": None, "targets": targets, "guides": (None, None)}

    def _prune_effect_selection(self):
        if self._selected_effect_slots:
            _, _, _, icons, _ = self._layout_geometry()
            self._selected_effect_slots = tuple(key for key in self._selected_effect_slots if key in icons)

    def _preview_screen(self):
        return -self.settings["center_x"], -self.settings["frame_y"], *REFERENCE_SIZE

    def _preview_move_context(self, layout, selected):
        rects = self._preview_elements(layout)
        screen = self._preview_screen()
        selected = tuple(key for key in selected if key in rects)
        return {"rects": rects, "parents": layout[4], "screen": screen, "selected": selected}

    def _preview_move_anchors(self, move, dx, dy):
        selected, rects, parents, screen = (move[key] for key in ("selected", "rects", "parents", "screen"))
        if not selected:
            return {}
        dx, dy = limit_group_delta((rects[key] for key in selected), screen, dx, dy)
        if not (dx or dy):
            return {}
        return _move_layout_group(selected, rects, self.settings["layout_anchors"], parents, screen, dx, dy)

    def _nudge_bars(self, dx, dy):
        if self._bar_drag or self._drag_source:
            return "break"
        layout = self._layout_geometry(hidden_bars=self._preview_hidden_bars)
        selected = self._selected_effect_slots or self._selected_skill_elements or self._selected_bars
        move = self._preview_move_context(layout, selected)
        if placements := self._preview_move_anchors(move, dx, dy):
            self.settings["layout_anchors"].update(placements)
            if placements.keys() & layout[0].keys():
                self._render_bar_controls()
            self._appearance_changed(refit_preview=False)
            self._refresh_preview()
        return "break"

    def _preview_drag(self, event):
        if self._drag_source:
            target = self._preview_hit(event, self._skill_slot_rects)
            self._drag_target = target if target != self._drag_source else None
            self._refresh_preview()
            return
        drag = self._bar_drag
        if not drag:
            return
        start_x, start_y = drag["start"]
        if drag["placement"] is None and max(abs(event.x - start_x), abs(event.y - start_y)) < 4:
            return

        scale = self._preview_transform[2]
        dx, dy = (event.x - start_x) / scale, (event.y - start_y) / scale
        snap = self.settings.get("preview_snap", True) and not (getattr(event, "state", 0) & CONTROL_MASK)
        name = drag["name"]
        rects, selected, screen = (drag[key] for key in ("rects", "selected", "screen"))
        (dx, dy), guides = snap_drag(rects[name], (rects[key] for key in selected), drag["targets"], screen,
                                     dx, dy, grid=LAYOUT_GRID if snap else 1, snap=snap,
                                     previous_guides=drag["guides"])
        placement = _move_layout_group(selected, rects, self.settings["layout_anchors"], drag["parents"],
                                       screen, dx, dy, snap_key=name, guides=guides)
        drag.update(placement=placement, guides=guides)
        self._refresh_preview()

    def _preview_release(self, event):
        self._preview_drag(event)
        if self._drag_source and self._drag_target:
            self._swap_skill_slots(self._drag_source, self._drag_target)
        if self._bar_drag and self._bar_drag["placement"]:
            name, placement = self._bar_drag["name"], self._bar_drag["placement"]
            self.settings["layout_anchors"].update(placement)
            if name in BAR_LABELS:
                self._render_bar_controls()
            self._appearance_changed(refit_preview=False)
        elif self._bar_drag and (slot := self._bar_drag["name"]) in EFFECT_SLOT_GROUPS:
            if self._preview_hit(event, self._effect_slot_rects) == slot:
                group, position = EFFECT_SLOT_GROUPS[slot]
                info = self._preview_effects.get(group, {}).get(slot)
                name = info["view"].name if info else ""
                if not name:
                    name = next((name for name, rule in self.settings[group]["rules"].items()
                                 if rule.get("display") == position), "")
                if name:
                    self._open_effect_rule(group, name)
        self._cancel_preview_drag()

    def _cancel_preview_drag(self, _event=None):
        self._drag_source = self._drag_target = None
        self._bar_drag = None
        self._last_preview_sig = None
        self._refresh_preview()

    def _preview_escape(self, _event=None):
        if self._preview_layout_menu.dismiss():
            return "break"
        if self._selected_effect_slots:
            self._selected_effect_slots = self._selected_effect_slots[:-1]
            if not self._selected_effect_slots:
                self._selected_bars = ()
        elif self._selected_skill_elements:
            self._selected_skill_elements = self._selected_skill_elements[:-1]
            if not self._selected_skill_elements:
                self._selected_bars = ()
        else:
            self._selected_bars = self._selected_bars[:-1]
        self._sync_bar_editor()
        self._cancel_preview_drag()
        self.preview.focus_set()
        return "break"


    def _swap_skill_slots(self, id_a, id_b):
        slots = self.settings["skills"]["slots"]
        idx_a = next((i for i, s in enumerate(slots) if s["id"] == id_a), None)
        idx_b = next((i for i, s in enumerate(slots) if s["id"] == id_b), None)
        if idx_a is None or idx_b is None: return
        a, b = slots[idx_a], slots[idx_b]
        for field in SKILL_BINDING_FIELDS:
            default = False if field == "dynamic_cd" else ""
            a_val = a.get(field, default)
            b_val = b.get(field, default)
            a[field] = b_val
            b[field] = a_val
        a_custom, b_custom = bool(a.get("key_custom", False)), bool(b.get("key_custom", False))
        if b_custom:
            a["key_custom"] = True
        else:
            a.pop("key_custom", None)
        if a_custom:
            b["key_custom"] = True
        else:
            b.pop("key_custom", None)
        self._sync_skill_controls()
        self._ui_dirty_counter += 1
        self._layout_version += 1
        self._schedule_save()

    def _sync_skill_controls(self):
        self._syncing_skill_controls = True
        try:
            key_vars = getattr(self, "_skill_key_vars", {})
            for slot in self.settings["skills"]["slots"]:
                sid = slot["id"]
                if sid in key_vars:
                    if key_vars[sid].get() != slot["key"]:
                        key_vars[sid].set(slot["key"])
                elif sid in self._skill_key_labels:
                    self._skill_key_labels[sid].configure(text=slot["key"])
                name_var = self._skill_name_vars.get(sid)
                if name_var is not None and name_var.get() != slot["name"]:
                    icon = slot["icon"]
                    name_var.set(slot["name"])
                    slot["icon"] = icon
                cd_var = self._skill_cd_vars.get(sid)
                if cd_var is not None:
                    cooldown = str(slot["cooldown"]) if slot["cooldown"] else ""
                    if cd_var.get() != cooldown:
                        cd_var.set(cooldown)
        finally:
            self._syncing_skill_controls = False
        refresh_rows = getattr(self, "_render_skill_assignment_rows", None)
        if refresh_rows is not None:
            refresh_rows()
        refresh_exerted = getattr(self, "_render_exerted_counter_controls", None)
        if refresh_exerted is not None:
            refresh_exerted()
