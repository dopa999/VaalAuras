"""Canvas rendering for resources, skills, charms, and status effects."""

import ctypes
import math
import sys
import time
import tkinter as tk
from collections import OrderedDict
from functools import lru_cache
from itertools import groupby
from tkinter import font as tkfont
from typing import NamedTuple

from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageOps

from va_assets import open_asset_image
from va_capture_backend import _open_mss, make_click_through, set_foreground_window
from va_charms import CHARM_ART_SIZE, sample_charms
from va_config import (
    DEFAULT_BADGE_OPACITY,
    DEFAULT_EXERTED_COLOR,
    DEFAULT_KEY_TEXT,
    DEFAULT_OVERFLOW_TEXTURE,
    DEFAULT_POLL_DELAY,
    BAR_LABELS,
    BAR_TEXT_ANCHORS,
    CD_GLOW_FRAMES,
    CD_GLOW_FRAME_SECONDS,
    CD_GLOW_SECONDS,
    CD_SWIPE_ALPHA,
    CD_SWIPE_STEPS,
    CHARM_SLOT_KEYS,
    EFFECT_GLOW_COLORS,
    effect_bars,
    CUSTOM_EFFECT_BARS,
    EFFECT_SLOT_GROUPS,
    EFFECT_SLOT_KEYS,
    FLASK_SLOT_KEYS,
    KEY_TEXT_RANGES,
    OVERLAY_ALPHA_MODULES,
    OVERLAY_GRAPHICS,
    OVERLAY_THEME_MODULES,
    OVERFLOW_COLORS,
    FILL_TEXTURES,
    REFERENCE_SIZE,
    RESOURCE_BORDER_GLOW_KEYS,
    RESOURCE_ORNAMENT_BARS,
    SAMPLE_VALUES,
    TIMER_TEXT_RANGES,
    active_warcry_skills,
    exerted_bar_configs,
    exerted_counter_config,
    is_warcry_skill,
    overlay_theme,
    skill_name_key,
)
from va_debuff_rules import DEBUFF_SLOTS, place_debuffs
from va_debuff_tracking import CAPTURED_ICON_SIZE, TrackedDebuff
from va_effect_glow import (
    DEFAULT_GLOW_STYLE, EFFECT_GLOW_FPS, configured_glow_style, effect_glow_image, ready_glow_image,
    resource_glow_image,
)
from va_flasks import sample_flasks
from va_hud_layout import _editable_layout, _hidden_live_bars, _ordered_visible, divinity_wing_layout
from va_overflow import OVERFLOW_FLOW_FRAMES, resource_texture_image
from va_linux import configure_linux_overlay, set_linux_overlay_shape
from va_overlay_style import overlay_frame, resource_ornament_width, slot_recess
from va_skills import _GLORY_SKILLS, _skill_name_key
from va_theme import GOLD_HI, KEY, build_ornament_rail, get_app_theme


try:
    from PIL import ImageTk
except ImportError:
    ImageTk = None


_OVERLAY_FRAME_CACHE_MAX = 64
_EFFECT_BADGE_CACHE_MAX = 64
_EFFECT_GLOW_CACHE_MAX = 168
_SWIPE_CACHE_MAX = CD_SWIPE_STEPS * 4
_ICON_CACHE_MAX = 256
_GLOW_CACHE_MAX = CD_GLOW_FRAMES * 4
_CD_FONT_CACHE_MAX = 64


def _tk_master(widget):
    return widget if isinstance(widget, tk.Misc) else None


def _lru_get(cache, key):
    value = cache.get(key)
    if value is not None:
        if isinstance(cache, OrderedDict):
            cache.move_to_end(key)
        else:
            del cache[key]
            cache[key] = value
    return value


def _lru_put(cache, key, value, maxsize):
    if key in cache:
        if isinstance(cache, OrderedDict):
            cache[key] = value
            cache.move_to_end(key)
        else:
            del cache[key]
            cache[key] = value
    else:
        cache[key] = value
        while len(cache) > maxsize:
            if isinstance(cache, OrderedDict):
                cache.popitem(last=False)
            else:
                del cache[next(iter(cache))]
    return value


def _bar_points(x, y, w, h, radius):
    if radius <= 0:
        return (x, y, x + w, y, x + w, y + h, x, y + h)
    r = min(radius, w / 2, h / 2)
    return (
        x + r, y, x + w - r, y, x + w, y, x + w, y + r,
        x + w, y + h - r, x + w, y + h, x + w - r, y + h, x + r, y + h,
        x, y + h, x, y + h - r, x, y + r, x, y,
    )


@lru_cache(maxsize=128)
def _bar_glyph_bounds(family, size):
    """Get the visible height of each bar glyph relative to the Windows font baseline."""
    if sys.platform != "win32":
        return {}

    class GlyphMetrics(ctypes.Structure):
        _fields_ = [
            ("width", ctypes.c_uint), ("height", ctypes.c_uint),
            ("origin_x", ctypes.c_long), ("origin_y", ctypes.c_long),
            ("advance_x", ctypes.c_short), ("advance_y", ctypes.c_short),
        ]

    gdi = ctypes.windll.gdi32
    gdi.CreateCompatibleDC.restype = gdi.CreateFontW.restype = gdi.SelectObject.restype = ctypes.c_void_p
    dc = ctypes.c_void_p(gdi.CreateCompatibleDC(None))
    if not dc:
        return {}
    font = ctypes.c_void_p(gdi.CreateFontW(
        -size, 0, 0, 0, 700, 0, 0, 0, 1, 0, 0, 0, 0, ctypes.c_wchar_p(family)
    ))
    original = ctypes.c_void_p(gdi.SelectObject(dc, font)) if font else None
    bounds = {}
    try:
        if original:
            # MAT2 uses 16.16 fixed-point values. This is the identity transform.
            identity = (ctypes.c_uint32 * 4)(1 << 16, 0, 0, 1 << 16)
            glyph = GlyphMetrics()
            characters = set("0123456789,./%() —" + "".join(BAR_LABELS.values()))
            for char in characters:
                result = gdi.GetGlyphOutlineW(dc, ord(char), 0, ctypes.byref(glyph), 0, None, ctypes.byref(identity))
                if result != -1 and glyph.height:
                    bounds[char] = (glyph.origin_y - glyph.height, glyph.origin_y)
    finally:
        if original:
            gdi.SelectObject(dc, original)
        if font:
            gdi.DeleteObject(font)
        gdi.DeleteDC(dc)
    return bounds


def _overlay_skin_theme(rect, theme, *, include_modern=False):
    themes = OVERLAY_GRAPHICS if include_modern else tuple(t for t in OVERLAY_GRAPHICS if t != "Modern")
    if theme in themes and ImageTk is not None and min(rect[2:]) >= 4:
        return theme
    return None


def _overlay_skin(canvas, rect, theme, kind, *, visible=True, radius=0, selection=None, tags=()):
    theme = _overlay_skin_theme(rect, theme, include_modern=kind == "seal")
    if theme is None:
        return None
    x, y, w, h = rect
    photo = _overlay_frame_photo(canvas, (w, h, theme, kind, radius, selection))
    if photo is None:
        return None
    item = canvas.create_image(x, y, anchor="nw", image=photo, state="normal" if visible else "hidden", tags=tags)
    return item, photo


def _overlay_frame_photo(canvas, key):
    if not hasattr(canvas, "_overlay_frame_photos"):
        canvas._overlay_frame_photos = OrderedDict()
    cache = canvas._overlay_frame_photos
    photo = _lru_get(cache, key)
    if photo is None:
        frame = overlay_frame(*key)
        if frame is None:
            return None
        photo = ImageTk.PhotoImage(frame, master=_tk_master(canvas))
        _lru_put(cache, key, photo, _OVERLAY_FRAME_CACHE_MAX)
    return photo


def _draw_divinity_wings(canvas, wings, offset_x=0, offset_y=0):
    canvas._resource_wing_images = [
        _overlay_skin(canvas, (x + offset_x, y + offset_y, w, h), "Divinity", kind, tags="resource_wing")
        for kind, (x, y, w, h) in wings
    ]


def _bar_texture(canvas, rect, *, animated, orb=None):
    x, y, width, height = rect
    if ImageTk is None or min(width, height) <= 0:
        return None
    return {"item": canvas.create_image(x, y, anchor="nw", state="hidden"),
            "animated": animated, "orb": orb, "fill": None, "key": None, "photo": None}


def _create_resource_bar(canvas, name, rect, settings, sx, sy, border_color="#000000", *,
                         available_themes=OVERLAY_GRAPHICS):
    x, y, w, h = rect
    colors = settings["colors"]
    style = settings["bar_styles"][name]
    radius = max(2, round(5 * min(sx, sy))) if style["border"] == "Rounded" else 0
    theme = _overlay_skin_theme(rect, overlay_theme(settings, "bars", available=available_themes))
    if theme is None:
        # The Modern outline is part of its Canvas geometry.
        canvas.create_polygon(*_bar_points(x, y, w, h, radius), smooth=bool(radius), fill=border_color, outline="")
    fill_radius = max(0, radius - 1)
    if w > 2:
        canvas.create_polygon(*_bar_points(x + 1, y + 1, w - 2, h - 2, fill_radius), smooth=bool(fill_radius),
                              fill=colors["bg"], outline="")
    endcaps = name in RESOURCE_ORNAMENT_BARS
    ornament = resource_ornament_width(w, h) if theme and endcaps else 0
    inset = max(1, ornament)
    fill_rect = x + inset, y + 1, w - 2 * inset, h - 2
    fill_x, fill_y, _, fill_h = fill_rect
    fill_id = canvas.create_polygon(*_bar_points(fill_x, fill_y, 2, fill_h, fill_radius),
                                    smooth=bool(fill_radius), outline="", state="hidden")
    fill_texture = None
    material = style.get("fill_texture")
    if material in FILL_TEXTURES[1:]:
        fill_texture = _bar_texture(canvas, fill_rect, animated=True, orb=material)
    overflow_id = None
    texture = None
    if name in OVERFLOW_COLORS:
        overflow_id = canvas.create_polygon(*_bar_points(fill_x, fill_y, 2, fill_h, fill_radius),
                                            smooth=bool(fill_radius), outline="", state="hidden")
        texture_style = style.get("overflow_texture", DEFAULT_OVERFLOW_TEXTURE)
        if texture_style != "Solid":
            texture = _bar_texture(canvas, fill_rect, animated=texture_style == "Flowing")
    selection = border_color if border_color != "#000000" else None
    skin = _overlay_skin(canvas, rect, theme, "resource" if endcaps else "resource_border",
                         radius=radius, selection=selection)
    glow_item = (canvas.create_image(x, y, anchor="nw", state="hidden")
                 if name in RESOURCE_ORNAMENT_BARS and ImageTk is not None else None)
    shadow_id = text_id = None
    label_fit = None
    glyph_bounds = {}
    baseline_offset = 0
    if settings["show_text"]:
        anchor = BAR_TEXT_ANCHORS[style["text_alignment"]]
        size = round(style["size"] * sy) if style["size"] else round(h * 0.61)
        font = (style["font"], -max(6, size), "bold")
        family = canvas.tk.call("font", "actual", font, "-family")
        glyph_bounds = _bar_glyph_bounds(family, -font[1])
        if glyph_bounds:
            ascent = canvas.tk.getint(canvas.tk.call("font", "metrics", font, "-ascent"))
            linespace = canvas.tk.getint(canvas.tk.call("font", "metrics", font, "-linespace"))
            baseline_offset = ascent - linespace // 2
        pad = min(w // 4, max(2, round(8 * sx), ornament + 3 if ornament else 0))
        tx = {"w": x + pad, "e": x + w - pad, "center": x + w / 2}[anchor]
        ty = y + h / 2
        if skin:
            width = w - 2 * pad if anchor == "center" else w - pad - ornament - 3
            label_fit = font, family, max(1, width)
        shadow_id = canvas.create_text(tx + 1, ty + 1, fill="#08070a", font=font, anchor=anchor)
        text_id = canvas.create_text(tx, ty, fill="#ffecd1" if skin else "#ffffff", font=font, anchor=anchor)
    return {
        "rect": rect, "fill_rect": fill_rect, "radius": fill_radius, "fill_id": fill_id, "overflow_id": overflow_id,
        "shadow_id": shadow_id, "text_id": text_id, "overflow_texture": texture, "fill_texture": fill_texture,
        "glyph_bounds": glyph_bounds, "baseline_offset": baseline_offset, "label_fit": label_fit,
        "label_font": label_fit[0] if label_fit else None,
        "last_state": None, "last_label": None, "skin": skin,
        "glow_item": glow_item, "glow_radius": radius, "glow_photo": None, "glow_key": None,
    }


def _resource_overflow_color(settings, name):
    return settings["bar_styles"][name].get("overflow_color", OVERFLOW_COLORS[name])


def _update_resource_bar(canvas, name, info, values, settings):
    current, maximum = values.get(name, (None, None))
    valid = current is not None and maximum is not None
    ratio = max(0.0, current / maximum) if valid and maximum and maximum > 0 else 0.0
    frac = min(1.0, ratio)
    _, y, _, h = info["rect"]
    fill_x, fill_y, fill_w, fill_h = info["fill_rect"]
    filled = int(fill_w * frac)
    overflow_width = 0
    if name in OVERFLOW_COLORS and ratio > 1:
        # A single fill maps the first 50% above maximum to the bar's width.
        overflow_width = fill_w * min(maximum, 2 * (current - maximum)) // maximum
    colors = settings["colors"]
    color_key = name
    if valid and maximum > 0:
        if name == "life" and settings.get("show_low_life_color", True) and frac < settings["low_life"]:
            color_key = "life_low"
        elif name == "mana" and settings.get("show_low_mana_color", True) and frac <= settings["low_mana"]:
            color_key = "mana_low"
        elif (name in ("rage", "darkness") and settings.get(f"show_full_{name}_color", True)
              and current >= maximum):
            color_key = f"{name}_full"
    base_color = colors[color_key]
    overflow_color = _resource_overflow_color(settings, name) if overflow_width else ""
    state = (filled, base_color, overflow_width, overflow_color)
    if state != info["last_state"]:
        info["last_state"] = state
        if filled > 0:
            points = _bar_points(fill_x, fill_y, filled, fill_h, info["radius"])
            canvas.coords(info["fill_id"], *points)
            canvas.itemconfigure(info["fill_id"], fill=base_color, state="normal")
        else:
            canvas.itemconfigure(info["fill_id"], state="hidden")
        if (texture := info.get("fill_texture")) is not None:
            texture["fill"] = (0, filled, base_color) if filled and overflow_width < fill_w else None
        overflow_offset = 0 if name == "mana" else fill_w - overflow_width
        if (overflow_id := info.get("overflow_id")) is not None:
            if overflow_width > 0:
                points = _bar_points(fill_x + overflow_offset, fill_y, overflow_width, fill_h, info["radius"])
                canvas.coords(overflow_id, *points)
                canvas.itemconfigure(overflow_id, fill=overflow_color, state="normal")
            else:
                canvas.itemconfigure(overflow_id, state="hidden")
        if (texture := info.get("overflow_texture")) is not None:
            texture["fill"] = (overflow_offset, overflow_width, overflow_color) if overflow_width else None
    if info["text_id"] is not None:
        if valid:
            text_format = settings["bar_styles"][name]["text_format"]
            numbers = f"{current:,} / {maximum:,}"
            percentage = f"{ratio:.0%}" if maximum else "—"
            if text_format == "Percentage":
                label = percentage
            elif text_format == "Both":
                label = f"{numbers} ({percentage})"
            else:
                label = numbers
        else:
            label = f"{BAR_LABELS[name]}   —"
        if label != info["last_label"]:
            info["last_label"] = label
            if info["label_fit"]:
                font, family, width = info["label_fit"]
                measured = canvas.tk.getint(canvas.tk.call("font", "measure", font, label))
                if measured > width:
                    px = max(5, -font[1] * width // measured)
                    font = (font[0], -px, font[2])
                    while px > 5 and canvas.tk.getint(canvas.tk.call("font", "measure", font, label)) > width:
                        px -= 1
                        font = (font[0], -px, font[2])
                if font != info["label_font"]:
                    for item in (info["shadow_id"], info["text_id"]):
                        canvas.itemconfigure(item, font=font)
                    info["label_font"] = font
                    info["glyph_bounds"] = _bar_glyph_bounds(family, -font[1])
                    ascent = canvas.tk.getint(canvas.tk.call("font", "metrics", font, "-ascent"))
                    linespace = canvas.tk.getint(canvas.tk.call("font", "metrics", font, "-linespace"))
                    info["baseline_offset"] = ascent - linespace // 2
            canvas.itemconfigure(info["shadow_id"], text=label)
            canvas.itemconfigure(info["text_id"], text=label)
            glyph_bounds = info["glyph_bounds"]
            bounds = [bound for bound in map(glyph_bounds.get, label) if bound is not None]
            if bounds:
                lowest = min(bottom for bottom, _ in bounds)
                highest = max(top for _, top in bounds)
                ty = round(y + h / 2 + (lowest + highest) / 2 - info["baseline_offset"])
                tx, _ = canvas.coords(info["text_id"])
                canvas.coords(info["text_id"], tx, ty)
                canvas.coords(info["shadow_id"], tx + 1, ty + 1)
    info["last_value"] = current, maximum


def _animate_resource_glows(canvas, bars, values, settings, phase):
    active = False
    for name in RESOURCE_ORNAMENT_BARS:
        info = bars.get(name)
        if info is None or info["glow_item"] is None:
            continue
        setting = f"{name}_low_glow"
        current, maximum = values.get(name, (None, None))
        low = (settings.get(setting) and current is not None and maximum is not None and maximum > 0
               and current / maximum <= settings[f"low_{name}"])
        key = (settings["colors"][setting], phase) if low else None
        active |= key is not None
        previous = info["glow_key"]
        if key == previous:
            continue
        info["glow_key"] = key
        if key is None:
            canvas.itemconfigure(info["glow_item"], state="hidden")
            continue
        _, _, width, height = info["rect"]
        image = resource_glow_image(width, height, info["glow_radius"], ImageColor.getrgb(key[0]), phase,
                                    framed=bool(info["skin"]))
        if info["glow_photo"] is None:
            info["glow_photo"] = ImageTk.PhotoImage(image, master=canvas)
            canvas.itemconfigure(info["glow_item"], image=info["glow_photo"])
        else:
            info["glow_photo"].paste(image)
        if previous is None:
            canvas.itemconfigure(info["glow_item"], state="normal")
    return active


def _animate_bar_texture(canvas, info, texture, frame):
    if texture is None:
        return False
    fill = texture["fill"]
    animated = fill is not None and texture["animated"]
    key = (fill, frame if animated else None) if fill is not None else None
    previous = texture["key"]
    if key != previous:
        texture["key"] = key
        if key is None:
            canvas.itemconfigure(texture["item"], state="hidden")
            return False
        width, height = info["fill_rect"][2:]
        image = resource_texture_image(width, height, info["radius"], *fill, frame=key[1], orb=texture["orb"])
        photo = texture["photo"]
        if photo is None:
            texture["photo"] = ImageTk.PhotoImage(image, master=canvas)
            canvas.itemconfigure(texture["item"], image=texture["photo"])
        else:
            photo.paste(image)
            if hasattr(canvas, "invalidate_photo"):
                canvas.invalidate_photo(photo)
        if previous is None:
            canvas.itemconfigure(texture["item"], state="normal")
    return animated


def _animate_resource_textures(canvas, bars, now):
    active = False
    frame = int(now * EFFECT_GLOW_FPS) % OVERFLOW_FLOW_FRAMES
    for name, info in bars.items():
        active |= _animate_bar_texture(canvas, info, info.get("fill_texture"), frame)
        flow_frame = -frame % OVERFLOW_FLOW_FRAMES if name == "mana" else frame
        active |= _animate_bar_texture(canvas, info, info.get("overflow_texture"), flow_frame)
    return active


class _EffectSlotView(NamedTuple):
    artwork: str | bytes = ""
    swipe: int = 0
    timer: str = ""
    percent: str = ""
    glow: str = ""
    glow_style: str = DEFAULT_GLOW_STYLE
    name: str = ""
    automatic: bool = False


def _format_skill_cooldown(remaining, settings):
    if not settings["show_cd_text"]:
        return ""
    if remaining >= 60:
        return f"{math.ceil(remaining / 60)}m"
    if settings["cd_whole_seconds"]:
        return str(max(1, int(remaining)))
    if remaining >= 10:
        return str(math.ceil(remaining))
    return f"{max(0.1, remaining):.1f}"


def _glory_state_parts(state):
    """Unpack a Glory slot state into (dimmed, percent), accepting legacy bool values."""
    if isinstance(state, tuple):
        return state
    if isinstance(state, bool):
        return state, None
    return None, None


def _overlay_layer_plan(settings):
    """Use one surface for each run of equally opaque, visible modules."""
    alpha = settings.get("overlay_alpha", {})
    visible = (module for module in OVERLAY_ALPHA_MODULES if alpha.get(module, 100) > 0)
    return tuple((opacity, tuple(modules)) for opacity, modules in groupby(
        visible, key=lambda module: alpha.get(module, 100)
    )) or ((100, ()),)


class OverlayRenderer:
    """Draw and update the live overlay and shared HUD elements."""

    def _glory_dimmed(self, slot_id):
        glory = getattr(self, "_skill_glory", None)
        if not glory:
            return False
        return _glory_state_parts(glory.get(slot_id))[0] is True

    def _slot_cd_view(self, slot, now):
        total = float(slot.get("cooldown", 0.0) or 0.0) * getattr(self, "_skill_cooldown_multiplier", 1.0)
        glory_skill = _skill_name_key(slot.get("name", "")) in _GLORY_SKILLS
        if total <= 0 and not (glory_skill or slot.get("dynamic_cd", False)):
            return None
        state = self._skill_cooldown_states.get(slot["id"])
        glow = 0
        if state is not None:
            # Compare at the deadline to avoid rounding the glow's start past this frame.
            if now < state.glow_until <= now + CD_GLOW_SECONDS and self._early_glow_enabled(slot):
                elapsed = max(0.0, now - (state.glow_until - CD_GLOW_SECONDS))
                glow = min(CD_GLOW_FRAMES, 1 + int(elapsed / CD_GLOW_FRAME_SECONDS))
        if glory_skill:
            glory_map = getattr(self, "_skill_glory", None) or {}
            _, percent = _glory_state_parts(glory_map.get(slot["id"]))
            text = (f"{percent}%" if percent is not None and self.settings["skills"].get("show_cd_text", True)
                    else "")
            if percent != 100:
                glow = 0
            if glow or text:
                return 0, text, glow
            return None
        if state is None:
            return None

        rem = state.timer_end - now
        step = 0
        if state.swipe_duration > 0:
            if rem > 0:
                # Leave a 15-degree opening so the first frame shows a swipe even on small icons.
                progress = min(1.0, rem / state.swipe_duration)
                step = math.ceil(progress * (CD_SWIPE_STEPS - 4))
        else:
            if state.fraction > 0 and now < state.swipe_until:
                step = min(CD_SWIPE_STEPS, math.ceil(state.swipe_fraction_at(now) * CD_SWIPE_STEPS))
            if slot.get("dynamic_cd", False):
                rem = state.dynamic_timer.remaining_at(now) if state.dynamic_timer is not None else 0.0
            elif total > 1.0:
                rem -= 0.1
        text = _format_skill_cooldown(rem, self.settings["skills"]) if rem > 0 else ""
        return (step, text, glow) if step or text or glow else None

    def _cd_anim_sig(self):
        """Changes whenever a cooldown swipe, timer or glow changes."""
        now = time.monotonic()
        return tuple((slot["id"], *view) for slot in self.settings["skills"]["slots"]
                     if slot.get("enabled", True)
                     and (view := self._slot_cd_view(slot, now)) is not None)

    def _sample_glow_frame(self, now):
        elapsed = (now - self._sample_glow_start) % (CD_GLOW_SECONDS + 0.65)
        return min(CD_GLOW_FRAMES, 1 + int(elapsed / CD_GLOW_FRAME_SECONDS)) if elapsed < CD_GLOW_SECONDS else 0

    def _skill_glow_style(self, slot):
        enabled = slot.get("show_early_glow", self.settings["skills"].get("show_early_glow", False))
        return configured_glow_style(slot, enabled)

    def _early_glow_enabled(self, slot):
        return self._skill_glow_style(slot) != "Off"

    def _sample_glow_slot(self):
        slots = self.settings["skills"]["slots"]
        selected = getattr(self, "_sample_glow_slot_id", None)
        if any(slot["id"] == selected and slot.get("enabled", True)
               and self._early_glow_enabled(slot) for slot in slots):
            return selected
        eligible = [slot["id"] for slot in slots
                    if slot.get("enabled", True) and self._early_glow_enabled(slot)
                    and (slot.get("cooldown", 0) > 0
                         or _skill_name_key(slot.get("name", "")) in _GLORY_SKILLS)]
        return "slot_f" if "slot_f" in eligible else next(iter(eligible), None)

    def _sample_cooldown(self, slot, now):
        glory_skill = _skill_name_key(slot.get("name", "")) in _GLORY_SKILLS
        show_text = self.settings["skills"].get("show_cd_text", True)
        if self._early_glow_enabled(slot) and slot["id"] == self._sample_glow_slot():
            frame = self._sample_glow_frame(now)
            if glory_skill:
                text = "100%" if show_text else ""
                return (0, text, frame) if (frame or text) else None
            return (0, "", frame) if frame else None
        if glory_skill:
            return (0, "65%", 0) if show_text else None
        if not slot.get("cooldown", 0.0):
            return None
        sample = {"slot_e": (59, 3.2), "slot_rmb": (36, 1.8)}.get(slot["id"])
        if sample:
            step, rem = sample
            return step, _format_skill_cooldown(rem, self.settings["skills"]), 0
        return None

    def _cd_text_style(self, h):
        cfg = self.settings["skills"]
        scale = h / cfg["slot_size"]
        px = max(6, round(cfg["cd_text_size"] * scale)) if cfg["cd_text_size"] else max(9, int(h * 0.42))
        font, dy = self._cooldown_font(px)
        return font, cfg["cd_text_x"] * scale, cfg["cd_text_y"] * scale - dy

    def _cd_compact_font(self, h):
        cfg = self.settings["skills"]
        scale = h / cfg["slot_size"]
        px = max(6, round(cfg["cd_text_size"] * scale)) if cfg["cd_text_size"] else max(9, int(h * 0.42))
        compact_px = max(6, round(px * 0.72))
        return self._cooldown_font(compact_px)[0]

    def _cooldown_font(self, px):
        hit = _lru_get(self._cd_font_cache, px)
        if hit is None:
            root = _tk_master(getattr(self, "root", None))
            font = tkfont.Font(root=root, family="Segoe UI", size=-px, weight="bold")
            metrics = font.metrics()
            # Offset the line box so the ink of the digits is centered.
            dy = metrics["ascent"] - 0.35 * px - metrics["linespace"] / 2
            hit = (font, dy)
            _lru_put(self._cd_font_cache, px, hit, _CD_FONT_CACHE_MAX)
        return hit

    def _get_cd_swipe(self, w, h, step):
        """Semi-transparent dark wedge (WoW-style), sweeping clockwise from 12 o'clock."""
        if ImageTk is None:
            return None
        key = (w, h, step)
        img = _lru_get(self._swipe_cache, key)
        if img is not None:
            return img
        mask = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(mask)
        if step >= CD_SWIPE_STEPS:
            d.rectangle([0, 0, w, h], fill=CD_SWIPE_ALPHA)
        else:
            cx, cy, r = w / 2.0, h / 2.0, max(w, h)
            start = -90 + 360.0 * (1.0 - step / CD_SWIPE_STEPS)
            d.pieslice([cx - r, cy - r, cx + r, cy + r], start, 270, fill=CD_SWIPE_ALPHA)
        rgba = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        rgba.putalpha(mask)
        img = ImageTk.PhotoImage(rgba, master=_tk_master(getattr(self, "root", None)))
        return _lru_put(self._swipe_cache, key, img, _SWIPE_CACHE_MAX)

    def _get_hud_glow(self, w, h, frame, base, style):
        key = (w, h, frame, base, style)
        cached = _lru_get(self._glow_cache, key)
        if cached is not None:
            return cached

        color = tuple(value // 257 for value in self.root.winfo_rgb(base))
        rgba = ready_glow_image(w, h, color, frame, CD_GLOW_FRAMES, style)
        photo = ImageTk.PhotoImage(rgba, master=_tk_master(getattr(self, "root", None)))
        return _lru_put(self._glow_cache, key, photo, _GLOW_CACHE_MAX)

    def _get_hud_icon(self, path, size, *, dim=False):
        if ImageTk is None or not path:
            return None
        key = (path, size, dim)
        cached = _lru_get(self._icon_cache, key)
        if cached is not None:
            return cached
        try:
            with open_asset_image(path) as source:
                img = source.convert("RGBA")
            if dim:
                img.putalpha(img.getchannel("A").point(lambda opacity: opacity // 2))
            img = img.resize((size, size), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img, master=_tk_master(getattr(self, "root", None)))
            return _lru_put(self._icon_cache, key, photo, _ICON_CACHE_MAX)
        except (OSError, ValueError, tk.TclError):
            return None

    def _skill_key_text_layout(self, rect):
        x, y, w, h = rect
        cfg = self.settings["skills"]
        scale = h / max(1, cfg["slot_size"])
        size = int(cfg.get("key_text_size", 0) or 0)
        px = max(6, round(size * scale)) if size else max(7, round(h * 0.23))
        dx = float(cfg.get("key_text_x", 0) or 0) * scale
        dy = float(cfg.get("key_text_y", 0) or 0) * scale
        pad_x = max(3, round(w * 0.08))
        pad_y = max(2, round(h * 0.06))
        anchor_name = cfg.get("key_text_anchor", "Bottom")
        positions = {
            "Bottom": (x + w / 2, y + h - max(5, round(h * 0.14)), "center"),
            "Top": (x + w / 2, y + max(5, round(h * 0.14)), "center"),
            "Top-left": (x + pad_x, y + pad_y, "nw"),
            "Top-right": (x + w - pad_x, y + pad_y, "ne"),
            "Bottom-left": (x + pad_x, y + h - pad_y, "sw"),
            "Bottom-right": (x + w - pad_x, y + h - pad_y, "se"),
            "Center": (x + w / 2, y + h / 2, "center"),
        }
        bx, by, anchor = positions.get(anchor_name, positions["Bottom"])
        return ("Segoe UI", -px, "bold"), bx + dx, by + dy, anchor

    def _create_skill_slot(self, canvas, slot, rect):
        x, y, w, h = rect
        theme = overlay_theme(self.settings, "skills")
        recess = slot_recess(_overlay_skin_theme(rect, theme))
        canvas.create_rectangle(x, y, x + w - 1, y + h - 1, fill=recess or "#24191c", outline="")
        name = slot.get("name", "")
        path = self.skill_catalog.icon_path(name, slot.get("icon", ""))
        icon = self._get_hud_icon(path, min(w, h))
        dim_icon = self._get_hud_icon(path, min(w, h), dim=True) if icon else None
        icon_id = seal = None
        if icon:
            icon_id = canvas.create_image(x, y, anchor="nw", image=icon)
        else:
            seal = _overlay_skin(canvas, rect, theme, "seal")
        if not (icon or seal):
            cx, cy = x + (w - 1) / 2, y + h * 0.42
            radius = h * 0.29
            canvas.create_polygon(cx, cy - radius, cx + radius, cy, cx, cy + radius, cx - radius, cy,
                                  fill="#3a242a", outline="#68413c")
            canvas.create_line(cx - radius * 0.52, cy - radius * 0.16, cx, cy + radius * 0.6,
                               cx + radius * 0.52, cy - radius * 0.16, fill="#ba7267")

        cd_id = canvas.create_image(x, y, anchor="nw", state="hidden")
        skin = _overlay_skin(canvas, rect, theme, "skill")
        outline = "#000000" if theme == "Modern" else ("" if skin else "#785348")
        outline_id = canvas.create_rectangle(x, y, x + w - 1, y + h - 1, outline=outline, width=1)
        glow_id = canvas.create_image(x, y, anchor="nw", state="hidden")
        if theme == "Modern":
            canvas.tag_raise(outline_id, glow_id)
        key_id = key_shadow = None
        if self.settings["skills"].get("show_key_text", True) and slot.get("key"):
            key_font, tx, ty, key_anchor = self._skill_key_text_layout(rect)
            key_shadow = canvas.create_text(tx + 1, ty + 1, text=slot["key"], fill="#000000",
                                            font=key_font, anchor=key_anchor, tags="skill_key_text")
            key_id = canvas.create_text(tx, ty, text=slot["key"], fill="#f4e7d8",
                                        font=key_font, anchor=key_anchor, tags="skill_key_text")

        font, dx, dy = self._cd_text_style(h)
        compact_font = self._cd_compact_font(h)
        tx, ty = x + (w - 1) / 2 + dx, y + (h - 1) / 2 + dy
        shadow = canvas.create_text(tx + 1, ty + 1, fill="#000000", font=font, state="hidden",
                                    tags="cooldown_text")
        text = canvas.create_text(tx, ty, fill="#ffffff", font=font, state="hidden", tags="cooldown_text")
        offset = max(1, round(h * 0.04))
        count_id = canvas.create_image(x + offset, y + offset, anchor="nw", state="hidden")
        ex_font = ("Segoe UI", -max(9, round(h * 0.34)), "bold")
        ex_x, ex_y = x + (w - 1) / 2, y - max(2, round(h * 0.06))
        exerted_shadow = canvas.create_text(ex_x + 1, ex_y + 1, fill="#08070a", font=ex_font, anchor="s",
                                            state="hidden", tags="exerted_number")
        exerted_text = canvas.create_text(ex_x, ex_y, fill="#fff3d6", font=ex_font, anchor="s",
                                          state="hidden", tags="exerted_number")
        return {"cd_id": cd_id, "swipe_photo": None, "outline_id": outline_id, "glow_id": glow_id, "glow_photo": None,
                "key_id": key_id, "key_shadow": key_shadow, "shadow": shadow, "text": text,
                "font": font, "compact_font": compact_font, "w": w, "h": h, "last_view": None,
                "count": count_id, "count_photo": None, "last_count": None,
                "exerted_shadow": exerted_shadow, "exerted_text": exerted_text, "last_exerted": None,
                "icon_id": icon_id, "icon": icon, "dim_icon": dim_icon, "skin": skin, "seal": seal, "theme": theme}

    def _update_skill_slot(self, canvas, info, view, count=None, dimmed=False, *,
                           glow_style=DEFAULT_GLOW_STYLE, exerted=None):
        if "exerted_text" in info and exerted != info.get("last_exerted"):
            info["last_exerted"] = exerted
            label = str(exerted) if exerted else ""
            ex_state = "normal" if label else "hidden"
            canvas.itemconfigure(info["exerted_shadow"], text=label, state=ex_state)
            canvas.itemconfigure(info["exerted_text"], text=label, state=ex_state)
        if count != info["last_count"]:
            photo = None
            if count and ImageTk is not None:
                w, h, pixels = count
                height = max(7, round(info["h"] * 0.27))
                alpha = Image.frombytes("L", (w, h), pixels).resize(
                    (max(1, round(w * height / h)), height), Image.Resampling.BILINEAR)
                alpha = ImageOps.expand(alpha, border=1)
                badge = Image.new("RGBA", alpha.size, "black")
                badge.putalpha(alpha.filter(ImageFilter.MaxFilter(3)))
                white = Image.new("RGBA", alpha.size, "white")
                white.putalpha(alpha)
                badge.alpha_composite(white)
                photo = ImageTk.PhotoImage(badge, master=canvas)
            canvas.itemconfigure(info["count"], image=photo or "", state="normal" if photo else "hidden")
            info["count_photo"], info["last_count"] = photo, count
        if (view, dimmed, glow_style) == info["last_view"]:
            return
        info["last_view"] = (view, dimmed, glow_style)
        if info["dim_icon"] is not None:
            canvas.itemconfigure(info["icon_id"], image=info["dim_icon"] if dimmed else info["icon"])
        step, text, glow = view or (0, "", 0)
        swipe = self._get_cd_swipe(info["w"], info["h"], step) if step else None
        info["swipe_photo"] = swipe
        if swipe:
            canvas.itemconfigure(info["cd_id"], image=swipe, state="normal")
        else:
            canvas.itemconfigure(info["cd_id"], state="hidden")
        text_state = "normal" if text else "hidden"
        if "compact_font" in info:
            text_font = info["compact_font"] if len(text) >= 4 else info["font"]
            canvas.itemconfigure(info["shadow"], text=text, font=text_font, state=text_state)
            canvas.itemconfigure(info["text"], text=text, font=text_font, state=text_state)
        else:
            canvas.itemconfigure(info["shadow"], text=text, state=text_state)
            canvas.itemconfigure(info["text"], text=text, state=text_state)
        if glow:
            photo = self._get_hud_glow(info["w"], info["h"], glow, self.settings["colors"]["early_glow"], glow_style)
            canvas.itemconfigure(info["glow_id"], image=photo, state="normal")
            info["glow_photo"] = photo
        else:
            canvas.itemconfigure(info["glow_id"], image="", state="hidden")
            info["glow_photo"] = None
        if not info.get("skin") and info.get("theme") != "Modern":
            canvas.itemconfigure(info["outline_id"], outline="#bc7062" if step else "#785348")
        if info["key_id"] is not None:
            canvas.itemconfigure(info["key_id"], fill="#b8a29b" if step else "#f4e7d8")

    def _effect_views(self, *, sample=False, include_examples=True):
        views = []
        for group, kind in effect_bars(self.settings):
            cfg = self.settings[group]
            if not cfg["enabled"]:
                continue
            rules = cfg["rules"]
            active = (self._sample_effects(kind, rules, include_examples=include_examples and group == kind)
                      if sample else self._effect_trackers[kind].current())
            if group == kind:
                assigned = {name for custom, _ in effect_bars(self.settings, kind)
                            if custom != kind and self.settings[custom]["enabled"]
                            for name, rule in self.settings[custom]["rules"].items()
                            if rule.get("display") in (*DEBUFF_SLOTS, "auto") or
                            (rule.get("display") != "hidden" and rule.get("glow_enabled"))}
                active = (view for view in active if view.name not in assigned or view.name in rules)
            show_unconfigured = group == kind and cfg["show_unconfigured"]
            for slot, view in place_debuffs(active, rules, show_unconfigured, cfg["slot_count"]):
                rule = rules.get(view.name, {})
                style = configured_glow_style(rule, rule.get("glow_enabled"))
                glow = rule.get("glow", EFFECT_GLOW_COLORS[kind]) if style != "Off" else ""
                views.append((EFFECT_SLOT_KEYS[group][slot], _EffectSlotView(
                    artwork=view.icon_path or view.icon_rgb,
                    swipe=math.ceil(view.swipe_fraction * CD_SWIPE_STEPS) if cfg["show_swipe"] else 0,
                    timer=view.duration_text if cfg["show_cd_text"] else "",
                    percent=view.magnitude_text, glow=glow, glow_style=style,
                    name=view.name,
                    automatic=rule.get("display") != slot,
                )))
        return tuple(views)

    def _sample_effects(self, group, rules, *, include_examples):
        names = [name for name, rule in rules.items()
                 if rule.get("display") in (*DEBUFF_SLOTS, "auto") or rule.get("glow_enabled")]
        if group == "buffs":
            examples = {"Freezing Mark": (10, None, None), "Scavenged Plating": (8, None, 2), "Guard": (4, None, 242)}
        else:
            examples = {"Burning": (None, None, None), "Shocked": (None, 20, None), "Ignited": (4, None, None)}
        if include_examples:
            names.extend(examples)
        icons = self._effect_catalog_icons[group]
        for slot, name in enumerate(dict.fromkeys(names)):
            if name in icons:
                seconds, percent, count = examples.get(name, (None, None, None))
                yield TrackedDebuff(
                    name=name, icon_path=icons[name], source_slot=slot,
                    duration_text=str(seconds) if seconds else "", remaining_seconds=seconds,
                    swipe_fraction=59 / CD_SWIPE_STEPS if seconds else 0,
                    magnitude_percent=percent, timer_visible=bool(seconds), magnitude_flat=count,
                )

    def _create_charm_slots(self, canvas, rects, offset_x, offset_y, *, preview=False):
        slots = []
        theme = overlay_theme(self.settings, "charms")
        for key, (x, y, w, h) in rects.items():
            x, y = x + offset_x, y + offset_y
            outline = GOLD_HI if preview and key in self._selected_effect_slots else "#795a49"
            frame = canvas.create_rectangle(x, y, x + w - 1, y + h - 1, fill="#24191c",
                                            outline=outline, state="normal" if preview else "hidden")
            icon = canvas.create_image(x + 1, y + 1, anchor="nw", state="hidden")
            skin = _overlay_skin(canvas, (x, y, w, h), theme, "charm", visible=preview)
            if skin and preview and key in self._selected_effect_slots:
                canvas.create_rectangle(x, y, x + w - 1, y + h - 1, outline=GOLD_HI)
            tx, ty = x + (w - 1) / 2, y + (h - 1) / 2
            font = ("Segoe UI", -max(7, round(h * 0.33) - 2), "bold")
            shadow = canvas.create_text(tx + 1, ty + 1, fill="#08070a", font=font, state="hidden")
            counter = canvas.create_text(tx, ty, fill=GOLD_HI, font=font, state="hidden")
            slots.append({"frame": frame, "icon": icon, "shadow": shadow, "counter": counter,
                          "size": h - 2, "view": None, "preview": preview, "skin": skin})
        return slots

    def _update_charm_slots(self, canvas, slots, views):
        for index, slot in enumerate(slots):
            view = views[index] if index < len(views) else None
            if view == slot["view"]:
                continue
            slot["view"] = view
            state = "normal" if view else "hidden"
            photo = None
            text = ""
            depleted = False
            if view:
                size = slot["size"]
                if view.charges is not None:
                    current, maximum = view.charges
                    depleted = current == 0
                    text = f"{current}/{maximum}"
                else:
                    text = "?"
                if isinstance(view.artwork, bytes) and ImageTk is not None:
                    img = Image.frombytes("RGB", (CHARM_ART_SIZE, CHARM_ART_SIZE), view.artwork).convert("RGBA")
                    if depleted:
                        img.putalpha(128)
                    photo = ImageTk.PhotoImage(
                        img.resize((size, size), Image.Resampling.LANCZOS),
                        master=_tk_master(canvas),
                    )
                else:
                    photo = self._get_hud_icon(view.artwork, size, dim=depleted)
            slot["photo"] = photo
            canvas.itemconfigure(slot["frame"], state="normal" if slot["preview"] else state)
            canvas.itemconfigure(slot["icon"], image=photo or "", state=state if photo else "hidden")
            if slot.get("skin"):
                canvas.itemconfigure(slot["skin"][0], state="normal" if slot["preview"] else state)
            canvas.itemconfigure(slot["shadow"], text=text, state=state)
            canvas.itemconfigure(slot["counter"], text=text, fill="#ba9b91" if depleted else GOLD_HI, state=state)

    def _create_flask_bars(self, canvas, rects, offset_x, offset_y, sx, sy, *, preview=False):
        bars = []
        cfg = self.settings["flasks"]
        horizontal = cfg.get("orientation") == "Horizontal"
        colors = self.settings["colors"]
        theme = overlay_theme(self.settings, "flasks")
        radius = max(2, round(4 * min(sx, sy))) if cfg.get("border", "Rounded") == "Rounded" else 0
        fill_radius = max(0, radius - 1)
        for index, (slot_name, key) in enumerate(FLASK_SLOT_KEYS.items()):
            rect = rects.get(key)
            if rect is None:
                continue
            x, y, w, h = rect
            x, y = x + offset_x, y + offset_y
            selected = preview and key in self._selected_effect_slots
            border_color = GOLD_HI if selected else "#000000"
            skin_theme = _overlay_skin_theme((x, y, w, h), theme)
            state = "normal" if preview else "hidden"
            frame = None
            if skin_theme is None:
                frame = canvas.create_polygon(*_bar_points(x, y, w, h, radius), smooth=bool(radius),
                                              fill=border_color, outline="", state=state)
            track = None
            if w > 2 and h > 2:
                track = canvas.create_polygon(*_bar_points(x + 1, y + 1, w - 2, h - 2, fill_radius),
                                              smooth=bool(fill_radius), fill=colors["bg"], outline="", state=state)
            fill_rect = (x + 1, y + 1, max(1, w - 2), max(1, h - 2))
            fill_id = canvas.create_polygon(*_bar_points(fill_rect[0], fill_rect[1], fill_rect[2], 2, fill_radius),
                                            smooth=bool(fill_radius), outline="", state="hidden")
            selection = GOLD_HI if selected else None
            kind = "flask_horizontal" if horizontal else "flask"
            skin = _overlay_skin(canvas, (x, y, w, h), skin_theme, kind, visible=preview,
                                 radius=radius, selection=selection)
            shadow_id = text_id = None
            if cfg.get("show_text", False):
                px = (max(6, min(round(h * 0.62), w // 3)) if horizontal
                      else max(6, min(round(w * 0.52), round(h * 0.24))))
                font = ("Segoe UI", -px, "bold")
                tx, ty = x + w / 2, y + h / 2
                shadow_id = canvas.create_text(tx + 1, ty + 1, fill="#08070a", font=font, state="hidden")
                text_id = canvas.create_text(tx, ty, fill="#ffecd1" if skin else "#ffffff", font=font, state="hidden")
            bars.append({
                "index": index, "key": key, "color_key": f"flask_{slot_name}",
                "frame": frame, "track": track, "fill_id": fill_id, "fill_rect": fill_rect,
                "radius": fill_radius, "skin": skin, "shadow_id": shadow_id, "text_id": text_id,
                "preview": preview, "last_state": None, "horizontal": horizontal,
            })
        return bars

    def _update_flask_bars(self, canvas, bars, views):
        colors = self.settings["colors"]
        for info in bars:
            index = info["index"]
            view = views[index] if index < len(views) else None
            fill = max(0.0, min(1.0, float(view.fill))) if view is not None else None
            color = colors[info["color_key"]]
            state_key = (fill, color)
            if state_key == info["last_state"]:
                continue
            info["last_state"] = state_key
            visible = info["preview"] or view is not None
            shell_state = "normal" if visible else "hidden"
            if info["frame"] is not None:
                canvas.itemconfigure(info["frame"], state=shell_state)
            if info["track"] is not None:
                canvas.itemconfigure(info["track"], state=shell_state)
            if info["skin"] is not None:
                canvas.itemconfigure(info["skin"][0], state=shell_state)
            fx, fy, fw, fh = info["fill_rect"]
            horizontal = info["horizontal"]
            filled = round((fw if horizontal else fh) * fill) if fill is not None else 0
            if visible and filled > 0:
                extent = (fx, fy, filled, fh) if horizontal else (fx, fy + fh - filled, fw, filled)
                points = _bar_points(*extent, info["radius"])
                canvas.coords(info["fill_id"], *points)
                canvas.itemconfigure(info["fill_id"], fill=color, state="normal")
            else:
                canvas.itemconfigure(info["fill_id"], state="hidden")
            if info["text_id"] is not None:
                label = (f"{fill:.0%}" if horizontal else str(round(fill * 100))) if fill is not None else ""
                text_state = "normal" if (visible and label) else "hidden"
                canvas.itemconfigure(info["shadow_id"], text=label, state=text_state)
                canvas.itemconfigure(info["text_id"], text=label, state=text_state)

    @staticmethod
    def _create_exerted_bar(canvas, skill_key, rect, settings, sx, sy, *, preview=False, border_color="#000000"):
        x, y, w, h = rect
        cfg = exerted_bar_configs(settings).get(skill_key)
        if cfg is None:
            cfg = exerted_counter_config(settings, skill_key)
        segments = max(1, int(cfg["segments"]))
        color = cfg.get("color", DEFAULT_EXERTED_COLOR)
        theme = _overlay_skin_theme(rect, overlay_theme(settings, "skills"))
        if theme is None:
            canvas.create_polygon(*_bar_points(x, y, w, h, 0), fill="#000000", outline="")
        fx, fy = x + 1, y + 1
        fw, fh = max(1, w - 2), max(1, h - 2)
        canvas.create_polygon(*_bar_points(fx, fy, fw, fh, 0), fill=settings["colors"]["bg"], outline="")
        fill_id = canvas.create_polygon(*_bar_points(fx, fy, 1, fh, 0), fill=color, outline="", state="hidden")
        divider = None
        if theme is not None and segments > 1:
            divider = _overlay_frame_photo(canvas, (w, h, theme, "resource_divider", 0, None))
        divider_width = divider.width() if divider is not None else 1
        last = x + divider_width - 1
        for idx in range(1, segments):
            dx = fx + round(fw * idx / segments) - divider_width // 2
            # At small zooms, omit lines that would merge into a thicker divider or the rim.
            if last + 1 < dx and dx + divider_width < x + w - divider_width:
                if divider is None:
                    canvas.create_polygon(*_bar_points(dx, fy, 1, fh, 0), fill="#000000", outline="")
                else:
                    canvas.create_image(dx, y, anchor="nw", image=divider)
                last = dx + divider_width - 1
        skin = None
        selection = border_color if preview and border_color != "#000000" else None
        if theme is not None:
            skin = _overlay_skin(canvas, rect, theme, "resource_border", selection=selection)
        elif selection:
            canvas.create_rectangle(x - 1, y - 1, x + w, y + h, outline=border_color, dash=(2, 2))
        return {
            "skill_key": skill_key,
            "rect": rect,
            "fill_rect": (fx, fy, fw, fh),
            "segments": segments,
            "color": color,
            "fill_id": fill_id,
            "skin": skin,
            "divider": divider,
            "last_state": None,
        }

    @staticmethod
    def _update_exerted_bar(canvas, info, count):
        segments = info["segments"]
        filled_segments = max(0, min(segments, int(count or 0)))
        color = info["color"]
        state = (filled_segments, color)
        if state == info["last_state"]:
            return
        info["last_state"] = state
        fx, fy, fw, fh = info["fill_rect"]
        if filled_segments > 0:
            fill_w = max(1, round(fw * filled_segments / segments))
            canvas.coords(info["fill_id"], *_bar_points(fx, fy, fill_w, fh, 0))
            canvas.itemconfigure(info["fill_id"], fill=color, state="normal")
        else:
            canvas.itemconfigure(info["fill_id"], state="hidden")

    def _sample_exerted_counts(self):
        samples = (3, 5, 4, 2, 6, 3, 4, 2)
        by_skill = {}
        for idx, (skill_key, name) in enumerate(active_warcry_skills(self.settings)):
            cfg = exerted_counter_config(self.settings, name)
            if cfg["mode"] != "Off":
                by_skill[skill_key] = min(samples[idx % len(samples)], cfg["segments"])
        by_slot = {}
        for slot in self.settings["skills"]["slots"]:
            if not slot.get("enabled", True):
                continue
            key = skill_name_key(slot.get("name", ""))
            if key in by_skill:
                by_slot[slot["id"]] = by_skill[key]
        return by_skill, by_slot

    def _live_exerted_counts(self):
        raw = getattr(self, "_skill_exerted", {}) or {}
        by_skill = {}
        by_slot = {}
        for slot in self.settings["skills"]["slots"]:
            if not slot.get("enabled", True):
                continue
            name = slot.get("name", "")
            if not is_warcry_skill(name):
                continue
            val = raw.get(slot["id"])
            if val:
                key = skill_name_key(name)
                by_slot[slot["id"]] = val
                by_skill[key] = max(val, by_skill.get(key, 0))
        return by_skill, by_slot

    def _create_effect_slot(self, canvas, rect, slot, *, preview=False):
        x, y, w, h = rect
        group, number = EFFECT_SLOT_GROUPS[slot]
        kind = self.settings[group].get("kind", group)
        theme = overlay_theme(self.settings, kind)
        frame_color = "#548969" if kind == "buffs" else "#905a52"
        outline = GOLD_HI if preview and slot in self._selected_effect_slots else frame_color
        recess = slot_recess(_overlay_skin_theme(rect, theme))
        frame = canvas.create_rectangle(x, y, x + w - 1, y + h - 1,
                                        fill=recess or "#24191c", outline=outline,
                                        state="normal" if preview else "hidden", tags="effect_frame")
        seal = _overlay_skin(canvas, rect, theme, "seal") if preview and recess else None
        icon = canvas.create_image(x + 1, y + 1, anchor="nw", state="hidden")
        swipe = canvas.create_image(x + 1, y + 1, anchor="nw", state="hidden")
        glow = canvas.create_image(x + 1, y + 1, anchor="nw", state="hidden")
        skin = _overlay_skin(canvas, rect, theme, "buff" if kind == "buffs" else "debuff", visible=preview)
        if skin and preview and slot in self._selected_effect_slots:
            canvas.create_rectangle(x, y, x + w - 1, y + h - 1, outline=GOLD_HI)
        tx, ty = x + (w - 1) / 2, y + (h - 1) / 2
        shadow = canvas.create_text(tx + 1, ty + 1, fill="#000000", state="hidden", tags="effect_timer")
        timer = canvas.create_text(tx, ty, fill="#ffffff", state="hidden", tags="effect_timer")
        badge_is_image = ImageTk is not None
        badge = (canvas.create_image(0, 0, anchor="nw", state="hidden")
                 if badge_is_image else canvas.create_rectangle(0, 0, 0, 0, fill="#130e17", outline="", state="hidden"))
        label_font = ("Segoe UI", -max(7, round(h * 0.23)), "bold")
        label_y = y + h - max(6, round(h * 0.15))
        label_shadow = canvas.create_text(tx + 1, label_y + 1, fill="#000000", font=label_font, state="hidden")
        label = canvas.create_text(tx, label_y, fill="#ffffff", font=label_font, state="hidden")
        caption, caption_items = "", ()
        if preview:
            offset = max(3, round(h * 0.07))
            caption = f"{CUSTOM_EFFECT_BARS.index(group) + 1}.{number}" if group in CUSTOM_EFFECT_BARS else number
            caption_items = (
                canvas.create_text(x + offset + 1, y + offset + 1, text=caption, anchor="nw",
                                   fill="#000000", font=label_font),
                canvas.create_text(x + offset, y + offset, text=caption, anchor="nw",
                                   fill="#f4e7d8", font=label_font),
            )
        return {"frame": frame, "icon": icon, "swipe": swipe, "swipe_photo": None,
                "shadow": shadow, "timer": timer, "timer_font": None, "glow": glow,
                "badge": badge, "badge_is_image": badge_is_image, "badge_photo": None, "badge_opacity": None,
                "label_shadow": label_shadow, "label": label, "size": max(1, min(w, h) - 2), "center": (tx, ty),
                "caption": caption, "caption_items": caption_items,
                "preview": preview, "view": _EffectSlotView(), "rect": rect, "skin": skin, "seal": seal}

    @staticmethod
    def _get_effect_badge(canvas, width, height, opacity):
        if ImageTk is None or opacity <= 0 or width <= 0 or height <= 0:
            return None
        key = (width, height, opacity)
        if not hasattr(canvas, "_effect_badge_photos"):
            canvas._effect_badge_photos = OrderedDict()
        cache = canvas._effect_badge_photos
        photo = _lru_get(cache, key)
        if photo is None:
            alpha = round(max(0, min(100, opacity)) * 255 / 100)
            img = Image.new("RGBA", (width, height), (19, 14, 23, alpha))
            photo = ImageTk.PhotoImage(img, master=_tk_master(canvas))
            _lru_put(cache, key, photo, _EFFECT_BADGE_CACHE_MAX)
        return photo

    def _effect_text_style(self, group, height, text=""):
        cfg = self.settings[group]
        scale = height / cfg["slot_size"]
        size = cfg["cd_text_size"]
        px = max(6, round(size * scale)) if size else max(8, round(height * 0.37))
        font, dy = self._cooldown_font(px)
        if not size and text:
            measured = font.measure(text)
            if measured > height - 4:
                font, dy = self._cooldown_font(max(5, px * (height - 4) // measured))
        return font, cfg["cd_text_x"] * scale, cfg["cd_text_y"] * scale - dy

    def _animate_canvas_effect_glows(self, canvas, slots, phase):
        active = False
        for info in slots.values():
            view = info["view"]
            key = ((info["size"], view.glow, phase, view.glow_style)
                   if view.glow and ImageTk is not None else None)
            active |= key is not None
            if key == info.get("glow_key"):
                continue
            photo = None
            if key is not None:
                cache = self._effect_glow_photos
                photo = _lru_get(cache, key)
                if photo is None:
                    size, color, frame, style = key
                    image = effect_glow_image(size, size, ImageColor.getrgb(color), frame, style)
                    photo = ImageTk.PhotoImage(image, master=_tk_master(canvas))
                    _lru_put(cache, key, photo, _EFFECT_GLOW_CACHE_MAX)
            info["glow_key"], info["glow_photo"] = key, photo
            canvas.itemconfigure(info["glow"], image=photo or "", state="normal" if photo else "hidden")
        return active

    def _update_effect_slots(self, canvas, slots, views):
        placed = dict(views)
        empty = _EffectSlotView()
        for slot, info in slots.items():
            view = placed.get(slot, empty)
            group, _ = EFFECT_SLOT_GROUPS[slot]
            opacity = max(0, min(100, int(self.settings[group].get("badge_opacity", DEFAULT_BADGE_OPACITY))))
            if info["view"] == view and info.get("badge_opacity") == opacity:
                continue
            if view.automatic != info["view"].automatic:
                for item in info["caption_items"]:
                    canvas.itemconfigure(item, text="Auto" if view.automatic else info["caption"])
            artwork, step, timer, percent = view[:4]
            previous_artwork, previous_step, previous_timer, previous_percent = info["view"][:4]
            opacity_changed = info.get("badge_opacity") != opacity
            size = info["size"]
            if artwork != previous_artwork:
                if isinstance(artwork, bytes) and ImageTk is not None:
                    image = Image.frombytes("RGB", (CAPTURED_ICON_SIZE, CAPTURED_ICON_SIZE), artwork)
                    icon = ImageTk.PhotoImage(image.resize((size, size), Image.Resampling.LANCZOS),
                                              master=_tk_master(canvas))
                else:
                    icon = self._get_hud_icon(artwork, size)
                info["icon_photo"] = icon
                canvas.itemconfigure(info["icon"], image=icon or "", state="normal" if icon else "hidden")
                canvas.itemconfigure(info["frame"], state="normal" if icon or info["preview"] else "hidden")
                if info.get("skin"):
                    canvas.itemconfigure(info["skin"][0], state="normal" if icon or info["preview"] else "hidden")
                if info.get("seal"):
                    canvas.itemconfigure(info["seal"][0], state="hidden" if icon else "normal")
            if step != previous_step:
                swipe = self._get_cd_swipe(size, size, step) if step else None
                info["swipe_photo"] = swipe
                canvas.itemconfigure(info["swipe"], image=swipe or "", state="normal" if swipe else "hidden")
            if timer != previous_timer:
                style = {}
                if timer:
                    font, dx, dy = self._effect_text_style(group, size + 2, timer)
                    tx, ty = info["center"]
                    canvas.coords(info["timer"], tx + dx, ty + dy)
                    canvas.coords(info["shadow"], tx + dx + 1, ty + dy + 1)
                    style["font"] = font
                    info["timer_font"] = font
                else:
                    info["timer_font"] = None
                for item in (info["shadow"], info["timer"]):
                    canvas.itemconfigure(item, text=timer, state="normal" if timer else "hidden", **style)
            if percent != previous_percent or opacity_changed:
                if percent:
                    px = max(7, round((size + 2) * 0.23))
                    font = ("Segoe UI", -px, "bold")
                    canvas.itemconfigure(info["label"], text=percent, state="normal", font=font)
                    bbox = canvas.bbox(info["label"])
                    if bbox:
                        x0, y0, x1, y1 = bbox
                        if x1 - x0 > size:
                            px = max(5, px * size // (x1 - x0))
                            font = ("Segoe UI", -px, "bold")
                            canvas.itemconfigure(info["label"], font=font)
                            bbox = canvas.bbox(info["label"])
                    canvas.itemconfigure(info["label_shadow"], text=percent, state="normal", font=font)
                    if opacity > 0 and bbox:
                        x0, y0, x1, y1 = bbox
                        if info.get("badge_is_image"):
                            bw, bh = max(1, (x1 - x0) + 2), max(1, y1 - y0)
                            photo = self._get_effect_badge(canvas, bw, bh, opacity)
                            info["badge_photo"] = photo
                            canvas.coords(info["badge"], x0 - 1, y0)
                            canvas.itemconfigure(info["badge"], image=photo or "", state="normal" if photo else "hidden")
                        else:
                            canvas.coords(info["badge"], x0 - 1, y0, x1 + 1, y1)
                            canvas.itemconfigure(info["badge"], state="normal")
                    else:
                        info["badge_photo"] = None
                        if info.get("badge_is_image"):
                            canvas.itemconfigure(info["badge"], image="", state="hidden")
                        else:
                            canvas.itemconfigure(info["badge"], state="hidden")
                else:
                    info["badge_photo"] = None
                    canvas.itemconfigure(info["label_shadow"], text="", state="hidden")
                    canvas.itemconfigure(info["label"], text="", state="hidden")
                    if info.get("badge_is_image"):
                        canvas.itemconfigure(info["badge"], image="", state="hidden")
                    else:
                        canvas.itemconfigure(info["badge"], state="hidden")
                info["badge_opacity"] = opacity
            info["view"] = view


    def _show_hotkey_notice(self, text):
        monitor = self._current_monitor()
        if not monitor:
            return
        self._dismiss_hotkey_notice()
        theme = get_app_theme(overlay_theme(self.settings, "bars"))
        window = tk.Toplevel(self.root, bg=theme.panel, takefocus=False)
        window.withdraw()
        window.overrideredirect(True)
        window.attributes("-topmost", True)
        if sys.platform == "win32":
            window.attributes("-transparentcolor", KEY)

        card = tk.Frame(window, bg=theme.panel, highlightthickness=1, highlightbackground=theme.panel_border)
        card.pack(fill="both", expand=True)
        build_ornament_rail(card, theme, height=5).pack(fill="x")
        tk.Label(card, text=text, bg=theme.panel, fg=theme.accent_hi, font=("Segoe UI", 12, "bold"),
                 padx=18, pady=8).pack()
        window.update_idletasks()
        x = monitor["left"] + (monitor["width"] - window.winfo_reqwidth()) // 2
        y = monitor["top"] + round(monitor["height"] * 0.08)
        window.geometry(f"+{x}+{y}")
        if sys.platform == "win32":
            make_click_through(window, no_activate=True)
        window.deiconify()
        window.lift()
        if sys.platform != "win32":
            configure_linux_overlay(window)
        self._hotkey_notice = window, self.root.after(1800, self._dismiss_hotkey_notice)

    def _dismiss_hotkey_notice(self):
        notice = getattr(self, "_hotkey_notice", None)
        if notice is not None:
            self._hotkey_notice = None
            window, job = notice
            self.root.after_cancel(job)
            window.destroy()

    def _show_cooldown_modifier_input(self, game_window, apply):
        window = self.overlay
        canvas = self.overlay_canvas
        theme = get_app_theme(overlay_theme(self.settings, "skills"))
        card = tk.Frame(window, bg=theme.panel, padx=10, pady=6,
                        highlightthickness=1, highlightbackground=theme.panel_border)
        tk.Label(card, text="Less cooldown recovery rate (%)", bg=theme.panel, fg=theme.accent_hi,
                 font=("Segoe UI", 10, "bold")).grid(row=0, columnspan=2, sticky="w")
        entry = tk.Entry(card, width=8, bg=theme.panel_2, fg=theme.text, insertbackground=theme.text,
                         relief="flat", font=("Segoe UI", 11))
        entry.grid(row=1, column=0, sticky="w", pady=(4, 0), padx=(0, 8))
        hint = tk.Label(card, text="Enter to apply · Esc to cancel", bg=theme.panel, fg=theme.muted)
        hint.grid(row=1, column=1, sticky="w")

        def submit(_event):
            error = apply(entry.get())
            if error:
                hint.configure(text=error, fg=theme.red)
                entry.selection_range(0, tk.END)
            else:
                self._dismiss_cooldown_modifier_input(restore_focus=True)
            return "break"

        def cancel(_event):
            self._dismiss_cooldown_modifier_input(restore_focus=True)
            return "break"

        entry.bind("<Return>", submit)
        entry.bind("<KP_Enter>", submit)
        entry.bind("<Escape>", cancel)
        entry.bind("<FocusOut>", lambda _event: self._dismiss_cooldown_modifier_input())
        window.update_idletasks()
        width, height = card.winfo_reqwidth(), card.winfo_reqheight()
        geometry = window.geometry()
        overlay_width, overlay_height = max(window.winfo_width(), width), max(window.winfo_height(), height)
        window.geometry(f"{overlay_width}x{overlay_height}")
        x, y = (overlay_width - width) // 2, (overlay_height - height) // 2
        card.place(x=x, y=y, width=width, height=height)
        if sys.platform != "win32":
            shape = self._overlay_cache.get("linux_shapes", {}).get(canvas, ())
            set_linux_overlay_shape(window, (*shape, (x, y, width, height)))
        self._cooldown_modifier_input = card, geometry, game_window
        window.lift()
        card.update_idletasks()
        entry.focus_force()

    def _dismiss_cooldown_modifier_input(self, *, restore_focus=False):
        prompt = getattr(self, "_cooldown_modifier_input", None)
        if prompt is None:
            return
        self._cooldown_modifier_input = None
        card, geometry, game_window = prompt
        card.destroy()
        self.overlay.geometry(geometry)
        if sys.platform != "win32":
            shape = self._overlay_cache.get("linux_shapes", {}).get(self.overlay_canvas, ())
            set_linux_overlay_shape(self.overlay, shape)
        for window, _ in self._overlay_surfaces[1:]:
            if window.winfo_viewable():
                window.lift()
        if restore_focus:
            set_foreground_window(game_window)

    def _create_overlay_surface(self):
        window = tk.Toplevel(self.root)
        window.withdraw()
        window.overrideredirect(True)
        try:
            window.attributes("-topmost", True)
        except tk.TclError:
            pass
        if sys.platform == "win32":
            window.attributes("-transparentcolor", KEY)
        canvas = tk.Canvas(window, bg=KEY, highlightthickness=0)
        canvas.pack()
        return window, canvas

    def _create_overlay(self):
        self._destroy_overlay()
        self.overlay, self.overlay_canvas = self._create_overlay_surface()
        self._overlay_surfaces = [(self.overlay, self.overlay_canvas)]
        self._apply_overlay_geometry()
        self.overlay.update_idletasks()
        if sys.platform != "win32":
            configure_linux_overlay(self.overlay)

    def _sync_overlay_surfaces(self, plan):
        surfaces = self._overlay_surfaces
        while len(surfaces) > len(plan):
            window, _ = surfaces.pop()
            window.destroy()
        while len(surfaces) < len(plan):
            surfaces.append(self._create_overlay_surface())
        canvases = {}
        for (window, canvas), (alpha, modules) in zip(surfaces, plan):
            window.attributes("-alpha", alpha / 100)
            canvases.update(dict.fromkeys(modules, canvas))
        return canvases

    def _show_overlay(self):
        shapes = self._overlay_cache.get("linux_shapes", {})
        raised = False
        for window, canvas in self._overlay_surfaces:
            if window.winfo_viewable():
                continue
            window.deiconify()
            window.update_idletasks()
            window.lift()
            raised = True
            if sys.platform == "win32":
                make_click_through(window)
            else:
                configure_linux_overlay(window)
                if canvas in shapes:
                    set_linux_overlay_shape(window, shapes[canvas])
        if raised and (notice := getattr(self, "_hotkey_notice", None)) is not None:
            notice[0].lift()

    def _check_overlay_incidents(self, incidents, cooldowns, render_pending):
        now = time.monotonic()
        if now < incidents.next_overlay_check:
            return
        incidents.next_overlay_check = now + 0.25
        missing = []
        if (render_pending or self.overlay_canvas is None or self._last_overlay_ver is None
                or not all(window.winfo_viewable() for window, _ in self._overlay_surfaces)):
            missing.append(("overlay_not_rendered", None))
            incidents.observe_overlay(now, missing)
            return

        alpha = self.settings["overlay_alpha"]
        if alpha["bars"]:
            values = self._values()
            hidden_bars = _hidden_live_bars(self.settings, values)
            canvas = self._overlay_cache["canvases"].get("bars")
            for side in ("left", "right"):
                for name in _ordered_visible(self.settings, side):
                    value = values.get(name, (None, None))
                    if name in hidden_bars or None in value:
                        continue
                    info = self._overlay_cache["bars"].get(name)
                    if (canvas is None or info is None or info.get("last_value") != value
                            or (info["last_state"][0] > 0
                                and canvas.itemcget(info["fill_id"], "state") == "hidden")
                            or ((text_id := info["text_id"]) is not None
                                and (canvas.itemcget(text_id, "state") == "hidden"
                                     or canvas.itemcget(text_id, "text") != info["last_label"]))):
                        missing.append(("resource_bar_not_rendered", name))
        if self.settings["skills"]["enabled"] and alpha["skills"]:
            canvas = self._overlay_cache["canvases"].get("skills")
            for slot, step, text, glow in cooldowns:
                info = self._overlay_cache["skills"].get(slot)
                if (canvas is None or info is None
                        or (step and (not info.get("swipe_photo")
                                     or canvas.itemcget(info["cd_id"], "state") == "hidden"))
                        or (text and (canvas.itemcget(info["text"], "state") == "hidden"
                                     or canvas.itemcget(info["text"], "text") != text))
                        or (glow and (not info.get("glow_photo")
                                     or canvas.itemcget(info["glow_id"], "state") == "hidden"))):
                    missing.append(("cooldown_not_rendered", slot))
        incidents.observe_overlay(now, missing)

    def _destroy_overlay(self):
        self._dismiss_cooldown_modifier_input()
        for window, canvas in getattr(self, "_overlay_surfaces", ()):
            for attr in ("_overlay_frame_photos", "_effect_badge_photos", "_resource_wing_images"):
                if hasattr(canvas, attr):
                    delattr(canvas, attr)
            try:
                window.destroy()
            except tk.TclError:
                pass
        self._overlay_surfaces = []
        self.overlay = None
        self.overlay_canvas = None
        self._overlay_cache = {
            "ui_key": None, "layout_sig": None, "bars": {}, "skills": {}, "exerted": {}, "effects": {},
            "last_stats_ver": -1,
        }
        self._last_overlay_ver = None

    def _hide_overlay(self):
        self._dismiss_cooldown_modifier_input()
        for window, _ in getattr(self, "_overlay_surfaces", ()):
            if window.winfo_viewable():
                window.withdraw()

    def _render_effect_glows(self, phase):
        cache = self._overlay_cache
        active = False
        for module, items in cache.get("effect_modules", {}).items():
            active |= self._animate_canvas_effect_glows(cache["canvases"][module], items, phase)
        return active

    def _effect_module(self, slot):
        group, _ = EFFECT_SLOT_GROUPS[slot]
        return self.settings[group].get("kind", group)

    def _current_monitor(self):
        if self._cached_monitor is not None:
            return self._cached_monitor
        if self.monitor_options:
            idx = max(0, min(int(self.settings.get("monitor", 1)) - 1, len(self.monitor_options) - 1))
            self._cached_monitor = self.monitor_options[idx]
            return self._cached_monitor
        with _open_mss() as capture:
            self._cached_monitor = self._selected_monitor(capture)
            return self._cached_monitor

    def _overlay_scene(self, monitor, hidden_bars=None):
        sx = monitor["width"] / REFERENCE_SIZE[0]
        sy = monitor["height"] / REFERENCE_SIZE[1]
        if hidden_bars is None:
            hidden_bars = self._overlay_hidden_bars()
        bars, rows, slots, icons, _ = _editable_layout(self.settings, sx, sy, hidden_bars=hidden_bars)
        alpha = self.settings["overlay_alpha"]
        if not alpha["bars"]:
            bars = {}
        if not alpha["skills"]:
            rows, slots = {}, {}
        charms = {key: icons[key] for key in CHARM_SLOT_KEYS.values() if key in icons and alpha["utility"]}
        flasks = {key: icons[key] for key in FLASK_SLOT_KEYS.values() if key in icons and alpha["utility"]}
        effects = {key: rect for key, rect in icons.items()
                   if key in EFFECT_SLOT_GROUPS and alpha[self._effect_module(key)]}
        exerted_bars = {key: rect for key, rect in icons.items()
                        if key.startswith("exerted:") and alpha["skills"]}
        left, top, right, bottom = 0, 0, 1, 1
        wings = divinity_wing_layout(self.settings, bars, sx, sy)
        for x, y, w, h in (*charms.values(), *flasks.values(), *exerted_bars.values(), *(rect for _, rect in wings)):
            left, top = min(left, x), min(top, y)
            right, bottom = max(right, x + w), max(bottom, y + h)
        for name, (x, y, w, h) in bars.items():
            text_size = round(self.settings["bar_styles"][name]["size"] * sy)
            pad = max(0, math.ceil((text_size * 1.4 - h) / 2)) if self.settings["show_text"] else 0
            left, top = min(left, x), min(top, y - pad)
            right, bottom = max(right, x + w), max(bottom, y + h + pad)
        for x, y, w, h in (*rows.values(), *slots.values()):
            left, top = min(left, x), min(top, y)
            right, bottom = max(right, x + w), max(bottom, y + h)
        for slot, (x, y, w, h) in effects.items():
            group, _ = EFFECT_SLOT_GROUPS[slot]
            left, top = min(left, x), min(top, y)
            right, bottom = max(right, x + w), max(bottom, y + h)
            cfg_effect = self.settings[group]
            if cfg_effect["show_cd_text"] and any(cfg_effect[field] for field in TIMER_TEXT_RANGES):
                font, dx, dy = self._effect_text_style(group, h)
                tx, ty = x + (w - 1) / 2 + dx, y + (h - 1) / 2 + dy
                pad_x = font.measure("00:00") / 2 + 3
                pad_y = font.metrics("linespace") / 2 + 2
                left, top = min(left, math.floor(tx - pad_x)), min(top, math.floor(ty - pad_y))
                right, bottom = max(right, math.ceil(tx + pad_x)), max(bottom, math.ceil(ty + pad_y))

        skill_cfg = self.settings["skills"]
        if slots and skill_cfg["show_cd_text"]:
            font, dx, dy = self._cd_text_style(next(iter(slots.values()))[3])
            longest = max((slot.get("cooldown", 0) for slot in skill_cfg["slots"] if slot.get("enabled", True)), default=0)
            minutes = f"{math.ceil(longest / 60)}m" if longest >= 60 else ""
            pad_x = math.ceil(max(font.measure("8.8"), font.measure(minutes)) / 2)
            pad_y = math.ceil(font.metrics("linespace") / 2)
            for x, y, w, h in slots.values():
                center_x, center_y = x + (w - 1) / 2 + dx, y + (h - 1) / 2 + dy
                left, top = min(left, math.floor(center_x - pad_x)), min(top, math.floor(center_y - pad_y))
                right = max(right, math.ceil(center_x + pad_x))
                bottom = max(bottom, math.ceil(center_y + pad_y))
        if slots and skill_cfg.get("show_key_text", True) and any(skill_cfg.get(field, 0) for field in KEY_TEXT_RANGES):
            for rect in slots.values():
                key_font, tx, ty, _ = self._skill_key_text_layout(rect)
                px = abs(key_font[1])
                pad_x, pad_y = math.ceil(px * 2.4), math.ceil(px * 1.1)
                left, top = min(left, math.floor(tx - pad_x)), min(top, math.floor(ty - pad_y))
                right, bottom = max(right, math.ceil(tx + pad_x)), max(bottom, math.ceil(ty + pad_y))
        if slots:
            for slot in skill_cfg["slots"]:
                sid = slot["id"]
                if sid in slots and is_warcry_skill(slot.get("name", "")):
                    if exerted_counter_config(self.settings, slot.get("name", ""))["mode"] == "Number":
                        _, sy0, _, sh0 = slots[sid]
                        top = min(top, sy0 - max(12, round(sh0 * 0.44)))

        return sx, sy, bars, slots, effects, charms, flasks, exerted_bars, (left - 2, top - 2, right - left + 4, bottom - top + 4)

    def _apply_overlay_geometry(self):
        if self.overlay is None:
            return
        try:
            monitor = self._current_monitor()
            sx, sy, *_, bounds = self._overlay_scene(monitor)
            self._set_overlay_bounds(monitor, sx, sy, bounds)
        except (OSError, tk.TclError):
            pass

    def _set_overlay_bounds(self, monitor, sx, sy, bounds):
        left, top, width, height = bounds
        x = monitor["left"] + round(self.settings["center_x"] * sx) + left
        y = monitor["top"] + round(self.settings["frame_y"] * sy) + top
        for window, canvas in self._overlay_surfaces:
            window.geometry(f"{width}x{height}+{x}+{y}")
            canvas.configure(width=width, height=height)

    def _overlay_hidden_bars(self):
        return () if self.overlay_test_mode else _hidden_live_bars(self.settings, self._values())

    def _sample_resource_values(self):
        values = SAMPLE_VALUES.copy()
        for name in RESOURCE_ORNAMENT_BARS:
            if self.settings.get(f"{name}_low_glow"):
                _, maximum = values[name]
                values[name] = int(maximum * self.settings[f"low_{name}"] * 0.78), maximum
        return values

    def _render_resource_bar_effects(self, phase):
        values = {}
        if any(self.settings.get(key) for key in RESOURCE_BORDER_GLOW_KEYS):
            values = self._sample_resource_values() if self.overlay_test_mode else self._values()
        cache = self._overlay_cache
        canvas = cache.get("canvases", {}).get("bars")
        glow = _animate_resource_glows(canvas, cache["bars"], values, self.settings, phase)
        textures = _animate_resource_textures(canvas, cache["bars"], time.monotonic())
        return glow or textures

    def _values(self):
        stale_after = max(2.5, float(self.settings.get("poll_delay", DEFAULT_POLL_DELAY)) * 3.5)
        now = time.monotonic()
        values = {}
        for name, stat in self.stats.items():
            if stat.cur is None or stat.max is None or stat.last_good <= 0 or now - stat.last_good > stale_after:
                values[name] = (None, None)
            else: values[name] = (stat.cur, stat.max)
        return values


    def _render_overlay_inplace(self, monitor, effect_views, hidden_bars):
        canvas = self.overlay_canvas
        if canvas is None:
            return
        cache = self._overlay_cache
        ui_key = (self._ui_dirty_counter, monitor["width"], monitor["height"], hidden_bars)
        appearance_changed = cache["ui_key"] != ui_key
        if appearance_changed:
            cache["ui_key"] = ui_key
            sx, sy, bars, slots, effects, charms, flasks, exerted_bars, bounds = self._overlay_scene(monitor, hidden_bars)
            left, top, width, height = bounds
            cfg = self.settings["skills"]
            flask_cfg = self.settings["flasks"]
            visible_slots = [slot for slot in cfg["slots"] if slot["id"] in slots]
            wings = divinity_wing_layout(self.settings, bars, sx, sy)
            plan = _overlay_layer_plan(self.settings)
            exerted_sig = tuple(
                (k, tuple(sorted(exerted_counter_config(self.settings, k).items())))
                for k, _ in active_warcry_skills(self.settings)
            )
            layout_sig = (
                plan,
                sx, sy, left, top, width, height, tuple(bars.items()), tuple(slots.items()), tuple(effects.items()),
                tuple(charms.items()), tuple(flasks.items()), tuple(exerted_bars.items()), exerted_sig,
                flask_cfg.get("border"), flask_cfg.get("show_text"),
                flask_cfg.get("orientation"),
                wings,
                tuple(overlay_theme(self.settings, module) for module in OVERLAY_THEME_MODULES),
                self.settings["show_text"], self.settings["low_life"], self.settings["low_mana"],
                tuple(self.settings["colors"].items()),
                tuple(tuple(self.settings["bar_styles"][name].items()) for name in bars),
                cfg["cd_text_size"], cfg["cd_text_x"], cfg["cd_text_y"],
                tuple(cfg.get(field, DEFAULT_KEY_TEXT[field]) for field in DEFAULT_KEY_TEXT),
                tuple((group, kind,
                       *(self.settings[group][field] for field in TIMER_TEXT_RANGES),
                       self.settings[group].get("badge_opacity", DEFAULT_BADGE_OPACITY))
                      for group, kind in effect_bars(self.settings)),
                tuple((s["id"], s["key"], s["name"], s["icon"]) for s in visible_slots),
            )
            if cache["layout_sig"] != layout_sig:
                canvases = cache["canvases"] = self._sync_overlay_surfaces(plan)
                self._set_overlay_bounds(monitor, sx, sy, bounds)
                static_shapes = cache["shape_static"] = {canvas: [] for _, canvas in self._overlay_surfaces}
                for canvas in static_shapes:
                    canvas.delete("all")
                cache["layout_sig"] = layout_sig
                cache["bars"], cache["skills"], cache["exerted"], cache["effects"] = {}, {}, {}, {}
                cache["linux_shapes"] = {}
                bar_canvas = canvases.get("bars")
                if bar_canvas is not None:
                    _draw_divinity_wings(bar_canvas, wings, -left, -top)
                    static_shapes[bar_canvas].extend((wx - left, wy - top, ww, wh) for _, (wx, wy, ww, wh) in wings)
                    for name, (x, y, w, h) in bars.items():
                        rect = x - left, y - top, w, h
                        cache["bars"][name] = _create_resource_bar(bar_canvas, name, rect, self.settings, sx, sy)
                        text_size = round(self.settings["bar_styles"][name]["size"] * sy)
                        pad = max(0, math.ceil((text_size * 1.4 - h) / 2)) if self.settings["show_text"] else 0
                        static_shapes[bar_canvas].append((rect[0], rect[1] - pad, rect[2], rect[3] + 2 * pad))
                skill_canvas = canvases.get("skills")
                for slot in visible_slots:
                    x, y, w, h = slots[slot["id"]]
                    rect = x - left, y - top, w, h
                    cache["skills"][slot["id"]] = self._create_skill_slot(skill_canvas, slot, rect)
                    static_shapes[skill_canvas].append(rect)
                    slot_name = slot.get("name", "")
                    if is_warcry_skill(slot_name) and exerted_counter_config(self.settings, slot_name)["mode"] == "Number":
                        num_h = max(12, round(h * 0.44))
                        static_shapes[skill_canvas].append((rect[0], rect[1] - num_h, rect[2], num_h))
                if skill_canvas is not None:
                    for key, (x, y, w, h) in exerted_bars.items():
                        rect = x - left, y - top, w, h
                        cache["exerted"][key] = self._create_exerted_bar(skill_canvas, key[8:], rect, self.settings, sx, sy)
                        static_shapes[skill_canvas].append(rect)
                effect_modules = cache["effect_modules"] = {}
                for slot, (x, y, w, h) in effects.items():
                    module = self._effect_module(slot)
                    info = self._create_effect_slot(canvases[module], (x - left, y - top, w, h), slot)
                    cache["effects"][slot] = info
                    effect_modules.setdefault(module, {})[slot] = info
                utility_canvas = canvases.get("utility")
                cache["charms"] = self._create_charm_slots(utility_canvas, charms, -left, -top)
                cache["flasks"] = self._create_flask_bars(utility_canvas, flasks, -left, -top, sx, sy)
                cache["shape_charms"] = tuple((x - left, y - top, w, h) for x, y, w, h in charms.values())
                cache["shape_flasks"] = tuple(
                    (flasks[key][0] - left, flasks[key][1] - top, flasks[key][2], flasks[key][3])
                    for key in FLASK_SLOT_KEYS.values() if key in flasks
                )
                for canvas in static_shapes:
                    canvas.tag_raise("cooldown_text")
                    canvas.tag_raise("exerted_number")
                    canvas.tag_raise("effect_timer")

        canvases = cache["canvases"]
        if appearance_changed or cache["last_stats_ver"] != self._stats_version or self.overlay_test_mode:
            cache["last_stats_ver"] = self._stats_version
            values = self._sample_resource_values() if self.overlay_test_mode else self._values()
            for name, info in cache["bars"].items():
                _update_resource_bar(canvases["bars"], name, info, values, self.settings)

        now = time.monotonic()
        exerted_by_skill, exerted_by_slot = (
            self._sample_exerted_counts() if self.overlay_test_mode else self._live_exerted_counts()
        )
        skill_canvas = canvases.get("skills")
        perf_mon = getattr(self, "perf_monitor", None)
        rendered_cooldowns = {}
        for slot in self.settings["skills"]["slots"]:
            info = cache["skills"].get(slot["id"])
            if info is not None and skill_canvas is not None:
                view = self._sample_cooldown(slot, now) if self.overlay_test_mode else self._slot_cd_view(slot, now)
                count = None if self.overlay_test_mode else self._slot_ammo_count(slot)
                dimmed = False if self.overlay_test_mode else self._glory_dimmed(slot["id"])
                slot_name = slot.get("name", "")
                show_num = is_warcry_skill(slot_name) and exerted_counter_config(self.settings, slot_name)["mode"] == "Number"
                ex_val = exerted_by_slot.get(slot["id"]) if show_num else None
                self._update_skill_slot(skill_canvas, info, view, count, dimmed=dimmed,
                                        glow_style=self._skill_glow_style(slot), exerted=ex_val)
                if perf_mon is not None and view and not self.overlay_test_mode:
                    swipe, text, glow = view
                    rendered_cooldowns[slot["id"]] = [bool(swipe), bool(text), bool(glow)]
        previous_cooldowns = getattr(self, "_last_rendered_cooldowns", {})
        if perf_mon is not None and rendered_cooldowns != previous_cooldowns:
            self._last_rendered_cooldowns = rendered_cooldowns
            perf_mon.record_event("skill_render", "Rendered cooldown indicators changed",
                                  slots=rendered_cooldowns, cleared=sorted(previous_cooldowns.keys() - rendered_cooldowns.keys()))
        if skill_canvas is not None:
            for key, info in cache.get("exerted", {}).items():
                self._update_exerted_bar(skill_canvas, info, exerted_by_skill.get(key[8:], 0))
        for module, items in cache["effect_modules"].items():
            self._update_effect_slots(canvases[module], items, effect_views)
        charm_views = sample_charms() if self.overlay_test_mode else self._charm_views
        flask_views = sample_flasks() if self.overlay_test_mode else self._flask_views
        utility_canvas = canvases.get("utility")
        self._update_charm_slots(utility_canvas, cache["charms"], charm_views)
        self._update_flask_bars(utility_canvas, cache["flasks"], flask_views)

        if sys.platform != "win32":
            shapes = {canvas: list(rects) for canvas, rects in cache["shape_static"].items()}
            for slot, _ in effect_views:
                if slot in cache["effects"]:
                    shapes[canvases[self._effect_module(slot)]].append(cache["effects"][slot]["rect"])
            if utility_canvas is not None:
                shapes[utility_canvas].extend(
                    rect for rect, view in zip(cache["shape_charms"], charm_views) if view is not None
                )
                shapes[utility_canvas].extend(
                    rect for rect, view in zip(cache["shape_flasks"], flask_views) if view is not None
                )
            for window, canvas in self._overlay_surfaces:
                shape = tuple(shapes[canvas])
                if shape != cache["linux_shapes"].get(canvas):
                    cache["linux_shapes"][canvas] = shape
                    set_linux_overlay_shape(window, shape)

    def _slot_ammo_count(self, slot):
        # Bright strokes in Fortifying Cry's icon can resemble an outlined ammo count.
        if _skill_name_key(slot.get("name", "")) == "fortifying cry":
            return None
        return self._skill_counts.get(slot["id"])
