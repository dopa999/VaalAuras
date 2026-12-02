"""Default settings, HUD geometry constants, and asset locations."""

import math
import os
import re
import sys

from va_assets import (
    asset_join,
    asset_uri,
    list_packed_dir,
    read_asset_text,
    resolve_asset,
    resolve_asset_dir,
)
from va_debuff_rules import DEBUFF_SLOTS, DEFAULT_DEBUFF_GLOW, DEFAULT_EFFECT_SLOT_COUNT
from va_hotkeys import DEFAULT_HOTKEYS


REFERENCE_SIZE = (1920, 1080)
# Resource-text scan windows measured from the supplied full-HUD 1080p reference.
# The 16:9 reference was displayed downscaled; these coordinates are converted back
# to the application's 1920x1080 reference space. Keep the scan bands tight so the
# detector does not waste time on unrelated bottom-HUD artwork.
LEGACY_DEFAULT_SEARCH = {
    "left": (24, 690, 430, 900),
    "right": (1490, 690, 1896, 900),
}
SEARCH = {
    "left": (38, 784, 220, 873),
    "right": (1725, 784, 1920, 918),
}

# Permanent starter anchors for the six native PoE2 resource readouts.
# Coordinates are in 1920x1080 reference space and cover only the numeric glyphs,
# not the nearby Life/Shield/Ward/Mana/Spirit/Rage labels. Saved user-learned anchors
# take precedence over these defaults on a per-resource basis.
DEFAULT_RESOURCE_ANCHORS = {
    "life": {
        "box": [112.0, 797.0, 210.0, 813.0], "xc": 161.0, "yc": 805.0,
        "glyph_h": 13.5, "halo_score": 0.85, "hits": 0, "locked": False, "reference": True,
    },
    "shield": {
        "box": [136.0, 823.0, 210.0, 839.0], "xc": 173.0, "yc": 831.0,
        "glyph_h": 13.5, "halo_score": 0.85, "hits": 0, "locked": False, "reference": True,
    },
    "ward": {
        "box": [146.0, 849.0, 210.0, 865.0], "xc": 178.0, "yc": 857.0,
        "glyph_h": 13.5, "halo_score": 0.85, "hits": 0, "locked": False, "reference": True,
    },
    "mana": {
        "box": [1826.0, 797.0, 1865.0, 813.0], "xc": 1845.5, "yc": 805.0,
        "glyph_h": 13.5, "halo_score": 0.85, "hits": 0, "locked": False, "reference": True,
    },
    "spirit": {
        "box": [1790.0, 823.0, 1865.0, 839.0], "xc": 1827.5, "yc": 831.0,
        "glyph_h": 13.5, "halo_score": 0.85, "hits": 0, "locked": False, "reference": True,
    },
    "rage": {
        "box": [1826.0, 849.0, 1865.0, 865.0], "xc": 1845.5, "yc": 857.0,
        "glyph_h": 13.5, "halo_score": 0.85, "hits": 0, "locked": False, "reference": True,
    },
}
STAT_NAMES = ("life", "shield", "ward", "mana", "spirit", "rage", "darkness")
RESOURCE_ORNAMENT_BARS = ("life", "mana")
RESOURCE_BORDER_GLOW_KEYS = tuple(f"{name}_low_glow" for name in RESOURCE_ORNAMENT_BARS)
RESOURCE_CONDITIONAL_COLOR_KEYS = (
    "show_low_life_color", "show_low_mana_color", "show_full_rage_color", "show_full_darkness_color",
)
REQUIRED = ("life", "shield", "ward", "mana", "rage")
SIDE_ORDER = {
    "left": ("life", "shield", "ward"),
    "right": ("mana", "spirit", "rage", "darkness"),
}
BAR_HEIGHTS = {
    "life": 25, "mana": 25,
    "ward": 15, "shield": 15, "spirit": 15, "rage": 15, "darkness": 15,
}
BAR_LABELS = {
    "life": "Health", "shield": "Shield", "ward": "Ward",
    "mana": "Mana", "spirit": "Spirit", "rage": "Rage", "darkness": "Darkness",
}
BAR_COLORS = {
    "life": "#d34f49", "shield": "#55a9ed", "ward": "#a58bd2",
    "mana": "#536fe0", "spirit": "#9a9baa", "rage": "#e6a34a", "darkness": "#8952a7",
}

BAR_W = 250
BAR_GAP_Y = 2
LAYOUT_GRID = 4
DOCK_GAP = 4
CONTROL_MASK = 0x0004
MAX_RESOURCE_VALUE = 999_999_999
BAR_HEIGHT_RANGE = (10, 80)
BAR_WIDTH_RANGE = (0, 1920)
BAR_TEXT_FORMATS = ("Values", "Percentage", "Both")
BAR_TEXT_ANCHORS = {"Left": "w", "Middle": "center", "Right": "e"}
OVERFLOW_COLORS = {"life": "#cb170f", "mana": "#00b0ff"}
OVERFLOW_TEXTURES = ("Solid", "Still Flow", "Flowing")
DEFAULT_OVERFLOW_TEXTURE = "Flowing"
DEFAULT_FILL_TEXTURES = {"life": "Currents", "shield": "Filaments", "mana": "Nebula"}
FILL_TEXTURES = ("Solid", *DEFAULT_FILL_TEXTURES.values())
BAR_STYLE = {"border": "Square", "font": "Segoe UI", "size": 0, "fixed_width": 0}
MIXED_VALUE = "Mixed"
SAMPLE_VALUES = {
    "life": (1872, 2450), "shield": (386, 620), "ward": (98, 160),
    "mana": (347, 580), "spirit": (72, 100), "rage": (26, 40), "darkness": (820, 1100),
}

DEFAULT_SKILL_REGIONS = {
    # Skill artwork bounds in 1920x1080 reference coordinates.
    "Q":   [1434, 1021, 1476, 1063],
    "E":   [1486, 1021, 1528, 1063],
    "R":   [1537, 1021, 1579, 1063],
    "T":   [1589, 1021, 1631, 1063],
    "F":   [1640, 1021, 1682, 1063],
    "LMB": [1535, 955, 1577, 997],
    "MMB": [1587, 955, 1629, 997],
    "RMB": [1639, 955, 1681, 997],
}
LEGACY_V18_SKILL_REGIONS = {
    "Q":   [1436, 1013, 1478, 1055],
    "E":   [1487, 1013, 1529, 1055],
    "R":   [1536, 1013, 1578, 1055],
    "T":   [1590, 1013, 1632, 1055],
    "F":   [1641, 1013, 1683, 1055],
    "LMB": [1531, 946, 1576, 991],
    "MMB": [1586, 946, 1631, 991],
    "RMB": [1639, 946, 1684, 991],
}
SKILL_REGION_ROWS = (("Q", "E", "R", "T", "F"), ("LMB", "MMB", "RMB"))

# Only used to migrate layouts saved before the compact skill regions.
LEGACY_SKILL_ZONE_SCALE = 0.88

DEFAULT_SKILL_SLOTS = [
    {"id": "slot_q",   "key": "Q",   "name": "", "icon": "", "row": 0, "detect_id": "Q",   "cooldown": 0.0, "enabled": True},
    {"id": "slot_e",   "key": "E",   "name": "", "icon": "", "row": 0, "detect_id": "E",   "cooldown": 0.0, "enabled": True},
    {"id": "slot_r",   "key": "R",   "name": "", "icon": "", "row": 0, "detect_id": "R",   "cooldown": 0.0, "enabled": True},
    {"id": "slot_t",   "key": "T",   "name": "", "icon": "", "row": 0, "detect_id": "T",   "cooldown": 0.0, "enabled": True},
    {"id": "slot_f",   "key": "F",   "name": "", "icon": "", "row": 0, "detect_id": "F",   "cooldown": 0.0, "enabled": True},
    {"id": "slot_lmb", "key": "LMB", "name": "", "icon": "", "row": 1, "detect_id": "LMB", "cooldown": 0.0, "enabled": True},
    {"id": "slot_mmb", "key": "MB4", "name": "", "icon": "", "row": 1, "detect_id": "MMB", "cooldown": 0.0, "enabled": True},
    {"id": "slot_rmb", "key": "RMB", "name": "", "icon": "", "row": 1, "detect_id": "RMB", "cooldown": 0.0, "enabled": True},
]

# Warcry skills (from https://poe2db.tw/us/Skill_Gems using the 'Warcry' filter).
WARCRY_SKILLS = (
    "Ancestral Cry",
    "Arctic Howl",
    "Ferocious Roar",
    "Fortifying Cry",
    "Infernal Cry",
    "Lunar Blessing",
    "Seismic Cry",
    "Skeletal Brute",
)
WARCRY_SKILL_KEYS = frozenset(name.casefold() for name in WARCRY_SKILLS)
EXERTED_DISPLAY_MODES = ("Bar", "Number", "Off")
EXERTED_SEGMENTS_RANGE = (1, 30)
EXERTED_WIDTH_RANGE = (0, 1920)
EXERTED_HEIGHT_RANGE = (4, 64)
DEFAULT_EXERTED_COLOR = "#e87a35"
EXERTED_BAR_COLORS = (DEFAULT_EXERTED_COLOR, "#a66bea", "#a6bc38", "#f4da42")
DEFAULT_EXERTED_COUNTER = {
    "mode": "Bar",
    "segments": 12,
    "width": 0,
    "height": 10,
}
_EXERTED_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def skill_name_key(name) -> str:
    return " ".join(str(name or "").replace("_", " ").split()).casefold()


def is_warcry_skill(name) -> bool:
    return skill_name_key(name) in WARCRY_SKILL_KEYS


def exerted_bar_key(name) -> str:
    return f"exerted:{skill_name_key(name)}"


def clean_exerted_counter(raw) -> dict:
    """Validate and normalize a single Warcry Exerted Attack Counter configuration."""
    cfg = dict(DEFAULT_EXERTED_COUNTER)
    if not isinstance(raw, dict):
        return cfg
    mode = raw.get("mode")
    if mode in EXERTED_DISPLAY_MODES:
        cfg["mode"] = mode
    for field, (low, high) in (
        ("segments", EXERTED_SEGMENTS_RANGE),
        ("width", EXERTED_WIDTH_RANGE),
        ("height", EXERTED_HEIGHT_RANGE),
    ):
        if field in raw:
            try:
                cfg[field] = max(low, min(high, int(raw[field])))
            except (TypeError, ValueError, OverflowError):
                pass
    color = raw.get("color")
    if isinstance(color, str) and _EXERTED_HEX_RE.match(color):
        cfg["color"] = color
    return cfg


def clean_exerted_counters(raw) -> dict:
    """Validate a mapping of warcry skill keys to Exerted Attack Counter configs."""
    if not isinstance(raw, dict):
        return {}
    cleaned = {}
    for key, value in raw.items():
        norm = skill_name_key(key)
        if norm in WARCRY_SKILL_KEYS:
            cleaned[norm] = clean_exerted_counter(value)
    return cleaned


def exerted_counter_config(settings, name) -> dict:
    key = skill_name_key(name)
    counters = settings.get("skills", {}).get("exerted_counters", {})
    if isinstance(counters, dict):
        raw = counters.get(key)
        if raw is None:
            for k, v in tuple(counters.items()):
                if skill_name_key(k) == key:
                    raw = v
                    break
        if isinstance(raw, dict):
            return clean_exerted_counter(raw)
    return dict(DEFAULT_EXERTED_COUNTER)


def active_warcry_skills(settings) -> list[tuple[str, str]]:
    """Return ordered deduplicated (skill_key, display_name) pairs for enabled Warcry slots."""
    seen = set()
    result = []
    for slot in settings.get("skills", {}).get("slots", ()):
        if not slot.get("enabled", True):
            continue
        name = str(slot.get("name", "")).strip()
        key = skill_name_key(name)
        if key in WARCRY_SKILL_KEYS and key not in seen:
            seen.add(key)
            result.append((key, name))
    return result


def exerted_bar_configs(settings) -> dict:
    """Resolve fill defaults in the same order the exerted bars are placed."""
    bars = {}
    for key, _ in active_warcry_skills(settings):
        config = exerted_counter_config(settings, key)
        if config["mode"] == "Bar":
            config.setdefault("color", EXERTED_BAR_COLORS[len(bars) % len(EXERTED_BAR_COLORS)])
            bars[key] = config
    return bars


DEBUFF_SLOT_SIZE = 40
DEBUFF_SLOT_GAP = 1
DEFAULT_EFFECT_ICONS_PER_ROW = 4
EFFECT_BAR_OFFSET = 6
DEBUFF_LAYOUT_RANGES = {
    "slot_count": (1, len(DEBUFF_SLOTS)), "icons_per_row": (1, len(DEBUFF_SLOTS)),
    "slot_size": (24, 96), "column_gap": (0, 32), "row_gap": (0, 32),
}
EFFECT_SCAN_INTERVAL = 0.15
EFFECT_CAPTURE_PROBE_INTERVAL = 4.0
RESOURCE_MAX_CONFIRM_WINDOW = 0.45
RESOURCE_MAX_RECHECK_INTERVAL = 0.08
RESOURCE_LABEL_CHECK_INTERVAL = 2.0
EFFECT_GROUPS = ("debuffs", "buffs")
CUSTOM_EFFECT_BARS_PER_KIND = 3
CUSTOM_EFFECT_BARS = tuple(f"effect_bar_{n}" for n in range(1, 2 * CUSTOM_EFFECT_BARS_PER_KIND + 1))
EFFECT_SLOT_KEYS = {
    "debuffs": {slot: slot for slot in DEBUFF_SLOTS},
    "buffs": {slot: f"buff_{slot}" for slot in DEBUFF_SLOTS},
    **{group: {slot: f"{group}:{slot}" for slot in DEBUFF_SLOTS} for group in CUSTOM_EFFECT_BARS},
}
EFFECT_SLOT_GROUPS = {key: (group, slot) for group, keys in EFFECT_SLOT_KEYS.items() for slot, key in keys.items()}
CUSTOM_EFFECT_SLOT_KEYS = frozenset(key for group in CUSTOM_EFFECT_BARS for key in EFFECT_SLOT_KEYS[group].values())
CHARM_SLOT_COUNT = 3
CHARM_SLOT_KEYS = {str(slot): f"charm_{slot}" for slot in range(1, CHARM_SLOT_COUNT + 1)}
CHARM_LAYOUT_RANGES = {"slot_size": (24, 96), "gap": (0, 32)}
FLASK_SLOT_COUNT = 2
FLASK_SLOT_KEYS = {"life": "flask_life", "mana": "flask_mana"}
FLASK_LABELS = {"flask_life": "Life Flask", "flask_mana": "Mana Flask"}
FLASK_ORIENTATIONS = ("Vertical", "Horizontal")
FLASK_LAYOUT_RANGES = {"width": (8, 64), "height": (24, 180), "gap": (0, 32)}
ICON_SLOT_KEYS = {**EFFECT_SLOT_KEYS, "charms": CHARM_SLOT_KEYS, "flasks": FLASK_SLOT_KEYS}
ICON_SLOT_GROUPS = {key: (group, slot) for group, keys in ICON_SLOT_KEYS.items() for slot, key in keys.items()}
EFFECT_GLOW_COLORS = {"debuffs": DEFAULT_DEBUFF_GLOW, "buffs": "#65d889"}
TIMER_TEXT_RANGES = {"cd_text_size": (0, 48), "cd_text_x": (-48, 48), "cd_text_y": (-48, 48)}
DEFAULT_TIMER_TEXT = {"show_cd_text": True, **dict.fromkeys(TIMER_TEXT_RANGES, 0)}
KEY_TEXT_ANCHORS = ("Bottom", "Top", "Top-left", "Top-right", "Bottom-left", "Bottom-right", "Center")
KEY_TEXT_RANGES = {"key_text_size": (0, 32), "key_text_x": (-48, 48), "key_text_y": (-48, 48)}
DEFAULT_KEY_TEXT = {"show_key_text": True, "key_text_anchor": "Bottom", **dict.fromkeys(KEY_TEXT_RANGES, 0)}
BADGE_OPACITY_RANGE = (0, 100)
DEFAULT_BADGE_OPACITY = 100
EFFECT_DISPLAY_CHOICES = {"Automatic": "", **{f"Slot {slot}": slot for slot in DEBUFF_SLOTS}, "Hidden": "hidden"}
OVERLAY_GRAPHICS = ("Vaal", "Divinity", "Abyssal", "Kalguuran", "Modern")
OVERLAY_ALPHA_MODULES = ("bars", "skills", "buffs", "debuffs", "utility")
OVERLAY_THEME_MODULES = ("bars", "skills", "buffs", "debuffs", "charms", "flasks")
LAYOUT_CONFIG_MODULES = (*OVERLAY_ALPHA_MODULES, "sounds")
DEFAULT_LAYOUT_SPECIFIC_CONFIG = {module: False for module in LAYOUT_CONFIG_MODULES}
APP_THEMES = OVERLAY_GRAPHICS
DEFAULT_OVERLAY_THEME = "Vaal"
APP_VERSION = "1.0.6-beta"
DEFAULT_APP_THEME = "Vaal"

DEFAULT_POLL_DELAY = 0.02
FOREGROUND_POLL_INTERVAL = 0.025
DETECTION_SYSTEM_CUDA = "CUDA NVIDIA"
DETECTION_SYSTEM_ROCM = "ROCm AMD"
DETECTION_SYSTEM_DIRECTML = "DirectML"
DETECTION_SYSTEMS = (DETECTION_SYSTEM_CUDA, DETECTION_SYSTEM_ROCM, DETECTION_SYSTEM_DIRECTML)
_LEGACY_DETECTION_SYSTEMS = {
    "CUDA": DETECTION_SYSTEM_CUDA,
    "ROCm": DETECTION_SYSTEM_ROCM,
    "ROCm/HIP": DETECTION_SYSTEM_ROCM,
    "HIP": DETECTION_SYSTEM_ROCM,
}


def normalize_detection_system(value) -> str:
    """Map current or legacy detection system names to canonical labels."""
    if value in DETECTION_SYSTEMS:
        return value
    return _LEGACY_DETECTION_SYSTEMS.get(value, "")


def available_detection_systems(platform: str | None = None, gpus=None) -> tuple[str, ...]:
    """Return detection systems available on the platform for the detected GPUs."""
    target = sys.platform if platform is None else platform
    if target != "win32":
        return (DETECTION_SYSTEM_CUDA, DETECTION_SYSTEM_ROCM)
    if gpus and any(getattr(gpu, "vendor", None) == "NVIDIA" or getattr(gpu, "supports_cuda", False) for gpu in gpus):
        return (DETECTION_SYSTEM_CUDA, DETECTION_SYSTEM_DIRECTML)
    return DETECTION_SYSTEMS


DEFAULT_SETTINGS = {
    "config_version": 19,
    "hotkeys": DEFAULT_HOTKEYS.copy(),
    "detection_system": "",
    "gpu_device": "",
    "show_text": True,
    "app_theme": DEFAULT_APP_THEME,
    "skipped_update_version": "",
    "last_manual_update_check": 0.0,
    "overlay_graphics": DEFAULT_OVERLAY_THEME,
    "overlay_themes": {},
    "perf_monitor": {
        "enabled": False,
        "show_overlay": False,
        "overlay_position": "Top-Right",
        "unit": "ms",
    },
    "show_divinity_wings": False,
    "preview_snap": True,
    "show_charms": True,
    "charms": {"slot_size": 38, "gap": 1, "positions": {}},
    "show_flasks": True,
    "flasks": {"width": 21, "height": 51, "gap": 1, "border": "Square",
               "orientation": "Horizontal", "show_text": False, "positions": {}},
    "overlay_alpha": dict.fromkeys(OVERLAY_ALPHA_MODULES, 100),
    "show_overlay_in_hideouts": False,
    "remembered_locations": {name: dict(anchor) for name, anchor in DEFAULT_RESOURCE_ANCHORS.items()},
    "ocr_tuning": {
        "use_spatial_memory": True,
        "chroma_reject": 0.68,
        "corridor_margin": 0.52,
        "halo_weight": 0.45,
    },
    "gap": 280,
    "center_x": 960,
    "frame_y": 600,
    "low_life": 0.35,
    **dict.fromkeys(RESOURCE_CONDITIONAL_COLOR_KEYS, True),
    "low_mana": 0.35,
    **dict.fromkeys(RESOURCE_BORDER_GLOW_KEYS, False),
    "sound_alerts": {},
    "poll_delay": DEFAULT_POLL_DELAY,
    "monitor": 1,
    "search_zones": {key: list(value) for key, value in SEARCH.items()},
    "bar_visibility": {
        "life": True, "shield": True, "ward": True,
        "mana": True, "rage": True, "spirit": True, "darkness": True,
    },
    "bar_order_left": ["ward", "shield", "life"],
    "bar_order_right": ["rage", "darkness", "spirit", "mana"],
    "bar_styles": {
        name: dict(BAR_STYLE, height=BAR_HEIGHTS[name], text_format="Values",
                   fill_texture=DEFAULT_FILL_TEXTURES.get(name, "Solid"),
                   text_alignment="Right" if name in SIDE_ORDER["left"] else "Left",
                   **({"overflow_color": OVERFLOW_COLORS[name], "overflow_texture": DEFAULT_OVERFLOW_TEXTURE}
                      if name in OVERFLOW_COLORS else {}))
        for name in STAT_NAMES
    },
    "bar_positions": {"life": {"x": -363, "y": 32}},
    "layout_anchors": {
        **{key: {"primary": {"target": "screen", "edge": "center", "x": x, "y": y}} for key, (x, y) in {
            "buff_1": (-343.0, 39.0),
            "charm_1": (-344.0, 137.0),
            "flask_life": (-138.5, 49.0),
            "1": (343.0, 39.0),
            "row:1": (0.0, 127.0),
            "ward": (-238.0, 67.5),
            "shield": (-238.0, 83.5),
            "rage": (238.0, 67.5),
            "darkness": (238.0, 125.5),
            "spirit": (238.0, 83.5),
            "mana": (238.0, 104.5),
            "exerted:infernal cry": (0.0, 54.0),
            "exerted:fortifying cry": (0.0, 43.0),
        }.items()},
        "flask_mana": {
            "primary": {"target": "exerted:infernal cry", "edge": "right", "x": 1.0, "y": -5.5},
            "fallback": {"target": "screen", "edge": "center", "x": 137.5, "y": 54.5},
            "snap_x": {"target": "exerted:fortifying cry", "edge": "right"},
            "snap_y": {"target": "rage", "edge": "above"},
        },
        "buff_4": {
            "primary": {"target": "screen", "edge": "center", "x": -220.0, "y": 39.0},
            "snap_x": {"target": "buff_3", "edge": "right"},
            "snap_y": {"target": "ward", "edge": "above"},
        },
    },
    "layout_presets": {},
    "layout_specific_config": dict(DEFAULT_LAYOUT_SPECIFIC_CONFIG),
    "colors": {
        "life": BAR_COLORS["life"], "life_low": "#ff6b45", "life_low_glow": "#ff534f",
        "shield": BAR_COLORS["shield"], "ward": BAR_COLORS["ward"],
        "mana": BAR_COLORS["mana"], "mana_low": "#62c9ff", "mana_low_glow": "#50b0ff",
        "spirit": BAR_COLORS["spirit"],
        "rage": BAR_COLORS["rage"], "rage_full": "#ffd165",
        "darkness": BAR_COLORS["darkness"], "darkness_full": "#ca87ff",
        "flask_life": "#c83b35", "flask_mana": "#3868e8",
        "bg": "#17151c", "line": "#09080c", "early_glow": "#ffba3c",
    },
    "skills": {
        "enabled": True,
        "separate_slots": False,
        "slot_size": 44,
        "gap": 1,
        **DEFAULT_TIMER_TEXT,
        **DEFAULT_KEY_TEXT,
        "cd_whole_seconds": False,
        "show_early_glow": False,
        "auto_identify": True,
        "detect_regions": {k: list(v) for k, v in DEFAULT_SKILL_REGIONS.items()},
        "slots": [dict(s, dynamic_cd=False, show_early_glow=False) for s in DEFAULT_SKILL_SLOTS],
        "exerted_counters": {},
    },
    "debuffs": {
        "enabled": True, "show_swipe": True, "positions": {},
        **DEFAULT_TIMER_TEXT,
        "badge_opacity": DEFAULT_BADGE_OPACITY,
        "slot_count": DEFAULT_EFFECT_SLOT_COUNT, "icons_per_row": DEFAULT_EFFECT_ICONS_PER_ROW,
        "slot_size": DEBUFF_SLOT_SIZE, "column_gap": DEBUFF_SLOT_GAP, "row_gap": DEBUFF_SLOT_GAP,
        "show_unconfigured": True, "rules": {},
    },
    "buffs": {
        "enabled": True, "show_swipe": True, "positions": {},
        **DEFAULT_TIMER_TEXT,
        "badge_opacity": DEFAULT_BADGE_OPACITY,
        "slot_count": DEFAULT_EFFECT_SLOT_COUNT, "icons_per_row": DEFAULT_EFFECT_ICONS_PER_ROW,
        "slot_size": DEBUFF_SLOT_SIZE, "column_gap": DEBUFF_SLOT_GAP, "row_gap": DEBUFF_SLOT_GAP,
        "show_unconfigured": True, "rules": {},
    },
}


def clean_resource_textures(style, name):
    """Validate resource textures and migrate legacy overflow settings."""
    result = {}
    fill = style.get("fill_texture")
    if fill == "Animated Orb":
        fill = DEFAULT_FILL_TEXTURES.get(name, "Solid")
    if fill in FILL_TEXTURES:
        result["fill_texture"] = fill
    if name not in OVERFLOW_COLORS:
        return result
    legacy = style.get("overflow_colors")
    color = style.get("overflow_color", legacy.get("1") if isinstance(legacy, dict) else None)
    if isinstance(color, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        result["overflow_color"] = color.lower()
    texture = style.get("overflow_texture")
    if texture == "Animated Facets":
        texture = "Flowing"
    elif texture == "Faceted":
        texture = "Still Flow"
    if texture in OVERFLOW_TEXTURES:
        result["overflow_texture"] = texture
    return result


def overlay_theme(settings, module, *, available=OVERLAY_GRAPHICS):
    """Resolve a module theme, including the shared setting in older configs."""
    fallback = DEFAULT_OVERLAY_THEME if DEFAULT_OVERLAY_THEME in available else available[0]
    theme = settings.get("overlay_themes", {}).get(module, settings.get("overlay_graphics", fallback))
    return theme if theme in available else fallback


def app_theme_name(settings):
    """Resolve the active application UI theme name."""
    theme = settings.get("app_theme", DEFAULT_APP_THEME) if isinstance(settings, dict) else DEFAULT_APP_THEME
    return theme if theme in APP_THEMES else DEFAULT_APP_THEME


def new_effect_bar(kind=""):
    return {**DEFAULT_SETTINGS["buffs"], "kind": kind, "enabled": bool(kind),
            "show_unconfigured": False, "positions": {}, "rules": {}}


def available_custom_effect_bar(settings, kind):
    kinds = [settings[group]["kind"] for group in CUSTOM_EFFECT_BARS]
    if kinds.count(kind) < CUSTOM_EFFECT_BARS_PER_KIND and "" in kinds:
        return CUSTOM_EFFECT_BARS[kinds.index("")]
    return None


DEFAULT_SETTINGS.update({group: new_effect_bar() for group in CUSTOM_EFFECT_BARS})


def effect_bars(settings, kind=None, *, include_custom=True):
    for group in EFFECT_GROUPS:
        if kind is None or kind == group:
            yield group, group
    if not include_custom:
        return
    for group in CUSTOM_EFFECT_BARS:
        source = settings.get(group, {}).get("kind")
        if source in EFFECT_GROUPS and (kind is None or source == kind):
            yield group, source


def effect_bar_label(group, kind):
    if group == kind:
        return f"Default {kind}"
    return f"{kind[:-1].title()} bar {CUSTOM_EFFECT_BARS.index(group) + 1}"


def effect_capture_enabled(settings, kind, *, include_custom=True):
    return any(settings[group]["enabled"] for group, _ in effect_bars(settings, kind, include_custom=include_custom))


CD_SWIPE_STEPS = 96     # angular resolution of the cooldown swipe
CD_SWIPE_ALPHA = 175    # darkness of the swipe wedge (0-255)
CD_SCAN_SECTORS = 48
CD_SAMPLE_RADII = (0.63, 0.73, 0.82, 0.90)
CD_BRIGHTNESS_CAP = 185.0
CD_MIN_READY_BRIGHTNESS = 12.0
CD_FALLBACK_THRESHOLD = 0.72
CD_GLOW_SECONDS = 1.4
CD_GLOW_FRAME_SECONDS = 1 / 30
CD_GLOW_FRAMES = math.ceil(CD_GLOW_SECONDS / CD_GLOW_FRAME_SECONDS)

def _resolve_app_dir(module_file: str | None = None) -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    path = os.path.dirname(os.path.abspath(module_file or __file__))
    # When running from a compiled .pyz archive (e.g. ...\app\vaalauras.pyz\va_config.pyc),
    # walk up past the archive file so APP_DIR resolves to the containing app folder.
    while path and not os.path.isdir(path):
        parent = os.path.dirname(path)
        if parent == path:
            break
        path = parent
    if os.path.basename(path) == "va_source" and os.path.isfile(os.path.join(path, "va_bars.py")):
        return os.path.dirname(path)
    return path


APP_DIR = _resolve_app_dir()
SETTINGS_PATH = os.path.join(APP_DIR, "va_settings.json")
DATA_DIR = getattr(sys, "_MEIPASS", APP_DIR)
ABILITIES_PATH = resolve_asset("abilities.txt", APP_DIR, DATA_DIR) or os.path.join(DATA_DIR, "abilities.txt")
_BUNDLED_ICON_FOLDER = "va_assets/va_skill_icons"
BUNDLED_ICON_DIRS = tuple(dict.fromkeys((
    os.path.join(APP_DIR, _BUNDLED_ICON_FOLDER),
    os.path.join(DATA_DIR, _BUNDLED_ICON_FOLDER),
    *((asset_uri(_BUNDLED_ICON_FOLDER),) if list_packed_dir(_BUNDLED_ICON_FOLDER) else ()),
)))
LEGACY_ICON_DIR = os.path.join(APP_DIR, "skill_icons")
BUFF_ROOT = resolve_asset_dir("va_assets/va_player_buffs", APP_DIR, DATA_DIR)
DEBUFF_ICON_DIR = resolve_asset_dir("va_assets/va_player_buffs/va_player_debuff_icons", APP_DIR, DATA_DIR)
DEBUFF_LIST_PATH = (
    resolve_asset("va_assets/va_player_buffs/player_debuffs.txt", APP_DIR, DATA_DIR)
    or asset_join(BUFF_ROOT, "player_debuffs.txt")
)
EFFECT_CATALOGS = {
    "debuffs": (DEBUFF_ICON_DIR, DEBUFF_LIST_PATH),
    "buffs": (asset_join(BUFF_ROOT, "icons"), asset_join(BUFF_ROOT, "all_buffs.txt")),
}


def _read_buff_categories():
    categories = {}
    current = None
    try:
        for line in read_asset_text(asset_join(BUFF_ROOT, "buffs_by_category.txt"), encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line.startswith("[") and "]" in line:
                current = line[1:line.index("]")].replace("_", " ")
            elif line and current:
                categories.setdefault(line.replace("_", " "), []).append(current)
    except (OSError, ValueError):
        pass
    return categories
