"""Capture HUD layouts and apply them without changing detection settings."""

from copy import deepcopy
import math
import re

from va_config import (
    BAR_HEIGHT_RANGE, BAR_TEXT_ANCHORS, BAR_TEXT_FORMATS, BAR_WIDTH_RANGE,
    CHARM_LAYOUT_RANGES, DEBUFF_LAYOUT_RANGES, DEFAULT_BADGE_OPACITY, DEFAULT_KEY_TEXT,
    DEFAULT_EFFECT_ICONS_PER_ROW, DEFAULT_LAYOUT_SPECIFIC_CONFIG, DEFAULT_SETTINGS, DEFAULT_TIMER_TEXT, EFFECT_GROUPS,
    EFFECT_SLOT_KEYS, FLASK_LAYOUT_RANGES, LAYOUT_CONFIG_MODULES, OVERLAY_ALPHA_MODULES, RESOURCE_BORDER_GLOW_KEYS,
    RESOURCE_CONDITIONAL_COLOR_KEYS, STAT_NAMES,
    TIMER_TEXT_RANGES, CUSTOM_EFFECT_BARS, CUSTOM_EFFECT_SLOT_KEYS, clean_exerted_counters, clean_resource_textures,
    new_effect_bar,
)
from va_debuff_rules import normalize_debuff_rules
from va_effect_glow import GLOW_STYLES
from va_sound_alerts import normalize_sound_alerts


LAYOUT_SLOTS = tuple(str(number) for number in range(1, 11))
MAX_LAYOUT_NAME_LENGTH = 32
POSITION_FIELDS = ("gap", "center_x", "frame_y")
LAYOUT_FIELDS = (*POSITION_FIELDS, "bar_visibility", "bar_order_left", "bar_order_right",
                 "bar_positions", "layout_anchors")
BAR_SIZE_FIELDS = ("height", "fixed_width")
BAR_COLOR_KEYS = (*STAT_NAMES, *RESOURCE_BORDER_GLOW_KEYS, "life_low", "mana_low",
                  "rage_full", "darkness_full", "bg", "line")
FLASK_COLOR_KEYS = ("flask_life", "flask_mana")
SKILL_LAYOUT_FIELDS = (
    "enabled", "separate_slots", "slot_size", "gap",
    "cd_text_size", "cd_text_x", "cd_text_y",
    *DEFAULT_KEY_TEXT,
)
EFFECT_LAYOUT_FIELDS = ("positions", *DEBUFF_LAYOUT_RANGES, *DEFAULT_TIMER_TEXT, "badge_opacity")
EFFECT_CONFIG_FIELDS = ("enabled", "show_swipe", "show_unconfigured", "rules")
CHARM_LAYOUT_FIELDS = ("positions", *CHARM_LAYOUT_RANGES)
FLASK_LAYOUT_FIELDS = ("positions", "orientation", *FLASK_LAYOUT_RANGES)
SKILL_BINDING_FIELDS = ("key", "detect_id", "name", "icon", "cooldown", "dynamic_cd")
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def clean_layout_name(name) -> str:
    """Normalize a user-supplied layout slot name to a single clean line."""
    if not isinstance(name, str):
        return ""
    return " ".join(name.split())[:MAX_LAYOUT_NAME_LENGTH]


def layout_slot_label(slot, preset=None) -> str:
    """Return the display label for a saved or empty layout slot."""
    name = clean_layout_name(preset.get("name", "")) if isinstance(preset, dict) else ""
    return f"Slot {slot} · {name}" if name else f"Slot {slot}"


def _capture_module_config(settings, module, *, include_custom=True):
    if module in EFFECT_GROUPS:
        primary = settings[module]
        data = {
            "enabled": bool(primary.get("enabled", True)),
            "show_swipe": bool(primary.get("show_swipe", True)),
            "show_unconfigured": bool(primary.get("show_unconfigured", True)),
            "rules": normalize_debuff_rules(primary.get("rules")),
        }
        if include_custom:
            custom = {}
            for group in CUSTOM_EFFECT_BARS:
                bar = settings.get(group)
                if isinstance(bar, dict) and bar.get("kind") == module:
                    defaults = DEFAULT_SETTINGS[group]
                    custom[group] = {
                        "kind": module,
                        "enabled": bool(bar.get("enabled", True)),
                        "show_swipe": bool(bar.get("show_swipe", True)),
                        "rules": normalize_debuff_rules(bar.get("rules")),
                        **{field: bar.get(field, defaults[field]) for field in EFFECT_LAYOUT_FIELDS},
                    }
            data["custom_bars"] = custom
        return data
    if module == "skills":
        skills = settings["skills"]
        slots = []
        for slot in skills["slots"]:
            entry = {
                "id": slot["id"],
                "key": slot.get("key", ""),
                "detect_id": slot.get("detect_id", ""),
                "name": slot.get("name", ""),
                "icon": slot.get("icon", ""),
                "cooldown": float(slot.get("cooldown", 0.0) or 0.0),
                "dynamic_cd": slot.get("dynamic_cd", False),
                "row": int(slot.get("row", 0)),
                "enabled": bool(slot.get("enabled", True)),
                "show_early_glow": slot.get("glow_style") in GLOW_STYLES[1:],
            }
            if slot.get("glow_style") in GLOW_STYLES:
                entry["glow_style"] = slot["glow_style"]
            if slot.get("key_custom") is True:
                entry["key_custom"] = True
            slots.append(entry)
        return {
            "cd_whole_seconds": bool(skills.get("cd_whole_seconds", False)),
            "show_early_glow": False,
            "auto_identify": bool(skills.get("auto_identify", True)),
            "early_glow": settings["colors"].get("early_glow", DEFAULT_SETTINGS["colors"]["early_glow"]),
            "slots": slots,
            "exerted_counters": clean_exerted_counters(skills.get("exerted_counters")),
        }
    if module == "bars":
        return {
            "show_text": bool(settings.get("show_text", True)),
            "low_life": float(settings.get("low_life", DEFAULT_SETTINGS["low_life"])),
            **{key: settings.get(key, True) for key in RESOURCE_CONDITIONAL_COLOR_KEYS},
            "low_mana": float(settings.get("low_mana", DEFAULT_SETTINGS["low_mana"])),
            **{key: bool(settings.get(key)) for key in RESOURCE_BORDER_GLOW_KEYS},
            "show_divinity_wings": bool(settings.get("show_divinity_wings", True)),
            "bar_styles": deepcopy(settings["bar_styles"]),
            "colors": {k: settings["colors"][k] for k in BAR_COLOR_KEYS if k in settings["colors"]},
        }
    if module == "utility":
        return {
            "show_charms": bool(settings.get("show_charms", True)),
            "show_flasks": bool(settings.get("show_flasks", True)),
            "flask_border": settings["flasks"].get("border", DEFAULT_SETTINGS["flasks"]["border"]),
            "flask_show_text": bool(settings["flasks"].get("show_text", False)),
            "colors": {k: settings["colors"][k] for k in FLASK_COLOR_KEYS if k in settings["colors"]},
        }
    if module == "sounds":
        return {"sound_alerts": normalize_sound_alerts(settings.get("sound_alerts"))}
    return {}


def clean_module_configs(raw) -> dict:
    """Validate and normalize persisted per-module layout configs."""
    if not isinstance(raw, dict):
        return {}
    cleaned = {}
    for module in LAYOUT_CONFIG_MODULES:
        src = raw.get(module)
        if not isinstance(src, dict):
            continue
        if module in EFFECT_GROUPS:
            entry = {
                "enabled": bool(src.get("enabled", True)),
                "show_swipe": bool(src.get("show_swipe", True)),
                "show_unconfigured": bool(src.get("show_unconfigured", True)),
                "rules": normalize_debuff_rules(src.get("rules")),
            }
            raw_custom = src.get("custom_bars")
            if isinstance(raw_custom, dict):
                custom = {}
                for group, bar in raw_custom.items():
                    if group not in CUSTOM_EFFECT_BARS or not isinstance(bar, dict):
                        continue
                    defaults = new_effect_bar(module)
                    item = {
                        "kind": module,
                        "enabled": bool(bar.get("enabled", True)),
                        "show_swipe": bool(bar.get("show_swipe", True)),
                        "rules": normalize_debuff_rules(bar.get("rules")),
                        "positions": {},
                    }
                    if isinstance(bar.get("show_cd_text"), bool):
                        item["show_cd_text"] = bar["show_cd_text"]
                    else:
                        item["show_cd_text"] = defaults["show_cd_text"]
                    for field, (low, high) in (*DEBUFF_LAYOUT_RANGES.items(), *TIMER_TEXT_RANGES.items()):
                        try:
                            item[field] = max(low, min(high, int(bar.get(field, defaults[field]))))
                        except (TypeError, ValueError, OverflowError):
                            item[field] = defaults[field]
                    try:
                        item["badge_opacity"] = max(0, min(100, int(bar.get("badge_opacity", DEFAULT_BADGE_OPACITY))))
                    except (TypeError, ValueError, OverflowError):
                        item["badge_opacity"] = DEFAULT_BADGE_OPACITY
                    pos = bar.get("positions")
                    if isinstance(pos, dict):
                        for slot_key, coord in pos.items():
                            if isinstance(coord, dict) and "x" in coord and "y" in coord:
                                try:
                                    item["positions"][str(slot_key)] = {
                                        "x": max(-1920, min(1920, int(coord["x"]))),
                                        "y": max(-1080, min(1080, int(coord["y"]))),
                                    }
                                except (TypeError, ValueError, OverflowError):
                                    pass
                    custom[group] = item
                entry["custom_bars"] = custom
            cleaned[module] = entry
        elif module == "skills":
            entry = {
                "cd_whole_seconds": bool(src.get("cd_whole_seconds", False)),
                "show_early_glow": False,
                "auto_identify": bool(src.get("auto_identify", True)),
                "early_glow": (src["early_glow"] if isinstance(src.get("early_glow"), str)
                               and _HEX_COLOR_RE.match(src["early_glow"])
                               else DEFAULT_SETTINGS["colors"]["early_glow"]),
                "slots": [],
            }
            if isinstance(src.get("slots"), list):
                for s in src["slots"]:
                    if not isinstance(s, dict) or not isinstance(s.get("id"), str) or not s["id"]:
                        continue
                    try:
                        cd_val = float(s.get("cooldown", 0.0))
                    except (TypeError, ValueError):
                        cd_val = 0.0
                    try:
                        row = int(s.get("row", 0))
                    except (TypeError, ValueError, OverflowError):
                        row = 0
                    slot_item = {
                        "id": s["id"],
                        "key": str(s.get("key", "")),
                        "detect_id": str(s.get("detect_id", s.get("key", ""))),
                        "name": str(s.get("name", "")),
                        "icon": str(s.get("icon", "")),
                        "cooldown": max(0.0, cd_val) if math.isfinite(cd_val) else 0.0,
                        "dynamic_cd": s.get("dynamic_cd") is True,
                        "row": row,
                        "enabled": bool(s.get("enabled", True)),
                        "show_early_glow": s.get("glow_style") in GLOW_STYLES[1:],
                    }
                    if s.get("glow_style") in GLOW_STYLES:
                        slot_item["glow_style"] = s["glow_style"]
                    if s.get("key_custom") is True:
                        slot_item["key_custom"] = True
                    entry["slots"].append(slot_item)
            if "exerted_counters" in src:
                entry["exerted_counters"] = clean_exerted_counters(src.get("exerted_counters"))
            cleaned[module] = entry
        elif module == "bars":
            try:
                low_life = max(0.05, min(0.95, float(src.get("low_life", DEFAULT_SETTINGS["low_life"]))))
            except (TypeError, ValueError):
                low_life = DEFAULT_SETTINGS["low_life"]
            styles = {}
            raw_styles = src.get("bar_styles")
            if isinstance(raw_styles, dict):
                for name in STAT_NAMES:
                    style = raw_styles.get(name)
                    if not isinstance(style, dict):
                        continue
                    base = deepcopy(DEFAULT_SETTINGS["bar_styles"][name])
                    base.pop("overflow_color", None)
                    base.pop("overflow_texture", None)
                    base.pop("fill_texture", None)
                    base.update(clean_resource_textures(style, name))
                    if style.get("border") in ("Rounded", "Square"):
                        base["border"] = style["border"]
                    if isinstance(style.get("font"), str) and style["font"].strip():
                        base["font"] = style["font"]
                    if style.get("text_format") in BAR_TEXT_FORMATS:
                        base["text_format"] = style["text_format"]
                    if style.get("text_alignment") in tuple(BAR_TEXT_ANCHORS):
                        base["text_alignment"] = style["text_alignment"]
                    for field, (low, high) in (("size", (0, 36)), ("height", BAR_HEIGHT_RANGE),
                                               ("fixed_width", BAR_WIDTH_RANGE)):
                        try:
                            base[field] = max(low, min(high, int(style[field])))
                        except (KeyError, TypeError, ValueError, OverflowError):
                            pass
                    styles[name] = base
            colors = {}
            raw_colors = src.get("colors")
            if isinstance(raw_colors, dict):
                for key in BAR_COLOR_KEYS:
                    val = raw_colors.get(key)
                    if isinstance(val, str) and _HEX_COLOR_RE.match(val):
                        colors[key] = val
            cleaned[module] = {
                "show_text": bool(src.get("show_text", True)),
                "low_life": low_life,
                "show_divinity_wings": bool(src.get("show_divinity_wings", True)),
                "bar_styles": styles,
                "colors": colors,
            }
            cleaned[module].update({key: src[key] for key in (*RESOURCE_BORDER_GLOW_KEYS, *RESOURCE_CONDITIONAL_COLOR_KEYS)
                                    if isinstance(src.get(key), bool)})
            if "low_mana" in src:
                try:
                    cleaned[module]["low_mana"] = max(0.05, min(0.95, float(src["low_mana"])))
                except (TypeError, ValueError, OverflowError):
                    pass
        elif module == "utility":
            colors = {}
            raw_colors = src.get("colors")
            if isinstance(raw_colors, dict):
                for key in FLASK_COLOR_KEYS:
                    val = raw_colors.get(key)
                    if isinstance(val, str) and _HEX_COLOR_RE.match(val):
                        colors[key] = val
            border = src.get("flask_border")
            cleaned[module] = {
                "show_charms": bool(src.get("show_charms", True)),
                "show_flasks": bool(src.get("show_flasks", True)),
                "flask_border": border if border in ("Rounded", "Square") else DEFAULT_SETTINGS["flasks"]["border"],
                "flask_show_text": bool(src.get("flask_show_text", False)),
                "colors": colors,
            }
        elif module == "sounds":
            if isinstance(src.get("sound_alerts"), dict):
                cleaned[module] = {"sound_alerts": normalize_sound_alerts(src["sound_alerts"])}
        if module in OVERLAY_ALPHA_MODULES:
            try:
                cleaned[module]["alpha"] = max(0, min(100, int(src["alpha"])))
            except (KeyError, TypeError, ValueError, OverflowError):
                pass
    return cleaned


def _apply_module_config(settings, module, config, *, include_custom=True):
    if module in OVERLAY_ALPHA_MODULES and "alpha" in config:
        settings["overlay_alpha"][module] = config["alpha"]
    if module in EFFECT_GROUPS:
        target = settings[module]
        target["enabled"] = bool(config.get("enabled", True))
        target["show_swipe"] = bool(config.get("show_swipe", True))
        target["show_unconfigured"] = bool(config.get("show_unconfigured", True))
        target["rules"] = normalize_debuff_rules(config.get("rules"))
        if include_custom and "custom_bars" in config:
            saved_custom = config["custom_bars"]
            # Clear existing custom bars of this kind without disturbing the other kind.
            for group in CUSTOM_EFFECT_BARS:
                if settings[group].get("kind") == module:
                    settings[group] = new_effect_bar()
            # Place saved custom bars in their original slots if free, else any empty custom slot.
            remapped = {}
            for src_group, bar in saved_custom.items():
                if src_group in CUSTOM_EFFECT_BARS and not settings[src_group].get("kind"):
                    dest = src_group
                else:
                    dest = next((g for g in CUSTOM_EFFECT_BARS if not settings[g].get("kind")), None)
                if dest is None:
                    continue
                merged = new_effect_bar(module)
                merged.update(deepcopy(bar))
                merged["kind"] = module
                merged["rules"] = normalize_debuff_rules(merged.get("rules"))
                settings[dest] = merged
                if dest != src_group:
                    remapped[src_group] = dest
            if remapped:
                key_map = {
                    EFFECT_SLOT_KEYS[src][slot]: EFFECT_SLOT_KEYS[dest][slot]
                    for src, dest in remapped.items()
                    for slot in EFFECT_SLOT_KEYS[src]
                }
                settings["layout_anchors"] = {
                    key_map.get(k, k): {
                        role: {**link, "target": key_map.get(link["target"], link["target"])}
                        for role, link in links.items()
                    }
                    for k, links in settings["layout_anchors"].items()
                }
    elif module == "skills":
        skills = settings["skills"]
        skills["cd_whole_seconds"] = bool(config.get("cd_whole_seconds", False))
        skills["show_early_glow"] = False
        skills["auto_identify"] = bool(config.get("auto_identify", True))
        if isinstance(config.get("early_glow"), str) and _HEX_COLOR_RE.match(config["early_glow"]):
            settings["colors"]["early_glow"] = config["early_glow"]
        saved_by_id = {s["id"]: s for s in config.get("slots", ()) if isinstance(s, dict) and "id" in s}
        for slot in skills["slots"]:
            saved = saved_by_id.get(slot["id"])
            if saved is None:
                continue
            for field in (*SKILL_BINDING_FIELDS, "row", "enabled"):
                if field in saved:
                    slot[field] = saved[field]
            if saved.get("glow_style") in GLOW_STYLES:
                slot["glow_style"] = saved["glow_style"]
            else:
                slot.pop("glow_style", None)
            slot["show_early_glow"] = slot.get("glow_style") in GLOW_STYLES[1:]
            if saved.get("key_custom") is True:
                slot["key_custom"] = True
            else:
                slot.pop("key_custom", None)
        if "exerted_counters" in config:
            skills["exerted_counters"] = clean_exerted_counters(config.get("exerted_counters"))
    elif module == "bars":
        settings["show_text"] = bool(config.get("show_text", True))
        settings["low_life"] = float(config.get("low_life", settings["low_life"]))
        settings["low_mana"] = float(config.get("low_mana", settings["low_mana"]))
        settings.update({key: config[key] for key in (*RESOURCE_BORDER_GLOW_KEYS, *RESOURCE_CONDITIONAL_COLOR_KEYS)
                         if key in config})
        settings["show_divinity_wings"] = bool(config.get("show_divinity_wings", True))
        for name, style in config.get("bar_styles", {}).items():
            if name in settings["bar_styles"]:
                settings["bar_styles"][name].update(deepcopy(style))
        for key, color in config.get("colors", {}).items():
            if key in BAR_COLOR_KEYS:
                settings["colors"][key] = color
    elif module == "utility":
        settings["show_charms"] = bool(config.get("show_charms", True))
        settings["show_flasks"] = bool(config.get("show_flasks", True))
        if config.get("flask_border") in ("Rounded", "Square"):
            settings["flasks"]["border"] = config["flask_border"]
        settings["flasks"]["show_text"] = bool(config.get("flask_show_text", False))
        for key, color in config.get("colors", {}).items():
            if key in FLASK_COLOR_KEYS:
                settings["colors"][key] = color
    elif module == "sounds" and "sound_alerts" in config:
        settings["sound_alerts"] = config["sound_alerts"]


def _merge_layout_anchors(anchors, custom_anchors):
    return {**{key: link for key, link in anchors.items() if key not in CUSTOM_EFFECT_SLOT_KEYS},
            **{key: link for key, link in custom_anchors.items() if key in CUSTOM_EFFECT_SLOT_KEYS}}


def layout_snapshot(settings, *, include_custom=True, previous=None, name=None):
    layout = {field: settings[field] for field in LAYOUT_FIELDS}
    layout["bar_styles"] = {name: {field: style[field] for field in BAR_SIZE_FIELDS}
                            for name, style in settings["bar_styles"].items()}
    skills = settings["skills"]
    skill_defaults = DEFAULT_SETTINGS["skills"]
    layout["skills"] = {field: skills.get(field, skill_defaults[field]) for field in SKILL_LAYOUT_FIELDS}
    layout["skills"]["exerted_counters"] = clean_exerted_counters(skills.get("exerted_counters"))
    layout["skills"]["slots"] = [
        {"id": slot["id"], "row": slot["row"], "detect_id": slot["detect_id"], "enabled": bool(slot.get("enabled", True))}
        for slot in skills["slots"]
    ]
    for group in EFFECT_GROUPS:
        if group in settings:
            defaults = DEFAULT_SETTINGS[group]
            layout[group] = {field: settings[group].get(field, defaults[field]) for field in EFFECT_LAYOUT_FIELDS}
    custom_source = settings if include_custom else (previous or {})
    for group in CUSTOM_EFFECT_BARS:
        if group in custom_source:
            defaults = DEFAULT_SETTINGS[group]
            layout[group] = {field: custom_source[group].get(field, defaults[field]) for field in EFFECT_LAYOUT_FIELDS}
    if not include_custom:
        layout["layout_anchors"] = _merge_layout_anchors(settings["layout_anchors"],
                                                         custom_source.get("layout_anchors", {}))
    layout["charms"] = {field: settings["charms"][field] for field in CHARM_LAYOUT_FIELDS}
    layout["flasks"] = {field: settings["flasks"][field] for field in FLASK_LAYOUT_FIELDS}
    scoped = settings.get("layout_specific_config", DEFAULT_LAYOUT_SPECIFIC_CONFIG)
    module_configs = {}
    for module in LAYOUT_CONFIG_MODULES:
        if scoped.get(module, False):
            module_configs[module] = _capture_module_config(settings, module, include_custom=include_custom)
            if module in OVERLAY_ALPHA_MODULES:
                module_configs[module]["alpha"] = settings["overlay_alpha"][module]
    if module_configs:
        layout["module_configs"] = module_configs
    resolved_name = clean_layout_name(previous.get("name", "") if isinstance(previous, dict) else "") if name is None else clean_layout_name(name)
    if resolved_name:
        layout["name"] = resolved_name
    return deepcopy(layout)


def apply_layout(settings, layout, *, include_custom=True):
    layout = deepcopy(layout)
    if not include_custom:
        layout["layout_anchors"] = _merge_layout_anchors(layout["layout_anchors"], settings["layout_anchors"])
    for field in LAYOUT_FIELDS:
        settings[field] = layout[field]
    for name, sizes in layout["bar_styles"].items():
        settings["bar_styles"][name].update(sizes)
    for group in EFFECT_GROUPS:
        settings[group].update({**DEFAULT_TIMER_TEXT, "badge_opacity": DEFAULT_BADGE_OPACITY,
                                "icons_per_row": DEFAULT_EFFECT_ICONS_PER_ROW})
        settings[group].update(layout[group])
    if include_custom:
        for group in CUSTOM_EFFECT_BARS:
            if group in settings and group in layout:
                settings[group].update({field: layout[group][field] for field in EFFECT_LAYOUT_FIELDS
                                        if field in layout[group]})
    settings["charms"] = layout["charms"] if "charms" in layout else deepcopy(DEFAULT_SETTINGS["charms"])
    if "flasks" in layout:
        settings["flasks"]["orientation"] = "Vertical"
        settings["flasks"].update({field: layout["flasks"][field] for field in FLASK_LAYOUT_FIELDS
                                   if field in layout["flasks"]})
    else:
        for field in FLASK_LAYOUT_FIELDS:
            settings["flasks"][field] = deepcopy(DEFAULT_SETTINGS["flasks"][field])

    skills = settings["skills"]
    skill_defaults = DEFAULT_SETTINGS["skills"]
    for field in SKILL_LAYOUT_FIELDS:
        skills[field] = layout["skills"].get(field, skill_defaults[field])
    if "exerted_counters" in layout["skills"]:
        skills["exerted_counters"] = clean_exerted_counters(layout["skills"].get("exerted_counters"))
    slots = skills["slots"]
    saved_slots = {slot["id"]: slot for slot in layout["skills"]["slots"]}
    bindings = {slot["detect_id"]: {field: slot[field] for field in SKILL_BINDING_FIELDS if field in slot}
                for slot in slots}
    custom_flags = {slot["detect_id"]: bool(slot.get("key_custom", False)) for slot in slots}
    compatible = (len(slots) == len(saved_slots) == len(bindings)
                  and {slot["id"] for slot in slots} == saved_slots.keys()
                  and {slot["detect_id"] for slot in saved_slots.values()} == bindings.keys())
    for slot in slots:
        saved = saved_slots.get(slot["id"])
        if saved is not None:
            slot["row"] = saved["row"]
            slot["enabled"] = bool(saved.get("enabled", True))
            if compatible:
                slot.pop("dynamic_cd", None)
                slot.update(bindings[saved["detect_id"]])
                if custom_flags.get(saved["detect_id"]):
                    slot["key_custom"] = True
                else:
                    slot.pop("key_custom", None)

    applied_modules = []
    scoped = settings.get("layout_specific_config", DEFAULT_LAYOUT_SPECIFIC_CONFIG)
    module_configs = layout.get("module_configs")
    if isinstance(module_configs, dict):
        for module in LAYOUT_CONFIG_MODULES:
            if scoped.get(module, False) and isinstance(module_configs.get(module), dict):
                _apply_module_config(settings, module, module_configs[module], include_custom=include_custom)
                applied_modules.append(module)
    return tuple(applied_modules)
