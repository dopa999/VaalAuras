"""Encode and decode the settings carried by a shareable VaalAuras layout code."""

import base64
import binascii
import json
import math
import zlib
from copy import deepcopy

from va_config import (
    CUSTOM_EFFECT_BARS, CUSTOM_EFFECT_BARS_PER_KIND, DEFAULT_APP_THEME, DEFAULT_SETTINGS, EFFECT_GROUPS, EFFECT_SLOT_KEYS, ICON_SLOT_GROUPS,
    LAYOUT_CONFIG_MODULES, OVERLAY_ALPHA_MODULES, RESOURCE_BORDER_GLOW_KEYS, RESOURCE_CONDITIONAL_COLOR_KEYS,
    STAT_NAMES, new_effect_bar, overlay_theme,
)
from va_layout_presets import BAR_SIZE_FIELDS, CHARM_LAYOUT_FIELDS, FLASK_LAYOUT_FIELDS, POSITION_FIELDS


PREFIX = "VaalAuras1:"
MAX_SETTINGS_BYTES = 2 * 1024 * 1024
MAX_CODE_LENGTH = len(PREFIX) + (MAX_SETTINGS_BYTES * 4 // 3) + 4096
IMPORT_SECTIONS = ("bars", "skills", "buffs", "debuffs", "charms", "flasks", "positioning")
EFFECT_PLACEMENT_FIELDS = ("positions", "slot_size", "icons_per_row", "column_gap", "row_gap",
                           "cd_text_x", "cd_text_y")
_OPTIONAL_KEYS = frozenset((
    "show_flasks", "flasks", "sound_alerts", "detection_system", "gpu_device", "app_theme",
    "layout_specific_config", "perf_monitor", "low_mana", "overlay_alpha", "hotkeys", "last_manual_update_check",
    *RESOURCE_BORDER_GLOW_KEYS, *RESOURCE_CONDITIONAL_COLOR_KEYS,
))


def _section_settings(current, incoming, placement_fields, positioning):
    if positioning:
        return incoming
    return {**incoming, **{field: current[field] for field in placement_fields}}


def _merge_custom_bars(settings, incoming, sections, positioning):
    if sections.isdisjoint(EFFECT_GROUPS):
        return {}
    available = [group for group in CUSTOM_EFFECT_BARS if not settings[group]["kind"] or settings[group]["kind"] in sections]
    sources = [group for group in CUSTOM_EFFECT_BARS if incoming[group]["kind"] in sections]
    if len(sources) > len(available):
        raise ValueError("There are not enough custom bar slots. Import fewer effect sections or free up a custom bar slot and try again.")

    targets = {source: source for source in sources if source in available}
    unused = iter(group for group in available if group not in targets)
    for source in sources:
        if source not in targets:
            targets[source] = next(unused)

    previous = {group: settings[group] for group in available}
    for group in available:
        settings[group] = new_effect_bar()
    for source, target in targets.items():
        settings[target] = _section_settings(previous[target], incoming[source], EFFECT_PLACEMENT_FIELDS, positioning)
    return targets


def _anchor_section(key, settings):
    if key in STAT_NAMES:
        return "bars"
    if key.startswith(("row:", "skill:", "exerted:")):
        return "skills"
    group, _ = ICON_SLOT_GROUPS.get(key, ("", ""))
    return settings[group]["kind"] if group in CUSTOM_EFFECT_BARS else group


def _merge_anchors(settings, current, incoming, sections, custom_targets):
    def remap(key):
        group, slot = ICON_SLOT_GROUPS.get(key, ("", ""))
        if group in custom_targets:
            return EFFECT_SLOT_KEYS[custom_targets[group]][slot]
        if group in CUSTOM_EFFECT_BARS and incoming[group]["kind"] != settings[group]["kind"]:
            return None
        return key

    anchors = {key: link for key, link in settings["layout_anchors"].items()
               if _anchor_section(key, current) not in sections and _anchor_section(key, settings) not in sections}
    for key, links in incoming["layout_anchors"].items():
        if _anchor_section(key, incoming) not in sections:
            continue
        moved = {role: {**link, "target": target} for role, link in links.items()
                 if (target := remap(link["target"])) is not None}
        if "primary" not in moved and "fallback" in moved:
            moved["primary"] = moved.pop("fallback")
        if "primary" in moved:
            anchors[remap(key)] = moved
    return anchors


def copy_local_layout_sounds(settings, local):
    """Use local sound configs for matching layout slots while sharing settings."""
    scoped = settings.get("layout_specific_config", {})
    local_scope = local.get("layout_specific_config", {})
    if "sounds" in local_scope:
        settings.setdefault("layout_specific_config", {})["sounds"] = local_scope["sounds"]
    else:
        scoped.pop("sounds", None)

    local_presets = local.get("layout_presets", {})
    for slot, preset in settings.get("layout_presets", {}).items():
        configs = preset.get("module_configs", {})
        local_configs = local_presets.get(slot, {}).get("module_configs", {})
        if "sounds" in local_configs:
            preset.setdefault("module_configs", {})["sounds"] = deepcopy(local_configs["sounds"])
        elif "sounds" in configs:
            del configs["sounds"]
            if not configs:
                del preset["module_configs"]


def select_layout_settings(current, incoming, sections):
    """Apply the chosen sections of a normalized layout to a copy of current settings."""
    sections = frozenset(sections)
    supported = frozenset(IMPORT_SECTIONS)
    if not sections or not sections <= supported:
        raise ValueError("Select at least one layout section to import.")
    for kind in EFFECT_GROUPS:
        if kind in sections and sum(incoming[group]["kind"] == kind for group in CUSTOM_EFFECT_BARS) > CUSTOM_EFFECT_BARS_PER_KIND:
            raise ValueError(f"This layout has more than {CUSTOM_EFFECT_BARS_PER_KIND} custom {kind[:-1]} bars. "
                             "Ask the sender to remove the extras and export again.")
    incoming = deepcopy(incoming)
    incoming.setdefault("low_mana", DEFAULT_SETTINGS["low_mana"])
    incoming["overlay_alpha"] = {**DEFAULT_SETTINGS["overlay_alpha"], **incoming.get("overlay_alpha", {})}
    for key in (*RESOURCE_BORDER_GLOW_KEYS, *RESOURCE_CONDITIONAL_COLOR_KEYS):
        incoming.setdefault(key, DEFAULT_SETTINGS[key])
    for key in ("mana_low", "rage_full", "darkness_full", *RESOURCE_BORDER_GLOW_KEYS):
        incoming["colors"].setdefault(key, DEFAULT_SETTINGS["colors"][key])
    if sections == supported:
        incoming["hotkeys"] = deepcopy(current.get("hotkeys", DEFAULT_SETTINGS["hotkeys"]))
        incoming["sound_alerts"] = deepcopy(current.get("sound_alerts", {}))
        copy_local_layout_sounds(incoming, current)
        incoming["detection_system"] = current.get("detection_system", "")
        incoming["gpu_device"] = current.get("gpu_device", "")
        incoming["app_theme"] = current.get("app_theme", DEFAULT_APP_THEME)
        incoming["last_manual_update_check"] = current.get("last_manual_update_check", 0.0)
        if "perf_monitor" in current:
            incoming["perf_monitor"] = deepcopy(current["perf_monitor"])
        return incoming

    settings = deepcopy(current)
    alpha = settings.setdefault("overlay_alpha", DEFAULT_SETTINGS["overlay_alpha"].copy())
    for module in OVERLAY_ALPHA_MODULES:
        if module in sections or (module == "utility" and not sections.isdisjoint(("charms", "flasks"))):
            alpha[module] = incoming["overlay_alpha"][module]
    positioning = "positioning" in sections
    if positioning:
        for field in (*POSITION_FIELDS, "preview_snap"):
            settings[field] = incoming[field]

    if "bars" in sections:
        for field in ("show_text", "show_divinity_wings", "low_life", "low_mana", "bar_visibility",
                      *RESOURCE_BORDER_GLOW_KEYS, *RESOURCE_CONDITIONAL_COLOR_KEYS):
            settings[field] = incoming[field]
        settings["colors"].update({key: color for key, color in incoming["colors"].items()
                                   if key not in ("early_glow", "flask_life", "flask_mana")})
        for name, style in incoming["bar_styles"].items():
            settings["bar_styles"][name] = _section_settings(settings["bar_styles"][name], style,
                                                            BAR_SIZE_FIELDS, positioning)
        if positioning:
            for field in ("bar_order_left", "bar_order_right", "bar_positions"):
                settings[field] = incoming[field]

    if "skills" in sections:
        settings["colors"]["early_glow"] = incoming["colors"]["early_glow"]
        skills = incoming["skills"]
        skills.setdefault("exerted_counters", {})
        settings["skills"] = _section_settings(
            settings["skills"], skills,
            ("separate_slots", "slot_size", "gap", "cd_text_x", "cd_text_y", "key_text_x", "key_text_y"),
            positioning,
        )
        if not positioning:
            rows = {slot["id"]: slot["row"] for slot in current["skills"]["slots"]}
            rows_by_key = {slot["detect_id"]: slot["row"] for slot in current["skills"]["slots"]}
            for slot in skills["slots"]:
                slot["row"] = rows.get(slot["id"], rows_by_key.get(slot["detect_id"], 0))

    for kind in EFFECT_GROUPS:
        if kind in sections:
            settings[kind] = _section_settings(settings[kind], incoming[kind], EFFECT_PLACEMENT_FIELDS, positioning)
    if "charms" in sections:
        settings["show_charms"] = incoming["show_charms"]
        settings["charms"] = _section_settings(settings["charms"], incoming["charms"], CHARM_LAYOUT_FIELDS, positioning)
    if "flasks" in sections:
        settings["show_flasks"] = incoming["show_flasks"]
        settings["flasks"] = _section_settings(settings["flasks"], incoming["flasks"],
                                               tuple(field for field in FLASK_LAYOUT_FIELDS if field != "orientation"),
                                               positioning)
        for key in ("flask_life", "flask_mana"):
            settings["colors"][key] = incoming["colors"][key]

    custom_targets = _merge_custom_bars(settings, incoming, sections, positioning)
    if positioning:
        settings["layout_anchors"] = _merge_anchors(settings, current, incoming, sections, custom_targets)
    for module in sections - {"positioning"}:
        settings["overlay_themes"][module] = overlay_theme(incoming, module)
    return settings


def encode_layout(settings):
    payload = json.dumps(settings, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(payload) > MAX_SETTINGS_BYTES:
        raise ValueError("These settings are too large for a layout code.")
    return PREFIX + base64.urlsafe_b64encode(zlib.compress(payload)).decode("ascii").rstrip("=")


def _number(text, convert):
    value = convert(text)
    if not math.isfinite(value) or abs(value) > 10**12:
        raise ValueError("Invalid number in layout code")
    return value


def _check_setting_types(settings, defaults):
    for key in settings.keys() & defaults.keys():
        value, default = settings[key], defaults[key]
        expected = (int, float) if type(default) is float else (type(default),)
        if type(value) not in expected:
            raise ValueError(f"Invalid {key} setting in the layout code.")
        if isinstance(value, dict):
            _check_setting_types(value, default)


def _check_layout_settings(settings):
    _check_setting_types(settings, DEFAULT_SETTINGS)
    if "name" in settings and (not isinstance(settings["name"], str) or len(settings["name"]) > 64):
        raise ValueError("Invalid layout name in the layout code.")
    if "module_configs" in settings:
        mc = settings["module_configs"]
        if not isinstance(mc, dict) or any(k not in LAYOUT_CONFIG_MODULES or not isinstance(v, dict) for k, v in mc.items()):
            raise ValueError("Invalid module_configs in the layout code.")
    for field in ("gap", "center_x", "frame_y"):
        if abs(settings.get(field, 0)) > 10000:
            raise ValueError("An overlay position in this code is out of range.")
    skills = settings.get("skills", {})
    if not 1 <= skills.get("slot_size", 44) <= 128 or not 0 <= skills.get("gap", 6) <= 64:
        raise ValueError("The skill layout in this code is out of range.")
    slots = skills.get("slots", [])
    if len(slots) > 64 or any(not isinstance(slot, dict) for slot in slots):
        raise ValueError("The skill assignments in this code are invalid.")
    ids = [slot.get("id") for slot in slots]
    if any(not isinstance(slot_id, str) or not slot_id for slot_id in ids) or len(set(ids)) != len(ids):
        raise ValueError("The skill assignments in this code are invalid.")


def decode_layout(code):
    if len(code) > MAX_CODE_LENGTH:
        raise ValueError("This layout code is too large. Ask the sender to export a smaller layout.")
    code = "".join(code.split())
    if not code.startswith(PREFIX):
        prefix, separator, _ = code.partition(":")
        format_version = prefix.removeprefix("VaalAuras")
        if separator and format_version != prefix and format_version.isdecimal():
            raise ValueError("This layout code uses an unsupported format. Update VaalAuras or ask for an export compatible with your version.")
        raise ValueError("Paste a VaalAuras layout code.")
    encoded = code[len(PREFIX):]
    try:
        compressed = base64.b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True)
        stream = zlib.decompressobj()
        payload = stream.decompress(compressed, MAX_SETTINGS_BYTES + 1)
        if len(payload) > MAX_SETTINGS_BYTES or not stream.eof or stream.unused_data:
            raise ValueError("Invalid compressed layout")
        settings = json.loads(payload, parse_int=lambda text: _number(text, int),
                              parse_float=lambda text: _number(text, float),
                              parse_constant=lambda text: _number(text, float))
    except (binascii.Error, zlib.error, ValueError, OverflowError, RecursionError) as error:
        raise ValueError("This layout code is incomplete or damaged. Copy the full code again.") from error

    version = settings.get("config_version") if isinstance(settings, dict) else None
    if type(version) is int and version > DEFAULT_SETTINGS["config_version"]:
        raise ValueError("This layout was exported by a newer version of VaalAuras. Update the app or ask for an export compatible with your version.")
    required_keys = DEFAULT_SETTINGS.keys() - _OPTIONAL_KEYS
    if not isinstance(settings, dict) or not required_keys <= settings.keys():
        raise ValueError("This code is missing VaalAuras settings. Ask the sender to export the layout again.")
    _check_layout_settings(settings)
    if version < 1:
        raise ValueError("Invalid settings version in the layout code. Ask the sender to export the layout again.")
    for preset in settings["layout_presets"].values():
        if not isinstance(preset, dict):
            raise ValueError("This code contains an invalid saved layout.")
        _check_layout_settings(preset)
    return settings
