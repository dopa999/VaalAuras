"""Settings, gameplay transitions, and playback for sound alerts."""

import io
import math
import os
from collections import OrderedDict
from pathlib import Path

from va_assets import asset_uri, is_asset_uri, list_packed_dir, read_asset_bytes
from va_skills import _GLORY_SKILLS


SOUND_EVENTS = {
    "Skill cooldown ready": "skills",
    "Full Glory": "glory",
    "Buff gained": "buffs",
    "Debuff gained": "debuffs",
    "Flask full": "flasks",
    "Low life": "life",
    "Low mana": "mana",
    "Full Rage": "rage",
    "Full Darkness": "darkness",
}
RESOURCE_SOUND_STATS = ("life", "mana", "rage", "darkness")
FLASK_TARGETS = {"Life Flask": "life", "Mana Flask": "mana"}
DEFAULT_ALERT_VOLUME = 100


def normalize_sound_alerts(value):
    alerts = {}
    if not isinstance(value, dict):
        return alerts
    for group in SOUND_EVENTS.values():
        targets = value.get(group)
        if not isinstance(targets, dict):
            continue
        for target, sound in targets.items():
            if not isinstance(target, str) or not target or not isinstance(sound, dict):
                continue
            if group == "flasks" and target not in FLASK_TARGETS.values():
                continue
            if group in RESOURCE_SOUND_STATS and target != group:
                continue
            if group == "glory" and target not in _GLORY_SKILLS:
                continue
            sources = sound.keys() - {"volume"}
            if len(sources) != 1:
                continue
            source, = sources
            name = sound[source]
            if source not in ("preset", "file") or not isinstance(name, str) or "\0" in name:
                continue
            path = Path(name)
            if path.suffix.lower() == ".ogg" and (path.name == name if source == "preset" else path.is_absolute()):
                # Older settings treated Glory readiness as a skill cooldown.
                event = "glory" if group == "skills" and target in _GLORY_SKILLS else group
                reference = {source: name}
                if "volume" in sound:
                    volume = sound["volume"]
                    if type(volume) is int or (type(volume) is float and math.isfinite(volume)):
                        reference["volume"] = round(max(0, min(DEFAULT_ALERT_VOLUME, volume)))
                alerts.setdefault(event, {})[target] = reference
    return alerts


def sound_presets(*asset_dirs):
    presets = {}
    for name in sorted(list_packed_dir("va_assets/va_sounds"), key=str.casefold):
        if name.lower().endswith(".ogg"):
            presets[name] = asset_uri(f"va_assets/va_sounds/{name}")
    for root in dict.fromkeys(asset_dirs):
        directory = Path(root) / "va_assets/va_sounds"
        try:
            for path in sorted(directory.iterdir(), key=lambda file: file.name.casefold()):
                if path.suffix.lower() == ".ogg" and path.is_file():
                    presets[path.name] = path
        except OSError:
            continue
    return presets


class SoundAlertState:
    """Build a silent baseline on the first reading after capture resumes."""

    def __init__(self):
        self._previous = {}

    def reset(self, group=None):
        if group is None:
            self._previous.clear()
        else:
            self._previous.pop(group, None)

    def gained_effects(self, group, effects):
        current = {effect.name for effect in effects}
        previous = self._previous.get(group, current)
        self._previous[group] = current
        return sorted(current - previous)

    def full_flasks(self, views):
        current = dict(zip(FLASK_TARGETS.values(), views))
        previous = self._previous.get("flasks", {})
        self._previous["flasks"] = current
        return [target for target, view in current.items() if view and view.fill >= 1.0
                and (old := previous.get(target)) and old.name == view.name and old.fill < 1.0]

    def resource_alert(self, name, reading, threshold=None):
        current, maximum = reading
        if current is None or maximum is None or maximum <= 0:
            self.reset(name)
            return False
        active = current >= maximum if threshold is None else current / maximum <= threshold
        previous = self._previous.get(name)
        self._previous[name] = (threshold, active)
        return active and previous == (threshold, False)


class SoundPlayer:
    def __init__(self):
        self._mixer = None
        self._clips = OrderedDict()

    def load(self, path):
        try:
            if self._mixer is None:
                os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
                from pygame import mixer

                mixer.init()
                self._mixer = mixer
        except ImportError as error:
            raise RuntimeError("Install sound playback with python -m pip install pygame.") from error
        except (OSError, RuntimeError) as error:
            raise RuntimeError(f"Could not open the audio device. {error}") from error

        display_name = os.path.basename(str(path))
        try:
            if is_asset_uri(path):
                raw = read_asset_bytes(path)
                key = (path, len(raw))
                clip = self._clips.get(key)
                if clip is None:
                    if raw[:4] != b"OggS":
                        raise ValueError("The file is not Ogg audio.")
                    clip = self._mixer.Sound(file=io.BytesIO(raw))
                    self._clips[key] = clip
                    if len(self._clips) > 32:
                        self._clips.popitem(last=False)
                self._clips.move_to_end(key)
                return clip

            path = Path(path)
            modified = path.stat().st_mtime_ns
            key = (path, modified)
            clip = self._clips.get(key)
            if clip is None:
                with path.open("rb") as file:
                    if file.read(4) != b"OggS":
                        raise ValueError("The file is not Ogg audio.")
                clip = self._mixer.Sound(file=str(path))
                self._clips[key] = clip
                if len(self._clips) > 32:
                    self._clips.popitem(last=False)
            self._clips.move_to_end(key)
            return clip
        except (OSError, RuntimeError, ValueError) as error:
            raise RuntimeError(f"Could not load {display_name}. {error}") from error

    def play(self, path, *, volume=DEFAULT_ALERT_VOLUME):
        if volume == 0:
            return
        clip = self.load(path)
        channel = self._mixer.find_channel(force=True)
        channel.set_volume(volume / DEFAULT_ALERT_VOLUME)
        channel.play(clip)

    def stop(self):
        if self._mixer is not None:
            self._mixer.stop()
