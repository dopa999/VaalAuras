"""Read PoE2 area transitions and time stalled HUD capture."""

import os
import re
import sys
from pathlib import Path


STALL_SECONDS = 3.0
_LOG_POLL_SECONDS = 0.5
_LOG_BLOCK = 64 * 1024
_MAX_BACKSCAN_BYTES = 16 * 1024 * 1024
_AREA_LINE = re.compile(
    rb'^\d{4}/\d\d/\d\d \d\d:\d\d:\d\d \d+ [0-9a-fA-F]+ \[(?:DEBUG|INFO) Client \d+\] '
    rb'(?:Generating level \d+ area "([^"]+)" with seed |'
    rb'\[SCENE\] Set Source \[([^\]]+)\]|\[LOADING SCREEN\] \(([^)]+)\) Duration = )'
)
# Character selection uses its current act as the background scene name.
_CHARACTER_MENU = re.compile(rb'^(?:login|character selection|act [1-4])$', re.IGNORECASE)
_TRANSIENT_SCENES = {b"(null)", b"(unknown)", b"atlas", b"interlude", b"login", b"character selection"}
# English names and area IDs recorded by Client.txt for the campaign, interludes, and endgame.
_TOWN_AREAS = frozenset({
    b"g1_town", b"clearfell encampment",
    b"g2_town", b"the ardura caravan", b"ardura caravan",
    b"g3_town", b"ziggurat encampment",
    b"g4_town", b"kingsmarch",
    b"p1_town", b"the refuge",
    b"p2_town", b"the khari bazaar",
    b"p3_town", b"the glade",
    b"g_endgame_town", b"the ziggurat refuge", b"ziggurat refuge",
})
_STEAM_LIBRARY_PATH = re.compile(r'^\s*"path"\s+"([^"]+)"', re.MULTILINE)


def _steam_libraries(default_root):
    root = default_root
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
                steam_path, _ = winreg.QueryValueEx(key, "SteamPath")
                if steam_path:
                    root = Path(steam_path)
        except OSError:
            pass

    yield default_root
    yield root
    try:
        library_folders = (root / "steamapps/libraryfolders.vdf").read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        return
    for path in _STEAM_LIBRARY_PATH.findall(library_folders):
        yield Path(path.replace("\\\\", "\\"))


def _area_event(line, match=None):
    match = match or _AREA_LINE.match(line)
    if match is None:
        return None
    generated, scene, loaded = match.groups()
    area = (generated or scene or loaded).strip().lower()
    safe = b"hideout" in area or area in _TOWN_AREAS
    # Ordinary scene changes also describe interfaces such as the Atlas.
    if safe or ((generated or loaded) and area not in _TRANSIENT_SCENES):
        return safe, bool(generated), bool(loaded)
    return None


def _default_client_log_paths():
    paths = []
    override = os.environ.get("POE2_CLIENT_LOG", "").strip()
    if override:
        paths.append(Path(override))
    paths.extend(root / "logs/Client.txt" for root in steam_poe2_install_dirs())
    if sys.platform == "win32":
        standalone = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        paths.append(standalone / "Grinding Gear Games/Path of Exile 2/logs/Client.txt")
    return tuple(dict.fromkeys(paths))


def steam_poe2_install_dirs():
    if sys.platform == "win32":
        program_files = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        steam_roots = (program_files / "Steam",)
    else:
        home = Path.home()
        steam_roots = (
            home / ".local/share/Steam",
            home / ".steam/steam",
            home / ".steam/root",
            home / ".var/app/com.valvesoftware.Steam/.local/share/Steam",
            home / "snap/steam/common/.local/share/Steam",
        )
    libraries = dict.fromkeys(root for candidate in steam_roots for root in _steam_libraries(candidate))
    return tuple(root / "steamapps/common/Path of Exile 2" for root in libraries)


class ClientAreaLog:
    def __init__(self, paths=None):
        if paths is None:
            paths = _default_client_log_paths()
        self.paths = tuple(Path(path) for path in paths)
        self._identity = None
        self._offset = 0
        self._modified = None
        self._safe_area = self._pending_area = None
        self._next_poll = 0.0
        self.load_revision = self.character_menu_revision = 0

    @staticmethod
    def _last_area(log, end):
        suffix = b""
        trailing = True
        complete_end = end
        loaded_unknown = False
        floor = max(0, end - _MAX_BACKSCAN_BYTES)
        while end > floor:
            start = max(floor, end - _LOG_BLOCK)
            log.seek(start)
            data = log.read(end - start) + suffix
            lines = data.split(b"\n")
            if trailing and (len(lines) > 1 or start == floor):
                nl = data.rfind(b"\n")
                complete_end = start + nl + 1 if nl >= 0 else (0 if start == 0 else end)
                lines.pop()
                trailing = False
            suffix = lines.pop(0) if start else b""
            for line in reversed(lines):
                event = _area_event(line)
                if event is None:
                    continue
                safe, generated, loaded = event
                if loaded_unknown:
                    # A generated area ID or town scene can identify a localized loading-screen name.
                    return (False if loaded else safe), None, complete_end
                if loaded and not safe:
                    loaded_unknown = True
                else:
                    return safe, safe if generated else None, complete_end
            end = start
        return (False if loaded_unknown else None), None, complete_end

    def in_safe_area(self, now):
        """Return True in a hideout or town, False in another area, or None if unknown."""
        if now < self._next_poll:
            return self._safe_area
        self._next_poll = now + _LOG_POLL_SECONDS
        latest = None
        for path in self.paths:
            try:
                changed = path.stat().st_mtime_ns
            except OSError:
                continue
            if latest is None or changed > latest[0]:
                latest = changed, path
        if latest is None:
            self._identity = None
            self._safe_area = self._pending_area = None
            return None

        path = latest[1]
        try:
            with path.open("rb") as log:
                status = os.fstat(log.fileno())
                identity = (path, status.st_dev, status.st_ino)
                if (identity != self._identity or status.st_size < self._offset or
                        (status.st_size == self._offset and status.st_mtime_ns != self._modified)):
                    self._safe_area, self._pending_area, self._offset = self._last_area(log, status.st_size)
                elif status.st_size > self._offset:
                    log.seek(self._offset)
                    for line in log:
                        if not line.endswith(b"\n"):
                            break
                        self._offset += len(line)
                        match = _AREA_LINE.match(line)
                        if match is None:
                            continue
                        if _CHARACTER_MENU.fullmatch(match.group(2) or b""):
                            self.character_menu_revision += 1
                        event = _area_event(line, match)
                        if event is None:
                            continue
                        safe, generated, loaded = event
                        if loaded:
                            self._safe_area = safe or self._pending_area is True
                            self._pending_area = None
                            self.load_revision += 1
                        else:
                            self._safe_area = safe
                            if generated or self._pending_area is not None:
                                self._pending_area = safe
                self._identity = identity
                self._modified = status.st_mtime_ns
        except OSError:
            self._identity = None
            self._safe_area = self._pending_area = None
        return self._safe_area


class HudWatchdog:
    def __init__(self, now):
        self.reset(now)

    def reset(self, now):
        self.sample = None
        self.last_change = self.last_frame = self.last_probe = now

    def should_probe(self, sample, now, *, enabled):
        if not enabled:
            self.reset(now)
            return False
        if sample is not None:
            self.last_frame = now
            if sample != self.sample:
                self.sample = sample
                self.last_change = now
        if now - max(self.last_change, self.last_probe) < STALL_SECONDS:
            return False
        self.last_probe = now
        return True
