"""Detect PoE2 screens that cover the gameplay HUD."""

import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from va_assets import read_asset_bytes, resolve_asset
from va_config import APP_DIR, DATA_DIR, REFERENCE_SIZE


GAME_SCREEN_POLL_INTERVAL = 0.08
_RESUME_DELAY = 0.12
_HUD_PROBE_SIZE = (345, 145)
# Static metalwork around the native skill bar and mana globe, in probe coordinates.
_HUD_MARKER_RECTS = ((6, 81, 33, 135), (305, 10, 329, 95), (38, 73, 135, 84))


def pause_capture_box(width, height):
    scale = height / REFERENCE_SIZE[1]
    center = width / 2
    return (max(0, round(center - 220 * scale)), round(120 * scale),
            min(width, round(center + 220 * scale)), round(245 * scale))


def panel_capture_box(width, height):
    return 0, 0, width, round(96 * height / REFERENCE_SIZE[1])


def gameplay_capture_box(width, height):
    scale = height / REFERENCE_SIZE[1]
    return (max(0, width - round(530 * scale)), height - round(_HUD_PROBE_SIZE[1] * scale),
            width - round(185 * scale), height)


@lru_cache(maxsize=1)
def _gameplay_markers():
    asset = "va_assets/va_artwork/hud_markers.png"
    path = resolve_asset(asset, APP_DIR, DATA_DIR) or Path(APP_DIR) / asset
    atlas = cv2.imdecode(np.frombuffer(read_asset_bytes(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    markers = []
    offset = 0
    for left, top, right, bottom in _HUD_MARKER_RECTS:
        height = bottom - top
        markers.append(atlas[offset:offset + height, :right - left])
        offset += height
    return tuple(markers)


def _gameplay_hud_visible(frame):
    gray = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, _HUD_PROBE_SIZE, interpolation=cv2.INTER_LINEAR)
    width, height = _HUD_PROBE_SIZE
    for (x, y, right, bottom), marker in zip(_HUD_MARKER_RECTS, _gameplay_markers()):
        # Allow small shifts from UI scaling and capture borders.
        patch = gray[max(0, y - 8):min(height, bottom + 8), max(0, x - 12):min(width, right + 12)]
        if cv2.matchTemplate(patch, marker, cv2.TM_CCOEFF_NORMED).max() >= 0.66:
            return True
    return False


def _panel_patch(frame, scale, x, y, half_width, half_height):
    left, right = round(x - half_width * scale), round(x + half_width * scale)
    top, bottom = round((y - half_height) * scale), round((y + half_height) * scale)
    if left < 0 or right > frame.shape[1] or top < 0 or bottom > frame.shape[0]:
        return None
    return frame[top:bottom, left:right, :3]


def _gold_banner_end(patch, *, dim=False):
    blue, green, red = cv2.split(patch)
    gold = ((red >= (55 if dim else 140)) & (green >= (43 if dim else 108)) & (red >= green)
            & (cv2.subtract(green, blue) >= (6 if dim else 14)) & (cv2.subtract(red, green) <= 80))
    return gold.mean(axis=1) >= 0.64


@lru_cache(maxsize=16)
def _close_cross(scale):
    radius = max(2, round(4 * scale))
    size = 2 * radius + 3
    template = np.zeros((size, size), np.uint8)
    for y0, y1 in ((1, size - 2), (size - 2, 1)):
        cv2.line(template, (1, y0), (size - 2, y1), 255, max(1, round(scale)), cv2.LINE_AA)
    return template


def _panel_open(frame, scale, title_x, close_x, y, *, tracked=False):
    close = _panel_patch(frame, scale, close_x, y, 9, 9)
    if close is None or not close.size:
        return False
    blue, green, red = cv2.split(close)
    # The pale cross sits inside a red circular button beside the banner.
    # When a tooltip dims the panel, the red disk and pale cross retain
    # their contrast even where their absolute brightness drops.
    red_fill = ((red >= (42 if tracked else 65)) & (cv2.subtract(red, green) >= (18 if tracked else 28))
                & (green >= blue))
    cross = (red >= (89 if tracked else 135)) & (green >= (60 if tracked else 92)) & (red >= green)
    if red_fill.mean() < 0.21 or cross.mean() < 0.02:
        return False
    cross_template = _close_cross(scale)
    if (min(green.shape) < len(cross_template)
            or cv2.matchTemplate(green, cross_template, cv2.TM_CCOEFF_NORMED).max() < 0.48):
        return False
    # The tooltip can cover either end of the title plate. Once this panel
    # is known open, its close button alone is enough to keep it blocked.
    if tracked:
        return True
    left = _panel_patch(frame, scale, title_x - 91 * scale, y, 16, 19)
    right = _panel_patch(frame, scale, title_x + 91 * scale, y, 16, 19)
    if left is None or right is None or not left.size or not right.size:
        return False
    banner_rows = _gold_banner_end(left) | _gold_banner_end(right)
    required = max(3, round(10 * scale))
    if np.count_nonzero(banner_rows) >= required:
        return True
    # The bright close button also corroborates a uniformly dimmed title
    # plate when tracking starts with an item tooltip already on screen.
    return np.count_nonzero(_gold_banner_end(left, dim=True) & _gold_banner_end(right, dim=True)) >= required


def _visible_panels(frame, scale, tracked):
    width = frame.shape[1]
    # Side panels are anchored to their respective edges. The campaign map and
    # Atlas use the same World banner and close button at the top center.
    anchors = (
        (332 * scale, 629 * scale, 68),
        (width - 332 * scale, width - 33 * scale, 68),
        (width / 2, width / 2 + 257 * scale, 30),
    )
    return {index for index, (title_x, close_x, y) in enumerate(anchors)
            if _panel_open(frame, scale, title_x, close_x, y, tracked=index in tracked)}


def _heading_crop(frame, scale):
    blue, green, red = cv2.split(frame[:, :, :3])
    # The heading uses pale gold lettering on a dark panel.
    gold = ((red >= 140) & (green >= 115) & (red >= green)
            & (cv2.subtract(green, blue) >= 14) & (cv2.subtract(red, green) <= 65))
    rows = np.flatnonzero(np.count_nonzero(gold, axis=1) >= max(2, round(6 * scale)))
    for band in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
        if not len(band):
            continue
        top, bottom = band[0], band[-1] + 1
        if not 14 * scale <= bottom - top <= 45 * scale:
            continue
        line = gold[top:bottom]
        columns = np.flatnonzero(np.any(line, axis=0))
        left, right = columns[0], columns[-1] + 1
        if not 155 * scale <= right - left <= 330 * scale:
            continue
        if abs((left + right) / 2 - frame.shape[1] / 2) > 24 * scale:
            continue
        mask = line[:, left:right]
        if 0.10 <= mask.mean() <= 0.62:
            # Retain the antialiased edges for small HUD text.
            gray = cv2.cvtColor(frame[top:bottom, left:right, :3], cv2.COLOR_BGR2GRAY)
            return mask, 255 - gray
    return None


class GameScreenDetector:
    def __init__(self, ocr, monitor_height):
        self._ocr = ocr
        self._scale = monitor_height / REFERENCE_SIZE[1]
        self._last_heading = None
        self._heading_matches = False
        self._clear_since = None
        self._open_panels = set()
        self.blocked = True

    def observe(self, panels, pause, hud, now):
        have_panels = panels is not None and panels.size
        have_pause = pause is not None and pause.size
        have_hud = hud is not None and hud.size
        if have_panels:
            self._open_panels = _visible_panels(panels, self._scale, self._open_panels)
        visible = bool(self._open_panels)
        if not visible and have_pause:
            heading = _heading_crop(pause, self._scale)
            visible = heading is not None and self._read_heading(*heading)
        if visible or (have_hud and not _gameplay_hud_visible(hud)):
            self.blocked = True
            self._clear_since = None
        elif self.blocked:
            if not have_panels or not have_pause or not have_hud:
                self._clear_since = None
            elif self._clear_since is None:
                self._clear_since = now
            elif now - self._clear_since >= _RESUME_DELAY:
                self.blocked = False
        return self.blocked

    def _read_heading(self, mask, gray):
        signature = mask.shape, mask.tobytes()
        if signature == self._last_heading:
            return self._heading_matches
        if self._ocr is None:
            return False
        image = np.pad(gray, 3, constant_values=255)
        image = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        height, width = image.shape
        try:
            reads = self._ocr.recognize(
                image, horizontal_list=[[0, width, 0, height]], free_list=[],
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz ", detail=1,
                contrast_ths=0.0,
            )
        except (RuntimeError, ValueError, TypeError, IndexError):
            return False
        text = "".join(read[1] for read in reads)
        self._heading_matches = re.sub(r"[^A-Z]", "", text.upper()) == "GAMEPAUSED"
        self._last_heading = signature
        return self._heading_matches
