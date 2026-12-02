"""Read the three native charm slots and their available-use counters."""

import json
import re
from functools import lru_cache
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image

from va_assets import asset_join, clear_asset_cache, open_asset_image, read_asset_text, resolve_asset_dir
from va_config import APP_DIR, CHARM_SLOT_COUNT, DATA_DIR, REFERENCE_SIZE
from va_debuff_detection import _badge_digit_scores, recognize_badges


CHARM_SCAN_INTERVAL = 0.20
CHARM_ART_SIZE = 42

# Native HUD coordinates at 1920x1080. The strip is anchored to the
# bottom-left interface, so its size and offsets follow the screen height.
_NATIVE_BOX = (338, 1012, 494, 1067)
_NATIVE_FIRST_SLOT = 6
_NATIVE_SLOT_PITCH = 50
_SLASH = np.zeros((13, 5), dtype=np.uint8)
cv2.line(_SLASH, (3, 0), (0, 12), 240, 1, cv2.LINE_AA)


class CharmView(NamedTuple):
    artwork: str | bytes
    charges: tuple[int, int] | None


def charm_capture_box(height):
    scale = height / REFERENCE_SIZE[1]
    return tuple(round(edge * scale) for edge in _NATIVE_BOX)


@lru_cache(maxsize=1)
def _icon_paths():
    root = resolve_asset_dir("va_assets/va_charms", APP_DIR, DATA_DIR)
    entries = json.loads(read_asset_text(asset_join(root, "charms.json"), encoding="utf-8"))
    return {entry["name"]: asset_join(root, entry["icon"]) for entry in entries}


@lru_cache(maxsize=1)
def sample_charms():
    paths = _icon_paths()
    return (CharmView(paths["For Utopia"], (2, 2)),
            CharmView(paths["The Fall of the Axe"], (2, 2)),
            CharmView(paths["The Black Cat"], (0, 1)))


@lru_cache(maxsize=1)
def _art_templates():
    entries = []
    for path in dict.fromkeys(_icon_paths().values()):
        with open_asset_image(path) as source:
            artwork = source.convert("RGBA")
        for size in (40, CHARM_ART_SIZE, 44):
            # Use the upper part of the icon to exclude the charge label.
            rgba = np.asarray(artwork.resize((size, size), Image.Resampling.LANCZOS))[:29]
            bgr = np.ascontiguousarray(rgba[:, :, 2::-1])
            mask = np.ascontiguousarray((rgba[:, :, 3] > 205).astype(np.uint8))
            entries.append((path, bgr, mask))
    clear_asset_cache()
    return tuple(entries)


def _match_artwork(art):
    scores = {}
    for path, template, mask in _art_templates():
        similarity = cv2.matchTemplate(art, template, cv2.TM_CCORR_NORMED, mask=mask)
        similarity[~np.isfinite(similarity)] = 0
        score = float(similarity.max())
        scores[path] = max(scores.get(path, 0.0), score)
    (path, best), (_, second) = sorted(scores.items(), key=lambda match: match[1], reverse=True)[:2]
    return path if best >= 0.915 and best - second >= 0.028 else ""


def _native_digit(ink):
    for threshold in (100, 145):
        _, labels, stats, _ = cv2.connectedComponentsWithStats((ink >= threshold).astype(np.uint8))
        components = [i for i, (_, _, w, h, area) in enumerate(stats[1:], 1) if h >= 7 and w <= 8 and area >= 9]
        if len(components) != 1:
            continue
        component = components[0]
        x, y, w, h, _ = stats[component]
        glyph = np.where(labels == component, ink, 0)[y:y + h, x:x + w]
        scores = _badge_digit_scores(glyph)
        if scores is None:
            continue
        best, second = np.argsort(scores)[:2]
        if scores[best] <= 0.26 and scores[second] - scores[best] >= 0.05:
            return int(best)
    return None


def _read_native_counter(badge):
    ink = np.clip((badge.astype(np.int16) - 95) * 2, 0, 255).astype(np.uint8)
    similarity = cv2.matchTemplate(ink[2:, 5:19], _SLASH, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(similarity)
    if score < 0.69:
        return None
    x += 5
    y += 2
    current = _native_digit(ink[y:y + 11, max(0, x - 9):x])
    maximum = _native_digit(ink[y:y + 11, x + 4:])
    if current is not None and maximum is not None and 0 <= current <= maximum and maximum > 0:
        return current, maximum
    return None


def _read_charge_pairs(ocr, badges):
    pairs = {slot: pair for slot, badge in badges.items() if (pair := _read_native_counter(badge)) is not None}
    # Reduce the contrast of the icon behind the label. The second pass keeps
    # more of the dim stroke edges, which helps on scaled or compressed frames.
    for left, top, floor, contrast in ((5, 0, 100, 3), (4, 2, 82, 2), (1, 0, 116, 4)):
        pending = {
            slot: np.clip((badge[top:, left:].astype(np.int16) - floor) * contrast, 0, 255).astype(np.uint8)
            for slot, badge in badges.items() if slot not in pairs
        }
        if not pending:
            break
        reads = recognize_badges(ocr, pending, "0123456789/", min_confidence=0.28)
        for slot, text in reads.items():
            match = re.fullmatch(r"([0-9]{1,2})/([0-9]{1,2})", text)
            if match:
                current, maximum = map(int, match.groups())
                if 0 <= current <= maximum and maximum > 0:
                    pairs[slot] = current, maximum
    return pairs


class CharmDetector:
    """Match artwork and run OCR only when the appearance of a slot changes."""

    def __init__(self, ocr):
        self._ocr = ocr
        self.clear()

    def clear(self):
        self._art_signatures = [None] * CHARM_SLOT_COUNT
        self._artwork = [""] * CHARM_SLOT_COUNT
        self._badge_ink = [None] * CHARM_SLOT_COUNT
        self._views = [None] * CHARM_SLOT_COUNT
        self._last_bgr = None

    def detect(self, frame):
        width, height = _NATIVE_BOX[2] - _NATIVE_BOX[0], _NATIVE_BOX[3] - _NATIVE_BOX[1]
        bgr = frame[:, :, :3]
        if bgr.shape[:2] != (height, width):
            bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)
        if self._last_bgr is not None and np.array_equal(bgr, self._last_bgr):
            return tuple(self._views)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        changed = {}
        for slot in range(CHARM_SLOT_COUNT):
            x = _NATIVE_FIRST_SLOT + slot * _NATIVE_SLOT_PITCH
            badge = gray[34:52, x + 19:x + 41]
            # Empty sockets have no light charge glyphs. Avoid matching their
            # engraving against the artwork catalog at all.
            if np.count_nonzero(badge[:, 5:] >= 125) < 14:
                self._views[slot] = self._art_signatures[slot] = self._badge_ink[slot] = None
                self._artwork[slot] = ""
                continue

            art = bgr[6:41, x - 3:x + 45]
            signature = cv2.resize(art[:29], (16, 10), interpolation=cv2.INTER_AREA)
            previous_art = self._art_signatures[slot]
            art_changed = previous_art is None or cv2.absdiff(signature, previous_art).mean() >= 4.0
            if art_changed:
                self._art_signatures[slot] = signature
                self._artwork[slot] = _match_artwork(art)

            ink = cv2.threshold(badge[:, 5:], 100, 0, cv2.THRESH_TOZERO)[1]
            previous_ink = self._badge_ink[slot]
            if art_changed or previous_ink is None or cv2.absdiff(ink, previous_ink).mean() >= 5.0:
                self._badge_ink[slot] = ink
                changed[slot] = badge

        pairs = _read_charge_pairs(self._ocr, changed)
        for slot in changed:
            charges = pairs.get(slot)
            artwork = self._artwork[slot]
            if charges is not None and not artwork:
                x = _NATIVE_FIRST_SLOT + slot * _NATIVE_SLOT_PITCH
                crop = bgr[9:9 + CHARM_ART_SIZE, x:x + CHARM_ART_SIZE]
                artwork = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).tobytes()
            self._views[slot] = CharmView(artwork, charges) if artwork else None
        self._last_bgr = bgr.copy()
        return tuple(self._views)
