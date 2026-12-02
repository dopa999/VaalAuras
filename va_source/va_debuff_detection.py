"""Recognize the game's second status row from a narrow BGR screen capture."""

import re
import time
from collections import Counter, OrderedDict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from va_assets import asset_join, clear_asset_cache, is_asset_uri, open_asset_image, read_asset_text
from va_buff_badges import BUFF_BADGE_TYPES
from va_debuff_tracking import CAPTURED_ICON_SIZE, DebuffObservation


# The debuff row has a 60 px frame around approximately 48 px of artwork.
# Coordinates use the 1080p reference HUD. The game preserves square icons.
_HUD_HEIGHT = 1080
_ROW_TOP = 88
_ROW_BOTTOM = 189
_FIRST_CENTER = 43.5
_SLOT_PITCH = 72.25
_ART_Y = 123.5
_ART_EDGE = 49
_ART_INSET = 0.10
_ART_SAMPLE_SIZE = 12
_FRAME_SAMPLE_SIZE = 64
_FRAME_EDGE_INSET = 13
_FRAME_EDGE_THRESHOLD = 0.45
# Magnitudes can start at y=143 on the native 1080p HUD. Keep the tops of
# the glyphs, especially 3 and 5, whose lower strokes are similar.
_BADGE_TOP = 140
_BADGE_SPLIT = 164
_BADGE_BOTTOM = 187
_BADGE_HALF_WIDTH = 22
_ART_CORRECTIONS = (
    (0, 0, 0), (-2, 0, 0), (2, 0, 0), (0, -2, 0), (0, 2, 0),
    (-2, -2, 0), (-2, 2, 0), (2, -2, 0), (2, 2, 0),
    (0, 0, -3), (0, 0, 3),
    # The in-game freeze buildup meter packs the following icons closer to the left.
    (-4, 0, 0), (-6, 0, 0), (-8, 0, 0),
)
_CANONICAL_NAMES = ("Burning", "Ignited", "Shocked", "Chilled", "Frozen")
_MAGNITUDE_BADGES = {
    "Shocked", "Shocking Aura", "Charged Tornado", "Chilled", "Chilling Aura",
    "Cold Exposure", "Fire Exposure", "Lightning Exposure", "Elemental Exposure",
    "Elemental Weakness", "Flammability", "Enfeeble",
    "Conductivity", "Despair", "Hypothermia", "Punishment", "Temporal Chains", "Vulnerability",
}
_FLAT_BADGES = {
    "Armour Break", "Burning Arrow", "Corrupted Blood", "Critical Weakness", "Detonation Imminent",
    "Ensnared", "Essence of Misery", "Explosive Retch", "Fearful", "Gruelling Madness", "Impaled",
    "Overencumbered", "Petrification", "Plague", "Screech", "Shrink", "Toxic Rain Spore Pod",
    "Aukuna's Hunt", "Blood Ritual", "Branching Affliction", "Darkness", "Diluting Touch",
    "Eroding Touch", "Fading Flesh", "Grappled", "Impedance", "Paralysing Touch", "Portent Vapors",
    "Ruin", "Soul Drain", "Soulfire", "Toxic Vines", "Vaal Soul Core", "Wasting Touch", "Webbed", "Withered",
    # A conditional count. Treat it as present only when the HUD has a numeric badge.
    "Poisoned",
}
_BADGE_CACHE_SIZE = 128
_SLOT_MATCH_CACHE_SIZE = 64
_CLEAR_ARTWORK_MIN_SCORE = 0.76
_CLEAR_ARTWORK_MIN_LEAD = 0.12
_NO_BADGE = (None, None, None)
_COUNT_KINDS = ("count", "count_or_timer", "mixed", "mixed_or_timer", "buff_badge", "buff_value")
_TIMER_KINDS = ("timer", "buff_timer")
_VALUE_KINDS = ("count", "percent", "mixed", "buff_value")


def _art_signature(image, box):
    left, top, right, bottom = box
    inset_x, inset_y = (right - left) * _ART_INSET, (bottom - top) * _ART_INSET
    x0, y0, x1, y1 = left + inset_x, top + inset_y, right - inset_x, bottom - inset_y
    if isinstance(image, np.ndarray):
        h, w = image.shape[:2]
        ix0 = max(0, int(np.floor(x0)) - 1)
        iy0 = max(0, int(np.floor(y0)) - 1)
        ix1 = min(w, int(np.ceil(x1)) + 2)
        iy1 = min(h, int(np.ceil(y1)) + 2)
        sub = image[iy0:iy1, ix0:ix1]
        sx = (x1 - x0) / _ART_SAMPLE_SIZE
        sy = (y1 - y0) / _ART_SAMPLE_SIZE
        matrix = np.array(
            ((sx, 0.0, (x0 - ix0) + 0.5 * sx - 0.5),
             (0.0, sy, (y0 - iy0) + 0.5 * sy - 0.5)),
            dtype=np.float32,
        )
        artwork = cv2.warpAffine(
            sub, matrix, (_ART_SAMPLE_SIZE, _ART_SAMPLE_SIZE),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return artwork.reshape(-1)
    artwork = image.resize(
        (_ART_SAMPLE_SIZE, _ART_SAMPLE_SIZE), Image.Resampling.BILINEAR,
        box=(x0, y0, x1, y1),
    )
    return np.frombuffer(artwork.tobytes(), dtype=np.uint8)


def _rim_border_mask(rgb, rim_channel, *, strict=False, loose=False):
    if rim_channel == "gold":
        red = rgb[:, :, 0]
        green = rgb[:, :, 1]
        blue = rgb[:, :, 2]
        min_rg = cv2.min(red, green)
        rg_diff = cv2.absdiff(red, green)
        rg_over_b = cv2.subtract(min_rg, blue)
        if loose:
            return (red >= 45) & (green >= 42) & (rg_over_b >= 14) & (rg_diff <= 36)
        if strict:
            return (red >= 80) & (green >= 76) & (rg_over_b >= 32) & (rg_diff <= 24)
        return (red >= 72) & (green >= 68) & (rg_over_b >= 24) & (rg_diff <= 26)
    rim = rgb[:, :, rim_channel]
    other_max = cv2.max(rgb[:, :, (rim_channel + 1) % 3], rgb[:, :, (rim_channel + 2) % 3])
    diff = cv2.subtract(rim, other_max)
    if loose:
        excess = 14 if rim_channel == 2 else 24
        return (rim >= 45) & (diff >= excess)
    if rim_channel == 2:
        # Pale silver-blue buff frames (e.g. Ghost Dance) exceed max(R, G) by ~18-20.
        excess = 22 if strict else 15
        return (rim >= 65) & (diff >= excess)
    return (rim >= 65) & (diff >= 28)


def _has_debuff_frame(patch, rim_channel, threshold, *, strict=False):
    def has_edge(strip, *, reverse=False):
        mask = _rim_border_mask(strip, rim_channel, strict=strict)
        if not mask.any():
            return False
        coverage = mask.sum(axis=1) * (1.0 / mask.shape[1])
        if reverse:
            coverage = coverage[::-1]
        # The bottom rim of the freeze meter can sit four pixels from the sample edge.
        baseline = (coverage[:7] + coverage[1:8] + coverage[2:9]) * (1.0 / 3.0)
        return bool(np.any(coverage[4:11] - baseline >= threshold))

    inset = _FRAME_EDGE_INSET
    if not (has_edge(patch[:11, inset:-inset]) or has_edge(patch[-11:, inset:-inset], reverse=True)):
        return False
    return (has_edge(patch[inset:-inset, :11].swapaxes(0, 1))
            or has_edge(patch[inset:-inset, -11:].swapaxes(0, 1), reverse=True))


def _possible_frame_rims(frame, center_y, scale, *, rim_channel=0):
    # A valid rim must cover at least 45% of the center 38 samples.
    # Count source pixels that could contribute after bilinear resizing. Widen
    # the band for the alignment offsets, filter support, and pixel rounding.
    support = max(1.0, scale)
    inset_span = _FRAME_SAMPLE_SIZE / 2 - _FRAME_EDGE_INSET
    # frame is BGR(A): blue=0, green=1, red=2.
    blue, green, red = frame[:, :, 0], frame[:, :, 1], frame[:, :, 2]
    if rim_channel == "gold":
        min_rg = cv2.min(red, green)
        mask = (
            (red >= 72) & (green >= 68)
            & (cv2.subtract(min_rg, blue) >= 24)
            & (cv2.absdiff(red, green) <= 28)
        ).astype(np.uint8)
    elif rim_channel == 2:
        # 2*B - R - G >= 26  <=>  B >= 58 and (2*B - R - G >= 26)
        b16 = blue.astype(np.int16)
        mask = ((blue >= 58) & (2 * b16 - red - green >= 26)).astype(np.uint8)
    else:
        # rim_channel 0 -> red (ch 2 in BGR), rim_channel 1 -> green (ch 1 in BGR)
        bgr_idx = 2 - rim_channel
        rim16 = frame[:, :, bgr_idx].astype(np.int16)
        oa = frame[:, :, (bgr_idx + 1) % 3]
        ob = frame[:, :, (bgr_idx + 2) % 3]
        mask = (2 * rim16 - oa - ob >= 52).astype(np.uint8)
    required = int(np.ceil((_FRAME_SAMPLE_SIZE - 2 * _FRAME_EDGE_INSET) * _FRAME_EDGE_THRESHOLD))
    samples_per_pixel = int(np.ceil(2 * support / scale))
    minimum = (required + samples_per_pixel - 1) // samples_per_pixel
    spread = np.ones((1, 2 * int(np.ceil(support)) + 1), np.uint8)

    radius = (inset_span + 2) * scale + support + 1
    band = mask[max(0, int(center_y - radius)):int(np.ceil(center_y + radius)) + 1]
    vertical = cv2.dilate(band, spread).sum(axis=0) >= minimum
    horizontal = np.zeros(frame.shape[1], dtype=bool)
    if vertical.any():
        # Test each possible edge row individually. Red scenery spread across
        # adjacent rows cannot form a horizontal frame edge after resizing.
        span = 2 * int(np.ceil(inset_span * scale + support + 1)) + 1
        radius = 7 * scale + 1
        for edge in (center_y - 25 * scale, center_y + 25 * scale):
            top = max(0, int(edge - radius))
            bottom = min(len(mask), int(np.ceil(edge + radius)) + 1)
            if top >= bottom:
                continue
            pad = spread.size // 2
            start = max(0, top - pad)
            band = cv2.dilate(mask[start:bottom + pad], spread.T)
            counts = cv2.boxFilter(band[top - start:bottom - start], cv2.CV_16U, (span, 1),
                                   normalize=False, borderType=cv2.BORDER_CONSTANT)
            horizontal |= (counts >= minimum).any(axis=0)
    return horizontal, vertical


def _normalize_artwork(samples):
    rgb = np.asarray(samples, dtype=np.float32).reshape(len(samples), -1, 3) / 255.0
    mean_rgb = rgb.mean(axis=1)
    values = rgb.reshape(len(samples), -1)
    values = values - values.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norm, 0.01), mean_rgb


def _capture_framed_icon(image, cx, cy, scale, *, rim_channel=0):
    """Include the animated perimeter even when the meter is off-center in its slot."""
    half = 35 * scale
    box = (max(0, cx - half), max(0, cy - half),
           min(image.width, cx + half), min(image.height, cy + half))
    patch = image.resize((70, 70), Image.Resampling.BILINEAR, box=box)
    rim = _rim_border_mask(np.asarray(patch), rim_channel, loose=True)

    def bounds(mask):
        # Search outside the art. Both the dark track and its lit segment count.
        coverage = mask[:, 21:49].mean(axis=1)
        near = int(coverage[2:17].argmax()) + 2
        far = int(coverage[53:68].argmax()) + 53
        return max(0, near - 4), min(70, far + 5)

    left, right = bounds(rim.T)
    top, bottom = bounds(rim)
    return patch.resize((CAPTURED_ICON_SIZE, CAPTURED_ICON_SIZE), Image.Resampling.LANCZOS,
                        box=(left, top, right, bottom)).tobytes()


def _timer_seconds(minutes, seconds):
    if minutes and seconds and len(minutes) <= 3 and len(seconds) == 2 and int(seconds) < 60:
        return int(minutes) * 60 + int(seconds)
    return None


def _trim_badge(glyphs, threshold=70):
    ys, xs = np.where(glyphs >= threshold)
    if not xs.size:
        return None
    return glyphs[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


# Antialiasing levels (0–9) from native HUD digits. The badge and resource rows
# use the same numeral shapes, with the resource row supplying larger samples.
_HUD_DIGITS = (
    "0069940 0794993 0940097 5900099 7900089 6900089 5940097 0980393 0598950 0005000",
    "0069 8999 4059 0059 0059 0059 0059 0059 0059",
    "599840 950990 000790 000890 000950 008800 069000 480000 999995",
    "0689850 0960990 0000790 0000960 0009940 0000990 0000695 0000693 0000980 3779700 0430000",
    "0000960 0008970 0058970 0090970 0770970 0900970 7977998 6777995 0000970 0000970 0000530",
    "79999940 79777400 77000000 97000000 99996000 00599800 00009930 00009950 00009950 00009900 "
    "00089700 56997000 77600000",
    "00058973 00898789 07970000 09900000 59700000 79689980 99855899 99500099 99500089 79700079 "
    "49900089 09940097 03999970 00045000",
    "39999997 07888993 00000990 00002940 00007900 00009600 00069000 00097000 00492000 00990000 "
    "03940000 08900000 07400000",
    "0266750 0980094 0980093 0896680 0099900 0497990 0930698 4900089 3940097 0798980 0005000",
    "00035000 04999950 09700993 79000598 99000099 99000099 99500099 69940599 07999699 00000099 "
    "00000696 30000990 88579940 07998000",
)
# Compact HUD rendering can give these numerals a narrower shape than the
# resource-row samples above.
_COMPACT_BADGE_DIGITS = (
    (0, "026750 074493 380085 570075 570075 283183 056650"),
    (5, "589990 897750 750000 886300 258960 000990 000893 000890 000970 679700 450000"),
    (5, "13330 49881 46210 37630 02592 00194 00292 13570 36410"),
    (6, "028663 186000 293220 485682 592085 383075 175172 036640"),
    (7, "3977777 0689898 0000392 0000890 0000940 0006900 0009600 0059000 0088000 0493000"),
    (9, "0078840 0870890 2930096 4900098 5950099 0995598 0377497 0000495 0000990 3879930 0265000"),
)


@lru_cache(maxsize=1)
def _digit_templates():
    samples = (*_HUD_DIGITS, *(sample for _, sample in _COMPACT_BADGE_DIGITS))
    images = [np.array([list(row) for row in digit.split()], dtype=np.float32) / 9 for digit in samples]
    shapes = np.stack([cv2.resize(image, (12, 18)) for image in images])
    aspect = np.array([image.shape[1] / image.shape[0] for image in images])
    return shapes, aspect


def _badge_digit_scores(glyph):
    if glyph is None:
        return None
    height, width = glyph.shape
    ratio = width / height
    if height < 5 or not 0.22 <= ratio <= 0.95:
        return None
    templates, aspect = _digit_templates()
    contrast = max(100, min(175, float(glyph.max()) - 48))
    ink = np.clip((glyph.astype(np.float32) - 48) / contrast, 0, 1)
    shape = cv2.resize(ink, (12, 18))
    error = np.abs(templates - shape)
    # The upper-left stem separates 5 from 3 even when antialiasing makes
    # their top, middle and bottom strokes look alike.
    stem_error = error[:, 3:8, :4].mean(axis=(1, 2))
    # The bottom-right baseline separates 2 from 7 at compact HUD sizes.
    base_error = error[:, 14:, 4:].mean(axis=(1, 2))
    scores = (0.80 * error.mean(axis=(1, 2)) + 0.12 * stem_error
              + 0.08 * base_error + 0.20 * np.abs(aspect - ratio))
    digits = scores[:10].copy()
    np.minimum.at(digits, [digit for digit, _ in _COMPACT_BADGE_DIGITS], scores[10:])
    return digits


def _badge_digit_views(glyphs):
    """Segment full-height digits at several brightness cutoffs."""
    if glyphs is None or min(glyphs.shape) < 2 or glyphs.shape[0] < 6:
        return
    height, width = glyphs.shape
    peak = int(glyphs.max())
    thresholds = dict.fromkeys(
        max(76, round(peak * fraction)) for fraction in (0.42, 0.56, 0.58, 0.72, 0.83, 0.89)
    )
    for threshold in thresholds:
        columns = np.flatnonzero((glyphs >= threshold).any(axis=0))
        if not columns.size:
            continue
        gaps = np.flatnonzero(np.diff(columns) > 1)
        cuts = []
        for gap in gaps:
            low, high = columns[gap] + 1, columns[gap + 1]
            middle = (low + high) // 2
            cuts.append(range(max(low, middle - 1), min(high, middle + 1) + 1))
        digits = _best_badge_digit_cuts(glyphs, (*cuts, (width,)), max(76, round(threshold * 0.70)), height)
        if digits:
            yield np.stack(digits)


def _best_badge_digit_cuts(glyphs, cuts, cutoff, height):
    # A blank column at a high cutoff can still contain an antialiased
    # stroke. Try each nearby split and keep the best fit across the line.
    paths = {0: (0.0, ())}
    for candidates in cuts:
        next_paths = {}
        for right in candidates:
            best_cost = float("inf")
            for left, (cost, digits) in paths.items():
                glyph = _trim_badge(glyphs[:, left:right], cutoff)
                if glyph is None or glyph.shape[0] < max(6, height * 0.72):
                    continue
                scores = _badge_digit_scores(glyph)
                if scores is None:
                    continue
                cost += float(scores.min())
                if cost < best_cost:
                    best_cost = cost
                    next_paths[right] = (cost, (*digits, scores))
        if not next_paths:
            return ()
        paths = next_paths
    return next(iter(paths.values()))[1]


def _read_badge_digits(glyphs):
    """Read consistently distinguishable digits, or defer to badge OCR."""
    readings = {}
    for scores in _badge_digit_views(glyphs):
        order = np.argsort(scores, axis=1)[:, :2]
        best, other = np.take_along_axis(scores, order, axis=1).T
        votes = readings.setdefault(len(scores), [Counter() for _ in scores])
        for index in np.flatnonzero((best <= 0.26) & (other - best >= 0.045)):
            votes[index][int(order[index, 0])] += 1

    # Different digits can be clearest at different cutoffs. Only combine
    # views that agree on the number of glyphs.
    accepted = []
    for votes in readings.values():
        digits = []
        for tally in votes:
            if not tally:
                break
            digit, support = tally.most_common(1)[0]
            if support < 2 or support <= tally.total() / 2:
                break
            digits.append(str(digit))
        else:
            accepted.append("".join(digits))
    return accepted[0] if len(accepted) == 1 else None


def _read_timer_seconds_digits(glyphs):
    text = _read_badge_digits(glyphs)
    if text is not None and len(text) == 2:
        return text

    # Timer seconds always have two digits, even when their strokes touch.
    height, width = glyphs.shape
    scores = _best_badge_digit_cuts(glyphs, (range(2, width - 1), (width,)), 76, height)
    if not scores:
        return None
    digits = []
    for row in scores:
        best, other = np.argsort(row)[:2]
        if row[best] > 0.16 or row[other] - row[best] < 0.08:
            return None
        digits.append(str(best))
    return "".join(digits)


def _badge_digits_support(glyphs, text):
    # Agreement between OCR passes is insufficient if both misread the
    # same digit. Check the shape of every digit the OCR returned.
    expected = np.array([int(digit) for digit in text])
    for scores in _badge_digit_views(glyphs):
        if len(scores) == len(expected):
            chosen = scores[np.arange(len(expected)), expected]
            if np.all((chosen <= 0.35) & (chosen - scores.min(axis=1) <= 0.055)):
                return True
    return False


def _timer_parts(glyphs, scale):
    height, width = glyphs.shape
    columns = {}
    low = max(2, round(width - 18 * scale))
    high = min(width - 3, round(width - 11 * scale))
    for cutoff in (98, 76):
        for x in range(low, high + 1):
            rows = np.flatnonzero(glyphs[:, x] >= cutoff)
            if len(rows) < 2:
                continue
            gaps = np.flatnonzero(np.diff(rows) > 1)
            if len(gaps) != 1:
                continue
            split = gaps[0] + 1
            # The colon's two dots sit between the tops and bottoms of the digits.
            if (rows[0] > 0 and rows[0] < height / 2 < rows[-1]
                    and max(split, len(rows) - split) <= round(height / 3)
                    and rows[-1] - rows[0] >= height * 0.35):
                columns.setdefault(x, cutoff)
    if not columns:
        return None
    expected = width - 15.5 * scale
    best = min(columns, key=lambda x: (-columns[x], abs(x - expected)))
    left = best - (best - 1 in columns)
    right = best + (best + 1 in columns) + 1
    minutes = glyphs[:, :left]
    seconds = glyphs[:, right:]
    if not np.any(minutes >= 98) or not np.any(seconds >= 98):
        return None
    return minutes, seconds


def _magnitude_digits(glyphs, scale):
    width = glyphs.shape[1]
    # Leave the percent glyph out without cutting into the last digit at small HUD sizes.
    suffix_width = 10 if scale < 0.8 else 11.5
    cut = width - max(1, round(suffix_width * scale))
    tolerance = max(2, round(3 * scale))
    gaps = [x for x in range(max(2, cut - tolerance), min(width - 2, cut + tolerance + 1))
            if glyphs[:, x].max() < 70]
    if gaps:
        cut = min(gaps, key=lambda x: abs(x - cut))
    return _trim_badge(glyphs[:, :cut]) if cut > 0 else None


# The diagonal stroke and two offset loops distinguish a percent sign from
# wide digits. Preserve several renderings of that shape at small HUD sizes.
_PERCENT_SHAPES = np.stack(
    [cv2.resize(np.array([[mark == "#" for mark in row] for row in sample.split()],
                         dtype=np.float32), (12, 12)) for sample in (
        """.###...#.. .#.##..#.. ##..#.#... .#.####... .###.#.##.
           ....#.#..# ...##.#..# ...#..#..# ..#....##.""",
        """####..#.. #.##..#.. #.##.#... ###.#.... ....#.##.
           ...#.#.## ..#..#..# ..#..#.## .#...###.""",
        """.##...#.. #.##..#.. #..#.#... #.##.#... ###.#....
           ......##. ...#.#.## ..#..#..# ..#..#.## .#...###.""",
        """.###...##.. ##.##..#... ##.##.##... .###.##.... .....#.###.
           ....#.##.## ...##.##.## ...#..##.## ..#....###.""",
        """............ .###.....##. ##.##...##.. #...#..##... #...#..##...
           ##.##.##.... .###.##..... .....#..###. ....##.##.## ...##..#...#
           ...#...#...# ..#....##.## .##.....###.""",
    )],
)
_COMPACT_PERCENTS = (
    "39790007800 90087009000 90088095000 95084680000 49863900000 00009468960 "
    "00077390390 00490780095 00930690090 08700098860 00000004000",
    "5650260 7192550 9287700 5758331 0077767 0566609 1812975",
)
_PERCENT_SHAPES = np.concatenate((_PERCENT_SHAPES, *(
    cv2.resize(
        np.array([list(row) for row in sample.split()], dtype=np.float32) / 9, (12, 12),
    )[None] for sample in _COMPACT_PERCENTS
)))


def _percent_digits(glyphs):
    height, width = glyphs.shape
    if width < height * 1.15:
        return None
    min_width = max(3, round(height * 0.75))
    max_width = min(width - 2, round(height * 1.45))
    best = 0.215
    number = None
    for suffix_width in range(min_width, max_width + 1):
        cut = width - suffix_width
        suffix = _trim_badge(glyphs[:, cut:])
        if suffix is None or suffix.shape[0] < height * 0.8:
            continue
        contrast = max(90.0, min(165.0, float(suffix.max()) - 42.0))
        ink = np.clip((suffix.astype(np.float32) - 48.0) / contrast, 0, 1)
        shape = cv2.resize(ink, (12, 12))
        score = np.abs(_PERCENT_SHAPES - shape).mean(axis=(1, 2)).min()
        if score < best:
            prefix = _trim_badge(glyphs[:, :cut])
            if prefix is None or prefix.shape[0] < height * 0.75:
                continue
            best = score
            number = prefix
    return number


def _separate_minus(glyphs):
    """Read a detached minus from its shape, before OCR can merge it with a digit."""
    if glyphs is None:
        return glyphs, False
    for cutoff in (98, 135):
        ink = glyphs >= cutoff
        columns = np.flatnonzero(ink.any(axis=0))
        gaps = np.flatnonzero(np.diff(columns) > 1)
        height = glyphs.shape[0]
        if gaps.size:
            stop = columns[gaps[0]] + 1
            rows = np.flatnonzero(ink[:, :stop].any(axis=1))
            if (2 <= stop - columns[0] <= height * 0.76
                    and rows[-1] - rows[0] + 1 <= height * 0.35
                    and height * 0.3 <= rows.mean() <= height * 0.8):
                start = max(stop, columns[gaps[0] + 1] - 1)
                return _trim_badge(glyphs[:, start:]), True
        # At small scales the minus can touch the middle stroke of a following digit.
        if columns.size and columns[-1] - columns[0] >= height * 1.5:
            first = columns[0]
            rows = np.flatnonzero(ink[:, first])
            if rows[-1] - rows[0] + 1 <= height * 0.26 and height * 0.40 <= rows.mean() <= height * 0.80:
                stop = first + 1
                while stop < ink.shape[1] and np.array_equal(ink[:, stop], ink[:, first]):
                    stop += 1
                if 2 <= stop - first <= height * 0.80:
                    digit = _trim_badge(glyphs[:, stop:])
                    if digit is not None and digit.shape[0] >= height * 0.78:
                        return digit, True
    return glyphs, False


def _fits_magnitude_width(glyphs, digits, scale):
    if glyphs is None:
        return False
    width = glyphs.shape[1]
    return 3 * scale * len(digits) <= width <= (9 * len(digits) + 3) * scale


@lru_cache(maxsize=2)
def load_debuff_icons(icons_dir, list_path):
    """Load detector templates and map every shared icon name to its recognized name."""
    names = dict.fromkeys(line.strip() for line in
                          read_asset_text(list_path, encoding="utf-8-sig").splitlines() if line.strip())
    ordered_names = [name for name in _CANONICAL_NAMES if name in names]
    ordered_names.extend(name for name in names if name not in _CANONICAL_NAMES)
    signatures = {}
    aliases = {}
    for asset_name in ordered_names:
        path = asset_join(icons_dir, f"{asset_name}.png")
        try:
            with open_asset_image(path) as source:
                artwork = source.convert("RGBA")
                image = Image.new("RGB", artwork.size)
                image.paste(artwork, mask=artwork.getchannel("A"))
                signature = _art_signature(image, (0, 0, *image.size))
        except (OSError, ValueError):
            continue
        name = asset_name.replace("_", " ")
        resolved = path if is_asset_uri(path) else str(Path(path).resolve())
        canonical, _, _ = signatures.setdefault(signature.tobytes(), (name, resolved, signature))
        aliases[name] = canonical
    clear_asset_cache()
    if not signatures:
        raise ValueError("No usable status icons were found.")
    return tuple(signatures.values()), aliases


def recognize_badges(ocr, glyphs, allowlist, cutoff=None, *, min_confidence=0.25):
    if not glyphs or ocr is None:
        return {}
    images = []
    for badge in glyphs.values():
        if cutoff is not None:
            badge = (badge >= cutoff).astype(np.uint8) * 255
        image = Image.fromarray(255 - np.pad(badge, 1))
        image = image.resize((image.width * 5, image.height * 5), Image.Resampling.BICUBIC)
        images.append(image)
    row_height = max(image.height for image in images)
    width = max(image.width for image in images)
    panel = Image.new("L", (width, row_height * len(images)), 255)
    boxes = []
    for row, image in enumerate(images):
        y = row * row_height
        panel.paste(image, (0, y))
        boxes.append([0, image.width, y, y + image.height])
    try:
        reads = ocr.recognize(
            np.asarray(panel), horizontal_list=boxes, free_list=[],
            allowlist=allowlist, contrast_ths=0.0, batch_size=min(8, len(boxes)), detail=1,
        )
    except (RuntimeError, ValueError, TypeError, IndexError):
        return {}
    keys = tuple(glyphs)
    values = {}
    for box, text, confidence in reads:
        row = int(box[0][1]) // row_height
        if 0 <= row < len(keys) and confidence >= min_confidence:
            values[keys[row]] = text
    return values

class DebuffDetector:
    """Match bundled artwork, then read only the black badge under each match."""

    row_top, row_bottom = _ROW_TOP, _ROW_BOTTOM
    art_y = _ART_Y
    badge_top, badge_split, badge_bottom = _BADGE_TOP, _BADGE_SPLIT, _BADGE_BOTTOM
    rim_channels = (0,)  # Red in RGB.
    primary_corrections = ((0, 0, 0),)
    adjacent_frame_y_offsets = (0,)
    art_corrections = _ART_CORRECTIONS
    unknown_name = "Unidentified debuff"
    magnitude_badges, flat_badges = _MAGNITUDE_BADGES, _FLAT_BADGES
    default_count_badges = False
    load_icons = staticmethod(load_debuff_icons)

    def __init__(self, icons_dir, list_path, ocr):
        self._ocr = ocr
        self._badge_cache = OrderedDict()
        self._slot_match_cache = OrderedDict()
        self._inner_match_cache = OrderedDict()
        self._last_detect_key = None
        self._last_detect_frame = None
        self._last_detect_watch_w = 0
        self._last_detect_obs = ()
        self._last_detect_has_unread = False
        entries, aliases = self.load_icons(icons_dir, list_path)
        self._percent_badges = {aliases[name] for name in self.magnitude_badges if name in aliases}
        self._flat_badges = {aliases[name] for name in self.flat_badges if name in aliases}
        self._icons = tuple((name, path) for name, path, _ in entries)
        self._features, self._colors = _normalize_artwork([signature for _, _, signature in entries])
        self._features_t = np.ascontiguousarray(self._features.T)

    @classmethod
    def capture_box(cls, monitor_width, monitor_height):
        """Return the monitor-relative (left, top, width, height) of the whole row."""
        scale = monitor_height / _HUD_HEIGHT
        top = round(cls.row_top * scale)
        bottom = round(cls.row_bottom * scale)
        return 0, top, monitor_width, max(1, bottom - top)

    def _frame_color(self, image, x, y, scale, threshold=_FRAME_EDGE_THRESHOLD, *, strict=False):
        half = _FRAME_SAMPLE_SIZE / 2 * scale
        box = (x - half, y - half, x + half, y + half)
        if isinstance(image, np.ndarray):
            height, width = image.shape[:2]
            if box[0] < 0 or box[1] < 0 or box[2] > width or box[3] > height:
                return None
            if abs(scale - 1.0) < 1e-3:
                left = max(0, min(width - _FRAME_SAMPLE_SIZE, round(box[0])))
                top = max(0, min(height - _FRAME_SAMPLE_SIZE, round(box[1])))
                patch = image[top:top + _FRAME_SAMPLE_SIZE, left:left + _FRAME_SAMPLE_SIZE]
            else:
                x0, y0, x1, y1 = box
                sx = (x1 - x0) / _FRAME_SAMPLE_SIZE
                sy = (y1 - y0) / _FRAME_SAMPLE_SIZE
                matrix = np.array(
                    ((sx, 0.0, x0 + 0.5 * sx - 0.5),
                     (0.0, sy, y0 + 0.5 * sy - 0.5)),
                    dtype=np.float32,
                )
                patch = cv2.warpAffine(
                    image, matrix, (_FRAME_SAMPLE_SIZE, _FRAME_SAMPLE_SIZE),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REPLICATE,
                )
        else:
            if box[0] < 0 or box[1] < 0 or box[2] > image.width or box[3] > image.height:
                return None
            size = (_FRAME_SAMPLE_SIZE, _FRAME_SAMPLE_SIZE)
            patch = np.asarray(image.resize(size, Image.Resampling.BILINEAR, box=box))
        return next((channel for channel in self.rim_channels
                     if _has_debuff_frame(patch, channel, threshold, strict=strict)), None)

    def _rim_columns(self, band_rgb, active_channels=None):
        hits = np.zeros(band_rgb.shape[1], dtype=bool)
        red = band_rgb[:, :, 0]
        green = band_rgb[:, :, 1]
        blue = band_rgb[:, :, 2]
        for channel in self.rim_channels:
            if channel == "gold":
                channel_hits = (
                    (red >= 72) & (green >= 68)
                    & (cv2.subtract(cv2.min(red, green), blue) >= 24)
                    & (cv2.absdiff(red, green) <= 28)
                ).any(axis=0)
            elif channel == 2:
                channel_hits = ((blue >= 58) & (cv2.subtract(blue, cv2.max(red, green)) >= 13)).any(axis=0)
            elif channel == 1:
                channel_hits = ((green >= 55) & (cv2.subtract(green, cv2.max(red, blue)) >= 18)).any(axis=0)
            else:
                channel_hits = ((red >= 55) & (cv2.subtract(red, cv2.max(green, blue)) >= 18)).any(axis=0)
            if active_channels is not None and channel_hits.any():
                active_channels.add(channel)
            hits |= channel_hits
        return hits

    def _rim_channel_columns_bgr(self, band_bgr):
        """Return dict[channel -> 1D bool array of width] over a BGR(A) horizontal band."""
        blue, green, red = band_bgr[:, :, 0], band_bgr[:, :, 1], band_bgr[:, :, 2]
        out = {}
        for channel in self.rim_channels:
            if channel == "gold":
                out[channel] = (
                    (red >= 72) & (green >= 68)
                    & (cv2.subtract(cv2.min(red, green), blue) >= 24)
                    & (cv2.absdiff(red, green) <= 28)
                ).any(axis=0)
            elif channel == 2:
                out[channel] = ((blue >= 58) & (cv2.subtract(blue, cv2.max(red, green)) >= 13)).any(axis=0)
            elif channel == 1:
                out[channel] = ((green >= 55) & (cv2.subtract(green, cv2.max(red, blue)) >= 18)).any(axis=0)
            else:
                out[channel] = ((red >= 55) & (cv2.subtract(red, cv2.max(green, blue)) >= 18)).any(axis=0)
        return out

    def _artwork_scores(self, queries):
        features, colors = _normalize_artwork(queries)
        features_t = getattr(self, "_features_t", None)
        texture = features @ features_t if features_t is not None else np.einsum("ij,kj->ik", features, self._features)
        # Accumulate the three color distances directly in the query-by-icon matrix.
        color_error = np.abs(colors[:, 0, None] - self._colors[:, 0])
        for channel in (1, 2):
            color_error += np.abs(colors[:, channel, None] - self._colors[:, channel])
        return texture - 0.55 * (color_error / 3)

    def _scan_icons(self, frame, scale, row_top):
        normal_first = _FIRST_CENTER * scale
        matches, has_rims = self._match_icons(frame, scale, row_top, normal_first, report_rims=True)
        if not has_rims:
            return matches, row_top
        # Normal unshifted rows lock slot 0 cleanly near its nominal center; only
        # evaluate packed grids when a leading slot is missing or pulled left.
        needs_packed = not matches or matches[0][0] > 0 or any(
            match[1] is not None and match[1] - (normal_first + match[0] * _SLOT_PITCH * scale) <= -4 * scale
            for match in matches
        )
        if not needs_packed:
            return matches, row_top

        lead_width = min(frame.shape[1], int(np.ceil((_FIRST_CENTER + 3 * _SLOT_PITCH + 38) * scale)))
        lead_slice = frame[:, :lead_width]
        if lead_slice.shape[2] in (3, 4):
            lead_rgb = cv2.cvtColor(lead_slice, cv2.COLOR_BGR2RGB)
        else:
            lead_rgb = np.ascontiguousarray(lead_slice[:, :, 2::-1])
        y = self.art_y * scale - row_top

        def framed_slots(first):
            count = 0
            empty = 0
            for slot in range(4):
                cx = (first + slot * _SLOT_PITCH) * scale
                if self._frame_color(lead_rgb, cx, y, scale) is not None:
                    count += 1
                    empty = 0
                else:
                    empty += 1
                    if empty >= (3 if count == 0 else 2):
                        break
            return count

        # Buildup meters (e.g. Freeze buildup) occupy a narrower leading slot and
        # pack following debuffs ~7-8.5 reference pixels left per meter.
        packed_grids = (_FIRST_CENTER - 7.5, _FIRST_CENTER - 15.0)
        scores = [framed_slots(first) for first in packed_grids]
        best = max(scores)
        candidates = [matches]
        for first, score in zip(packed_grids, scores):
            if score == best and (best > 0 or first == _FIRST_CENTER - 7.5):
                candidates.append(self._match_icons(frame, scale, row_top, first * scale, lead_rgb))
        best_matches = max(candidates, key=lambda items: (
            sum(bool(match[3]) for match in items), len(items),
        ))
        return best_matches, row_top

    def _match_icons(self, frame, scale, row_top, first_center, image=None, *, report_rims=False):
        height, width = frame.shape[:2]
        # Every accepted icon needs a colored horizontal rim. Scan slot-by-slot
        # from the left so empty rows stop early without touching the full width.
        y = self.art_y * scale - row_top
        top_y0 = max(0, int(np.floor(y - 34 * scale)) - 1)
        top_y1 = min(height, int(np.ceil(y - 16 * scale)) + 1)
        bot_y0 = max(0, int(np.floor(y + 16 * scale)) - 1)
        bot_y1 = min(height, int(np.ceil(y + 34 * scale)) + 1)
        min_hits = max(1, int(6 * scale))
        pre_slots = []
        active_channels = set()
        active_right = 0
        empty_run = 0
        slot = 0
        # Compute per-channel rim column hits incrementally in non-overlapping chunks so
        # adjacent slots never re-scan overlapping columns or repeat uint8->int16 casts.
        scanned_x = 0
        ch_hits = {ch: np.zeros(width, dtype=bool) for ch in self.rim_channels}
        any_hits = np.zeros(width, dtype=bool)

        def ensure_scanned(target_right):
            nonlocal scanned_x
            if target_right <= scanned_x:
                return
            stop_x = min(width, max(target_right, scanned_x + 256))
            chunk_any = np.zeros(stop_x - scanned_x, dtype=bool)
            if top_y1 > top_y0:
                t_map = self._rim_channel_columns_bgr(frame[top_y0:top_y1, scanned_x:stop_x])
                for ch, col in t_map.items():
                    ch_hits[ch][scanned_x:stop_x] |= col
                    chunk_any |= col
            if bot_y1 > bot_y0:
                b_map = self._rim_channel_columns_bgr(frame[bot_y0:bot_y1, scanned_x:stop_x])
                for ch, col in b_map.items():
                    ch_hits[ch][scanned_x:stop_x] |= col
                    chunk_any |= col
            any_hits[scanned_x:stop_x] = chunk_any
            scanned_x = stop_x

        while True:
            center = first_center + slot * _SLOT_PITCH * scale
            if center + 21 * scale > width:
                break
            # Small pitch differences are visible farther along the row.
            drift = 2 * round((slot * 0.32 + 2) / 2)
            max_shift = max(8, drift)
            radius = (22 + max_shift) * scale + 2
            left = max(0, int(center - radius))
            right = min(width, int(np.ceil(center + radius)))
            ensure_scanned(right)
            if right <= left or int(any_hits[left:right].sum()) < min_hits:
                empty_run += 1
                if empty_run >= (3 if not pre_slots else 2):
                    break
                slot += 1
                continue
            empty_run = 0
            for ch in self.rim_channels:
                if ch_hits[ch][left:right].any():
                    active_channels.add(ch)
            pre_slots.append((slot, center, drift))
            slot_edge = min(width, int(np.ceil(center + (35 + max_shift) * scale)) + 2)
            if slot == 0 and self.rim_channels == (0,):
                slot_edge = max(slot_edge, min(width, int(np.ceil((_FIRST_CENTER + 35) * scale)) + 2))
            if slot_edge > active_right:
                active_right = slot_edge
            slot += 1
        if not pre_slots:
            return ((), False) if report_rims else ()

        active_frame = frame[:, :active_right]
        rim_channels = [ch for ch in self.rim_channels if ch in active_channels]
        rims = [_possible_frame_rims(active_frame, y, scale, rim_channel=channel) for channel in rim_channels]
        horizontal_rims, vertical_rims = np.logical_or.reduce(rims, axis=0)
        if not horizontal_rims.any():
            return ((), False) if report_rims else ()

        candidate_slots = []
        last_rim_slot = -1
        for slot, center, drift in pre_slots:
            if slot - last_rim_slot > (3 if last_rim_slot < 0 else 2):
                break
            # Check either side of every alignment the artwork matcher can use.
            alignment_radius = max(8, drift) * scale + 1
            if not horizontal_rims[max(0, int(center - alignment_radius)):
                                   min(active_right, int(np.ceil(center + alignment_radius)) + 1)].any():
                continue
            edge_radius = alignment_radius + 4 * scale
            if not any(
                vertical_rims[max(0, int(edge - edge_radius)):
                              min(active_right, int(np.ceil(edge + edge_radius)) + 1)].any()
                for edge in (center - 25 * scale, center + 25 * scale)
            ):
                continue
            last_rim_slot = slot
            candidate_slots.append((slot, center, drift))
        if not candidate_slots:
            return ((), True) if report_rims else ()

        if isinstance(image, np.ndarray) and image.shape[1] >= active_right:
            active_rgb = image[:, :active_right]
        elif active_frame.shape[2] in (3, 4):
            active_rgb = cv2.cvtColor(active_frame, cv2.COLOR_BGR2RGB)
        else:
            active_rgb = np.ascontiguousarray(active_frame[:, :, 2::-1])
        active_image = image if isinstance(image, Image.Image) else None
        cache = getattr(self, "_slot_match_cache", None)
        inner_cache = getattr(self, "_inner_match_cache", None)
        primary_set = set(self.primary_corrections)

        def eval_corrections(center, corrs):
            queries = []
            boxes = []
            for dx, dy, size in corrs:
                x_center, y_center = center + dx * scale, y + dy * scale
                half = (_ART_EDGE + size) * scale / 2
                box = (x_center - half, y_center - half, x_center + half, y_center + half)
                if box[0] >= 0 and box[1] >= 0 and box[2] <= active_right and box[3] <= height:
                    queries.append(_art_signature(active_rgb, box))
                    boxes.append((x_center, y_center))
            if not queries:
                return None, ()
            return self._artwork_scores(queries), boxes

        def store_cache(cache_key, result, inner_key=None, aligned_xy=None):
            if cache is not None and cache_key is not None:
                cache[cache_key] = result
                cache.move_to_end(cache_key)
                while len(cache) > _SLOT_MATCH_CACHE_SIZE:
                    cache.popitem(last=False)
            if inner_cache is not None and inner_key is not None and result and result[3] and aligned_xy is not None:
                ax, ay = aligned_xy
                half_in = _ART_EDGE * (0.5 - _ART_INSET) * scale
                ix0, iy0 = max(0, int(np.floor(ax - half_in))), max(0, int(np.floor(ay - half_in)))
                ix1, iy1 = min(active_right, int(np.ceil(ax + half_in))), min(height, int(np.ceil(ay + half_in)))
                if ix1 - ix0 >= 8 and iy1 - iy0 >= 8:
                    in_patch = active_rgb[iy0:iy1, ix0:ix1]
                    inner_cache[inner_key] = (ax, ay, (ix0, iy0, ix1, iy1), in_patch.tobytes(), result)
                    inner_cache.move_to_end(inner_key)
                    while len(inner_cache) > _SLOT_MATCH_CACHE_SIZE:
                        inner_cache.popitem(last=False)

        def has_matched_frame(x, aligned_y, center, adjacent, score):
            return (
                self._frame_color(active_rgb, x, y, scale) is not None
                or (aligned_y != y and self._frame_color(active_rgb, x, aligned_y, scale) is not None)
                or (adjacent and any(
                    (offset == 0 or score >= 0.94)
                    and self._frame_color(active_rgb, center, y + offset * scale, scale) is not None
                    for offset in self.adjacent_frame_y_offsets
                ))
            )

        # Compare each icon at its best alignment within the frame.
        matches = []
        last_matched_slot = -1
        for slot, center, drift in candidate_slots:
            if slot - last_matched_slot > (3 if last_matched_slot < 0 else 2):
                break
            next_in_row = slot == 0 or bool(matches and matches[-1][0] == slot - 1)
            inner_key = (round(first_center, 2), round(y, 2), round(scale, 4), slot)
            if inner_cache is not None:
                in_cached = inner_cache.get(inner_key)
                if in_cached is not None:
                    c_ax, c_ay, (ix0, iy0, ix1, iy1), c_bytes, c_res = in_cached
                    if ix1 <= active_right and iy1 <= height:
                        if active_rgb[iy0:iy1, ix0:ix1].tobytes() == c_bytes and has_matched_frame(
                            c_ax, c_ay, center, next_in_row, 0.94
                        ):
                            inner_cache.move_to_end(inner_key)
                            matches.append(c_res)
                            last_matched_slot = slot
                            continue
            cache_key = None
            if cache is not None:
                pad = (35 + max(8, drift)) * scale
                px0, px1 = max(0, int(center - pad)), min(active_right, int(np.ceil(center + pad)))
                py_bottom = 39 if slot == 0 and self.rim_channels == (0,) else 35
                py0, py1 = max(0, int(y - 35 * scale)), min(height, int(np.ceil(y + py_bottom * scale)))
                slot_patch = active_rgb[py0:py1, px0:px1]
                cache_key = (
                    round(first_center, 2), round(y, 2), round(scale, 4),
                    slot, next_in_row, slot_patch.shape, slot_patch.tobytes(),
                )
                cached = cache.get(cache_key)
                if cached is not None:
                    cache.move_to_end(cache_key)
                    if cached:
                        matches.append(cached)
                        last_matched_slot = slot
                    continue

            # A confident centered match skips the offset grid.
            slot_scores, boxes = eval_corrections(center, self.primary_corrections)
            if slot_scores is not None:
                scores = np.maximum(slot_scores.max(axis=0), -1.0)
                icon = int(scores.argmax())
                score = scores[icon]
                other = np.partition(scores, -2)[-2] if len(scores) > 1 else -1.0
                if score >= 0.89 and (score >= 0.94 or score - other >= 0.04):
                    alignment = int(slot_scores[:, icon].argmax())
                    aligned_x, aligned_y = boxes[alignment]
                    if has_matched_frame(aligned_x, aligned_y, center, next_in_row, score):
                        name, path = self._icons[icon]
                        result = (slot, aligned_x, name, path, b"")
                        store_cache(cache_key, result, inner_key, (aligned_x, aligned_y))
                        matches.append(result)
                        last_matched_slot = slot
                        continue

            corrections = self.art_corrections + tuple((dx, 0, 0) for dx in range(4, drift + 1, 2))
            corrections += tuple((-dx, 0, 0) for dx in range(10, drift + 1, 2))
            extra = tuple(corr for corr in corrections if corr not in primary_set)
            extra_scores, extra_boxes = eval_corrections(center, extra)
            if slot_scores is None:
                slot_scores, boxes = extra_scores, extra_boxes
            elif extra_scores is not None:
                slot_scores = np.vstack((slot_scores, extra_scores))
                boxes = (*boxes, *extra_boxes)
            if slot_scores is None:
                store_cache(cache_key, ())
                continue

            scores = np.maximum(slot_scores.max(axis=0), -1.0)
            icon = int(scores.argmax())
            score = scores[icon]
            if score <= -1.0:
                store_cache(cache_key, ())
                continue
            other = np.partition(scores, -2)[-2] if len(scores) > 1 else -1.0
            alignment = int(slot_scores[:, icon].argmax())
            aligned_x, aligned_y = boxes[alignment]
            centers = ((center, y), (aligned_x, aligned_y))
            name, path = self._icons[icon]
            matched = (score >= 0.82 and (score >= 0.94 or score - other >= 0.025)
                       and has_matched_frame(aligned_x, aligned_y, center, next_in_row, score))
            # A strict HUD frame allows a lower artwork score when the match has a clear lead.
            if not matched and score >= _CLEAR_ARTWORK_MIN_SCORE and score - other >= _CLEAR_ARTWORK_MIN_LEAD:
                matched = any(self._frame_color(active_rgb, cx, cy, scale, threshold=0.60, strict=True)
                              is not None for cx, cy in centers)
            if matched:
                result = (slot, aligned_x, name, path, b"")
                store_cache(cache_key, result, inner_key, (aligned_x, aligned_y))
                matches.append(result)
                last_matched_slot = slot
                continue

            # The native HUD can show an effect absent from the local catalog.
            # Require clearer edges and continuity with the native row so distant
            # red loot labels cannot appear as captured debuffs.
            result = ()
            if next_in_row:
                probe_centers = centers
                if slot == 0 and self.rim_channels == (0,):
                    # Ailment buildup meters (e.g. Freeze buildup) sit slightly left
                    # and lower than regular debuff slots.
                    probe_centers = (
                        *centers,
                        ((_FIRST_CENTER - 4.0) * scale, y + 3 * scale),
                        ((_FIRST_CENTER - 3.0) * scale, y + 2 * scale),
                    )
                for cx, cy in probe_centers:
                    channel = self._frame_color(active_rgb, cx, cy, scale, threshold=0.60, strict=True)
                    if channel is not None:
                        if active_image is None:
                            active_image = Image.fromarray(active_rgb)
                        artwork = _capture_framed_icon(active_image, cx, cy, scale, rim_channel=channel)
                        result = (slot, cx, self.unknown_name, "", artwork)
                        matches.append(result)
                        last_matched_slot = slot
                        break
            store_cache(cache_key, result)
        return (matches, True) if report_rims else matches

    def _badge_lines(self, frame, center, scale, row_top, *, can_show_count=False):
        x0 = max(0, round(center - _BADGE_HALF_WIDTH * scale))
        x1 = min(frame.shape[1], round(center + _BADGE_HALF_WIDTH * scale))
        y0 = max(0, round(self.badge_top * scale) - row_top)
        y1 = min(frame.shape[0], round(self.badge_bottom * scale) - row_top)
        badge = frame[y0:y1, x0:x1, :3]
        if not badge.size:
            return None, None
        blue = badge[:, :, 0].astype(np.int16)
        green = badge[:, :, 1].astype(np.int16)
        red = badge[:, :, 2].astype(np.int16)
        rg_lo = np.minimum(red, green)
        rg_hi = np.maximum(red, green)
        lower = np.minimum(blue, rg_lo)
        upper = np.maximum(blue, rg_hi)
        # Slowed status timers (e.g. Temporal Chains) render in periwinkle blue
        # (#8888ff: B > R ≈ G). Preserve their blue-channel strokes while still
        # rejecting cyan/deep-blue frames and warm background scenery.
        blue_text = (blue - rg_hi >= 18) & (rg_hi - rg_lo <= 26) & (rg_lo * 5 >= blue * 2)
        gray = np.where(blue_text, blue, np.where(upper - lower <= 38, lower, 0)).astype(np.uint8)
        glyphs = gray >= 113
        dark = (upper < 76).mean(axis=1)
        rows = np.flatnonzero(glyphs.any(axis=1) & (dark >= 0.45))
        if not rows.size:
            return None, None

        # Find whole text lines before deciding which badge owns each line. A fixed
        # crop boundary can cut the upper strokes of the countdown at some scales.
        best = [None, None]
        strengths = [0, 0]
        gaps = np.diff(rows)
        breaks = gaps > 1
        if scale < 0.8:
            # Preserve small internal gaps in faint text without merging the two badges.
            midpoints = (rows[:-1] + rows[1:]) / 2 + y0 + row_top
            breaks &= (gaps > 2) | (np.abs(midpoints - self.badge_split * scale) <= 6 * scale)
        min_ink = max(3, round(8 * scale * scale))
        for line in np.split(rows, np.flatnonzero(breaks) + 1):
            start, end = line[0], line[-1] + 1
            if not 5 * scale <= end - start <= round(15 * scale) or dark[start:end].mean() < 0.55:
                continue
            _, xs = np.where(glyphs[start:end])
            x_min, x_max = xs.min(), xs.max()
            # Reject world text clipped at the bottom edge or spilling across the crop sides.
            if end == len(gray) and int(gray[end - 1, x_min:x_max + 1].max()) >= 120:
                continue
            if (x_min == 0 or x_max >= gray.shape[1] - 1) and x_max - x_min + 1 >= 32 * scale:
                continue
            index = int((start + end) / 2 + y0 + row_top >= self.badge_split * scale)
            min_width = 3 if can_show_count else 7
            if x_max - x_min + 1 < min_width * scale or abs((x_min + x_max) / 2 + x0 - center) > 7 * scale:
                continue
            if len(xs) >= min_ink and len(xs) > strengths[index]:
                strengths[index] = len(xs)
                text_columns = gray[:, max(0, x_min - 1):x_max + 2]
                line = text_columns[start:end]
                peak = int(line.max())
                if peak < 210:
                    # Video fades and translucent HUD text lower the whole
                    # line's contrast, including the small percentage loops.
                    faint = max(67, round(0.46 * peak))
                    if start > 0 and dark[start - 1] >= 0.55 and text_columns[start - 1].max() >= faint:
                        start -= 1
                    if end < len(gray) and dark[end] >= 0.55 and text_columns[end].max() >= faint:
                        end += 1
                    line = text_columns[start:end]
                    line = np.rint(line.astype(np.float32) * (240 / int(line.max()))).astype(np.uint8)
                best[index] = _trim_badge(line)
        if best[0] is None:
            # A single badge can sit as low as a second line. Decode its format from the glyphs.
            return best[1], None
        return tuple(best)

    def _recognize_badges(self, glyphs, allowlist, cutoff=None):
        return recognize_badges(self._ocr, glyphs, allowlist, cutoff)

    def _read_badge_counts(self, badges):
        counts = {}
        pending = {}
        for key, badge in badges.items():
            text = _read_badge_digits(badge)
            if text is not None and re.fullmatch(r"0|[1-9]\d*", text):
                counts[key] = int(text)
            else:
                pending[key] = badge
        if not pending:
            return counts
        # Low-resolution shapes can be ambiguous. Require agreement between
        # grayscale strokes and a thresholded view before accepting OCR alone.
        gray = self._recognize_badges(pending, "0123456789")
        binary = self._recognize_badges(pending, "0123456789", cutoff=98)
        for key, text in gray.items():
            if text != binary.get(key) or not re.fullmatch(r"0|[1-9]\d*", text):
                continue
            if _badge_digits_support(pending[key], text):
                counts[key] = int(text)
        return counts

    def _decode_badges(self, badges, scale):
        values = {}
        counts = {}
        percent_badges = {}
        timer_digits = {}
        percent_fallback = {}
        negative_percents = set()
        for key, badge in badges.items():
            name, kind = key[:2]
            can_count = kind in _COUNT_KINDS or (
                not kind and name not in self._percent_badges
            )
            if can_count:
                text = _read_badge_digits(badge)
                if text is not None and re.fullmatch(r"0|[1-9]\d*", text):
                    values[key] = (None, None, int(text))
                    continue
            if kind == "count":
                counts[key] = badge
                continue
            if kind not in ("count_or_timer", *_TIMER_KINDS):
                number = _percent_digits(badge)
                if number is not None:
                    number, minus = _separate_minus(number)
                    if number is not None:
                        percent_badges[key] = number
                        if minus:
                            negative_percents.add(key)
                        continue
            timer = _timer_parts(badge, scale) if kind not in _VALUE_KINDS else None
            if timer is not None:
                minutes = _read_badge_digits(timer[0])
                seconds = _read_timer_seconds_digits(timer[1])
                duration = _timer_seconds(minutes, seconds)
                if duration is not None:
                    values[key] = (duration, None, None)
                else:
                    for part, glyphs, text in zip(("minutes", "seconds"), timer, (minutes, seconds)):
                        timer_digits[key, part] = (glyphs, text)
                continue
            if can_count:
                counts[key] = badge
            elif kind == "percent" or (not kind and name in self._percent_badges):
                # Known percentage badges can have a degraded suffix at small HUD sizes.
                unsigned, minus = _separate_minus(badge)
                number = _magnitude_digits(unsigned, scale)
                if number is not None:
                    percent_fallback[key] = number
                    if minus:
                        negative_percents.add(key)

        # OCR may clarify a faint percent sign on a known percentage effect. The
        # digits and the sign of the value still come from the captured glyphs.
        if percent_fallback:
            reads = self._recognize_badges({key: badges[key] for key in percent_fallback}, "0123456789%", cutoff=73)
            percent_badges.update({key: percent_fallback[key] for key, text in reads.items() if text.endswith("%")})
        for key, amount in self._read_badge_counts(percent_badges).items():
            if amount <= 999 and _fits_magnitude_width(percent_badges[key], str(amount), scale):
                values[key] = (None, -amount if key in negative_percents else amount, None)

        # A visible colon is required before either side goes to OCR. Each
        # OCR result must also match the number and shape of the captured digits.
        pieces = {part: glyphs for part, (glyphs, text) in timer_digits.items() if text is None}
        digits = self._recognize_badges(pieces, "0123456789") if pieces else {}
        for part, text in digits.items():
            if re.fullmatch(r"[0-9]{1,3}", text) and _badge_digits_support(pieces[part], text):
                timer_digits[part] = (pieces[part], text)
        for key, part in timer_digits:
            if part == "minutes":
                _, minutes = timer_digits[key, "minutes"]
                _, seconds = timer_digits[key, "seconds"]
                duration = _timer_seconds(minutes, seconds)
                if duration is not None:
                    values[key] = (duration, None, None)
        values.update({key: (None, None, count) for key, count in self._read_badge_counts(counts).items()})
        return values

    def _read_badges(self, badges, scale):
        now = time.monotonic()
        pending = {}
        values = {}
        for key, badge in badges.items():
            cached = self._badge_cache.get(key)
            if cached is not None and now < cached[0]:
                self._badge_cache.move_to_end(key)
                values[key] = cached[1]
            else:
                pending[key] = badge
        values.update(self._decode_badges(pending, scale))

        for key in pending:
            value = values.setdefault(key, _NO_BADGE)
            # Keep successful reads for stable digits and retry misses periodically.
            self._badge_cache[key] = (now + 0.5 if value == _NO_BADGE else float("inf"), value)
            self._badge_cache.move_to_end(key)
        while len(self._badge_cache) > _BADGE_CACHE_SIZE:
            self._badge_cache.popitem(last=False)
        return values

    def _badge_kinds(self, name, has_second):
        first_kind = ""
        if has_second:
            first_kind = "percent" if name in self._percent_badges else "mixed"
        if name in self._flat_badges:
            if name in self._percent_badges:
                # Fearful and Chilled share the same artwork.
                first_kind = "mixed" if has_second else "mixed_or_timer"
            else:
                first_kind = "count" if has_second else "count_or_timer"
        return first_kind, "timer"

    def detect(self, frame, monitor_width, monitor_height):
        """Return source-ordered observations from the image cropped to capture_box()."""
        if frame is None or frame.ndim != 3 or frame.shape[2] < 3 or not frame.size:
            return ()
        detect_key = (monitor_width, monitor_height, frame.shape)
        watch_w = getattr(self, "_last_detect_watch_w", 0)
        if (not self._last_detect_has_unread
                and self._last_detect_key == detect_key
                and self._last_detect_frame is not None
                and watch_w > 0
                and np.array_equal(frame[:, :watch_w], self._last_detect_frame)):
            return self._last_detect_obs
        _, row_top, _, _ = self.capture_box(monitor_width, monitor_height)
        scale = monitor_height / _HUD_HEIGHT
        if scale <= 0:
            return ()
        matches, row_top = self._scan_icons(frame, scale, row_top)
        badges = {}
        keys_by_slot = {}
        for index, center, name, _, _ in matches:
            if center is None:
                keys_by_slot[index] = ()
                continue
            can_show_count = self.default_count_badges or name in self._flat_badges
            first, second = self._badge_lines(frame, center, scale, row_top, can_show_count=can_show_count)
            keys = []
            for kind, badge in zip(self._badge_kinds(name, second is not None), (first, second)):
                if badge is not None:
                    key = (name, kind, scale, badge.shape, badge.tobytes())
                    badges[key] = badge
                    keys.append(key)
            keys_by_slot[index] = keys
        readings = self._read_badges(badges, scale)
        observations = []
        any_unread = False
        for index, _, name, path, artwork in matches:
            keys = keys_by_slot[index]
            seconds, percentage, flat = None, None, None
            for key in keys:
                duration, magnitude, count = readings[key]
                if duration is not None:
                    seconds = duration
                if magnitude is not None:
                    percentage = magnitude
                if count is not None:
                    flat = count
            unread_timer = (bool(keys) and keys[-1][1] not in _VALUE_KINDS and readings[keys[-1]] == _NO_BADGE
                            and _timer_parts(badges[keys[-1]], scale) is not None)
            unread_value = (bool(keys) and keys[0][1] not in _TIMER_KINDS and readings[keys[0]] == _NO_BADGE
                            and (len(keys) > 1 or not unread_timer))
            if unread_timer or unread_value:
                any_unread = True
            observations.append(DebuffObservation(
                name=name, source_slot=index, icon_path=path, duration_seconds=seconds,
                magnitude_percent=percentage, magnitude_flat=flat, timer_visible=seconds is not None or unread_timer,
                magnitude_visible=percentage is not None or flat is not None or unread_value,
                icon_rgb=artwork,
            ))
        result = tuple(observations)
        # Only watch the active left prefix plus trailing empty probe slots so moving
        # 3D world scenery on the empty right side of the top strip never forces re-scans.
        base_left = 136.5 if self.default_count_badges else _FIRST_CENTER
        max_slot = max((obs.source_slot for obs in result if obs.source_slot >= 0), default=-1)
        watch_slots = max(4, max_slot + 4)
        watch_w = min(frame.shape[1], max(1, int(np.ceil((base_left + watch_slots * _SLOT_PITCH + 52) * scale))))
        self._last_detect_key = detect_key
        self._last_detect_watch_w = watch_w
        self._last_detect_frame = frame[:, :watch_w].copy()
        self._last_detect_obs = result
        self._last_detect_has_unread = any_unread
        return result


class BuffDetector(DebuffDetector):
    """Read the green-, blue-, and gold-framed status row above the native debuff row."""

    row_top, row_bottom = 0, 98
    art_y = 34.5
    badge_top, badge_split, badge_bottom = 50, 68, 88
    rim_channels = (1, 2, "gold")
    primary_corrections = ((0, 0, 0), (2, 2, -6), (0, 2, -6))
    # A timed buff can have a partially dimmed rim while the row shifts slots.
    adjacent_frame_y_offsets = (0, -2)
    art_corrections = _ART_CORRECTIONS + tuple(
        (dx, 2, size) for dx in (-2, 0, 2, 4) for size in (-6, -3)
    ) + ((4, 0, 0),)
    unknown_name = "Unidentified buff"
    magnitude_badges = flat_badges = ()
    default_count_badges = True

    @staticmethod
    def load_icons(icons_dir, list_path):
        entries, aliases = load_debuff_icons(icons_dir, list_path)
        if "Ghost Dance" in aliases:
            aliases = {**aliases, "Ghost Shroud": aliases["Ghost Dance"]}
        return entries, aliases

    def _badge_kinds(self, name, has_second):
        profile = BUFF_BADGE_TYPES.get(name)
        if has_second:
            lower = "buff_timer" if profile in ("timer", "value_and_timer") else "buff_badge"
            return "buff_value", lower
        if profile == "timer":
            return "buff_timer", "buff_timer"
        return ("buff_value" if profile == "value" else "buff_badge"), "buff_badge"

    def _scan_icons(self, frame, scale, row_top):
        lead_width = min(frame.shape[1], int(np.ceil((136.5 + 3 * _SLOT_PITCH + 38) * scale)))
        lead_slice = frame[:, :lead_width]
        if lead_slice.shape[2] in (3, 4):
            lead_rgb = cv2.cvtColor(lead_slice, cv2.COLOR_BGR2RGB)
        else:
            lead_rgb = np.ascontiguousarray(lead_slice[:, :, 2::-1])
        leading = self._leading_buff(lead_rgb, scale)

        def framed_slots(grid):
            first, drop = grid
            y = (self.art_y + drop) * scale - row_top
            count = 0
            empty = 0
            for slot in range(4):
                if self._frame_color(lead_rgb, (first + slot * _SLOT_PITCH) * scale, y, scale) is not None:
                    count += 1
                    empty = 0
                else:
                    empty += 1
                    if empty >= 2:
                        break
            return count

        # The separator alone shifts the grid right. A leading framed effect
        # with a meter also occupies space and can lower the regular row.
        regular_grids = ((_FIRST_CENTER, 0), (_FIRST_CENTER + 25, 0))
        meter_grids = ((136.5, 9), (136.5, 0))
        grids = meter_grids + regular_grids if leading else regular_grids + meter_grids
        scores = [framed_slots(grid) for grid in grids]
        best = max(scores)
        candidates = []
        for (first, drop), score in zip(grids, scores):
            if score == best:
                origin = row_top - round(drop * scale)
                candidates.append((self._match_icons(frame, scale, origin, first * scale, lead_rgb), origin))
                if not best:
                    # Keep the default grid's alignment corrections for weak rims.
                    break
        # The leading artwork can resemble a colored rim on another grid.
        # Prefer the grid with catalog matches when frame counts are tied.
        matches, badge_top = max(candidates, key=lambda item: (
            sum(bool(match[3]) for match in item[0]), len(item[0]),
        ))
        return ((leading, *matches) if leading else matches), badge_top

    def _leading_buff(self, image, scale):
        """Read the gold-framed effect above the red meter at the left edge."""
        width, height = 76, 87
        if isinstance(image, np.ndarray):
            img_h, img_w = image.shape[:2]
            if img_w < width * scale or img_h < height * scale:
                return None
            if abs(scale - 1.0) < 1e-3:
                panel_rgb = image[:height, :width]
            else:
                panel_rgb = cv2.resize(
                    image[:round(height * scale), :round(width * scale)],
                    (width, height), interpolation=cv2.INTER_LINEAR,
                )
            panel = None
        else:
            if image.width < width * scale or image.height < height * scale:
                return None
            panel = image.resize((width, height), Image.Resampling.BILINEAR,
                                 box=(0, 0, width * scale, height * scale))
            panel_rgb = np.asarray(panel)
        red, green, blue = np.moveaxis(panel_rgb.astype(np.int16), 2, 0)
        gold = (red >= 65) & (green >= 55) & (red - blue >= 12) & (green - blue >= 6)
        if (gold[3:12, 15:65].mean(axis=1).max() < 0.65
                or gold[12:58, 7:17].mean(axis=0).max() < 0.55
                or gold[12:58, 63:74].mean(axis=0).max() < 0.55):
            return None
        meter = (red >= 58) & (red - np.maximum(green, blue) >= 26)
        if np.count_nonzero(meter[69:84, 21:61].mean(axis=1) >= 0.16) < 3:
            return None
        boxes = [(17 + dx, 11 + dy, 64 + dx, 58 + dy)
                 for dx, dy in ((0, 0), (-2, 0), (2, 0), (0, -2), (0, 2))]
        scores = self._artwork_scores([_art_signature(panel_rgb, box) for box in boxes]).max(axis=0)
        icon = int(scores.argmax())
        score = scores[icon]
        other = np.partition(scores, -2)[-2] if len(scores) > 1 else -1.0
        if ((score >= 0.87 and (score >= 0.94 or score - other >= 0.025))
                or (score >= _CLEAR_ARTWORK_MIN_SCORE and score - other >= _CLEAR_ARTWORK_MIN_LEAD)):
            name, path = self._icons[icon]
            return -1, None, name, path, b""
        if panel is None:
            panel = Image.fromarray(panel_rgb)
        artwork = panel.resize((CAPTURED_ICON_SIZE, CAPTURED_ICON_SIZE), Image.Resampling.LANCZOS,
                               box=boxes[0]).tobytes()
        return -1, None, self.unknown_name, "", artwork
