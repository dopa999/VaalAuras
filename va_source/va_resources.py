"""Resource OCR, HUD calibration, and confirmed resource readings."""

import math
import os
import re
import sys
import time
from functools import lru_cache
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image

from va_config import DATA_DIR, MAX_RESOURCE_VALUE, SIDE_ORDER, STAT_NAMES


# Resource glyphs have near-white centers. Scene labels can have strong outlines
# too, so test the captured channels before contrast normalization.
RESOURCE_WHITE_LEVEL = 224
RESOURCE_WHITE_RADIUS = 3
_RESOURCE_WHITE_KERNEL = np.ones((2 * RESOURCE_WHITE_RADIUS + 1,) * 2, dtype=np.uint8)


def _resource_white_support(min_channel):
    """Keep near-white cores and their immediate antialiased edges."""
    return cv2.dilate(min_channel, _RESOURCE_WHITE_KERNEL) >= RESOURCE_WHITE_LEVEL


def _open_ocr_reader(use_gpu, *, quantize=True, detector=True, recognizer=True):
    import easyocr

    if not use_gpu and not quantize and detector and recognizer:
        # DirectML replaces EasyOCR's PyTorch models with ONNX sessions. When cached ONNX
        # files already exist, skip loading the 98 MB PyTorch .pth checkpoints entirely.
        try:
            from va_gpu_backend import DirectMLOcrBackend
            if DirectMLOcrBackend.has_cached_models():
                detector = False
                recognizer = False
        except Exception:
            pass

    options = {
        "gpu": use_gpu,
        "verbose": False,
        "quantize": quantize,
        "detector": detector,
        "recognizer": recognizer,
    }
    if getattr(sys, "frozen", False):
        models = os.path.join(DATA_DIR, "ocr_models")
        if os.path.isdir(models):
            options.update(model_storage_directory=models, user_network_directory=models, download_enabled=False)
    reader = easyocr.Reader(["en"], **options)
    if use_gpu and recognizer:
        try:
            import torch

            recognizer_mod = getattr(reader, "recognizer", None)
            if recognizer_mod is not None:
                with torch.inference_mode(False):
                    for module in recognizer_mod.modules():
                        if isinstance(module, torch.nn.LSTM):
                            module.flatten_parameters()
        except Exception:
            pass
    return reader


_OCR_TRANS = str.maketrans({
    "O": "0", "o": "0", "Q": "0", "D": "0",
    "I": "1", "l": "1", "!": "1",
    "Z": "2", "z": "2",
    "S": "5", "s": "5",
    "G": "6", "T": "7", "B": "8", "g": "9", "q": "9",
})
_PAIR_RE = re.compile(r"([0-9][0-9,.\'’]*(?:(?:\s?,\s?| )[0-9]{3})*)\s*[/|\\]\s*([0-9][0-9,.\'’]*(?:(?:\s?,\s?| )[0-9]{3})*)")
_NUMS_RE = re.compile(r"\d{1,3}(?:[,.]\d{3})+|\d+")
_NON_DIGIT_RE = re.compile(r"\D")


def _valid_resource_pair(current, maximum):
    return (0 <= current <= MAX_RESOURCE_VALUE and 0 <= maximum <= MAX_RESOURCE_VALUE
            and (maximum > 0 or current == 0))


def _parse_number_pair(raw, prev_max=None):
    """Parses 'current / max' pairs with slash-drop recovery and prev_max disambiguation."""
    if raw is None:
        return None
    text = str(raw).strip().translate(_OCR_TRANS)
    candidates = []

    def valid_without_slash(cur, mx):
        return _valid_resource_pair(cur, mx) and (cur <= mx or mx == prev_max)

    for match in _PAIR_RE.finditer(text):
        left = _NON_DIGIT_RE.sub("", match.group(1))
        right = _NON_DIGIT_RE.sub("", match.group(2))
        if not left or not right or len(left) > 9 or len(right) > 9:
            continue
        try:
            cur, mx = int(left), int(right)
        except ValueError:
            continue
        if _valid_resource_pair(cur, mx):
            score = 2.0 + (2.5 if (prev_max is not None and mx == prev_max) else 0.0)
            candidates.append((score, cur, mx))

    if not candidates:
        nums = _NUMS_RE.findall(text)
        clean_nums = []
        for tok in nums:
            digits = _NON_DIGIT_RE.sub("", tok)
            if digits and len(digits) <= 9:
                try:
                    clean_nums.append(int(digits))
                except ValueError:
                    pass

        # Recover misread slash (e.g., '/' read as '1', '7', or '4' between cur and max)
        for i in range(len(clean_nums) - 2):
            cur, sep, mx = clean_nums[i], clean_nums[i + 1], clean_nums[i + 2]
            if sep in (1, 7, 4) and valid_without_slash(cur, mx):
                bonus = 2.5 if (prev_max is not None and mx == prev_max) else 0.4
                candidates.append((1.2 + bonus, cur, mx))

        # Adjacent pair scan (tolerates stray background numbers before/after the HUD pair)
        for i in range(len(clean_nums) - 1):
            cur, mx = clean_nums[i], clean_nums[i + 1]
            if valid_without_slash(cur, mx):
                if len(clean_nums) > 2 and prev_max is not None and mx != prev_max:
                    continue
                bonus = 2.5 if (prev_max is not None and mx == prev_max) else 0.0
                candidates.append((1.0 + bonus, cur, mx))

        # Recover fused 'cur/max' where CRNN read '/' as '1'/'7'/'4' (e.g. '0144'/'20144') or dropped '/' on zero ('044')
        if not candidates and prev_max is not None and prev_max > 0:
            smax = str(prev_max)
            for tok in nums:
                digits = _NON_DIGIT_RE.sub("", tok)
                if digits != smax and digits.endswith(smax) and len(digits) > len(smax):
                    prefix = digits[: len(digits) - len(smax)]
                    if len(prefix) >= 2 and prefix[-1] in ("1", "7", "4"):
                        try:
                            cur = int(prefix[:-1])
                            if _valid_resource_pair(cur, prev_max):
                                candidates.append((1.85, cur, prev_max))
                        except ValueError:
                            pass
                    elif prefix == "0":
                        candidates.append((1.15, 0, prev_max))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], len(str(item[2]))), reverse=True)
    return candidates[0][1], candidates[0][2]


def _explicit_resource_pair(text):
    normalized = str(text).strip().translate(_OCR_TRANS)
    if _PAIR_RE.fullmatch(normalized) is None:
        return None
    return _parse_number_pair(normalized)


def _small_resource_max_change(pair, previous):
    return (pair is not None and previous is not None
            and 0 < abs(pair[1] - previous) <= previous * 0.01)


def _easyocr_resource_pair(ocr, bgr_crop, prev_max=None, *, numbered_box=False):
    """Use EasyOCR's full detector on a white-filtered RGB strip."""
    miss = (None, 0.0, None) if numbered_box else (None, 0.0)
    if ocr is None or bgr_crop is None:
        return miss
    try:
        crop = np.asarray(bgr_crop)
        if crop.ndim != 3 or crop.shape[0] < 3 or crop.shape[1] < 8:
            return miss
        if crop.shape[2] >= 3:
            rgb = np.ascontiguousarray(crop[:, :, :3][:, :, ::-1])
        else:
            return miss

        support = _resource_white_support(rgb.min(axis=2))
        if not support.any():
            return miss
        rgb[~support] = 0

        # EasyOCR's default min-size is too aggressive for PoE's compact resource font.
        # Upscale to a recognizer-friendly height after removing dim scene text.
        target_h = 64
        scale = max(1.0, min(4.0, target_h / float(rgb.shape[0])))
        if scale > 1.01:
            pil = Image.fromarray(rgb, mode="RGB")
            rgb = np.asarray(pil.resize(
                (max(8, int(round(pil.width * scale))), target_h),
                Image.Resampling.LANCZOS,
            ))

        reads = ocr.readtext(
            np.ascontiguousarray(rgb),
            detail=1,
            paragraph=False,
            allowlist="0123456789,./|\\ ",
            min_size=5,
            canvas_size=2560,
            mag_ratio=1.0,
            text_threshold=0.52,
            low_text=0.24,
            link_threshold=0.28,
            contrast_ths=0.04,
            adjust_contrast=0.75,
            decoder="greedy",
            batch_size=1,
        )
        if not reads:
            return miss

        items = []
        for bbox, text, conf in reads:
            xs = [float(pt[0]) for pt in bbox]
            ys = [float(pt[1]) for pt in bbox]
            items.append({
                "x": (min(xs) + max(xs)) * 0.5,
                "y": (min(ys) + max(ys)) * 0.5,
                "h": max(1.0, max(ys) - min(ys)),
                "text": str(text),
                "conf": float(conf),
                "box": (min(xs), min(ys), max(xs), max(ys)),
            })
        items.sort(key=lambda it: (it["y"], it["x"]))

        # A strip normally contains one line. Group fragments by baseline in case CRAFT
        # returns the current value and maximum as separate boxes.
        rows = []
        for it in items:
            best_row = None
            best_dy = float("inf")
            for row in rows:
                row_h = sum(x["h"] for x in row["items"]) / len(row["items"])
                dy = abs(it["y"] - row["y"])
                if dy <= max(5.0, min(row_h, it["h"]) * 0.60) and dy < best_dy:
                    best_row, best_dy = row, dy
            if best_row is None:
                rows.append({"y": it["y"], "items": [it]})
            else:
                best_row["items"].append(it)
                best_row["y"] = sum(x["y"] for x in best_row["items"]) / len(best_row["items"])

        candidates = []
        for row in rows:
            row_items = sorted(row["items"], key=lambda it: it["x"])
            texts = [it["text"] for it in row_items]
            conf = sum(it["conf"] for it in row_items) / max(1, len(row_items))
            for joined in (" ".join(texts), "".join(texts)):
                pair = _explicit_resource_pair(joined)
                # A lost separator can be reconstructed using a known maximum,
                # but it is not evidence that the maximum changed.
                if pair is None and not numbered_box:
                    inferred = _parse_number_pair(joined, prev_max=prev_max)
                    if inferred is not None and inferred[1] == prev_max:
                        pair = inferred
                if pair is not None:
                    score = conf + (0.12 if prev_max is not None and pair[1] == prev_max else 0.0)
                    candidates.append((score, pair, conf, row_items))

        if not candidates:
            return miss
        candidates.sort(key=lambda entry: entry[0], reverse=True)
        _, pair, conf, selected = candidates[0]
        confidence = max(0.0, min(1.0, conf))
        if numbered_box:
            boxes = [item["box"] for item in selected]
            sx, sy = crop.shape[1] / rgb.shape[1], crop.shape[0] / rgb.shape[0]
            box = (min(b[0] for b in boxes) * sx, min(b[1] for b in boxes) * sy,
                   max(b[2] for b in boxes) * sx, max(b[3] for b in boxes) * sy)
            return pair, confidence, box
        return pair, confidence
    except Exception:
        # OCR fallback failures must never interrupt the live overlay loop.
        return miss


_BOX_FILTER_5X5 = np.ones((5, 5), dtype=np.uint8)
_KERNEL_3X3 = np.ones((3, 3), dtype=np.uint8)


def _box_filter_2d(arr, kh, kw):
    """Fast OpenCV 2D box filter with replicate border matching edge padding."""
    h, w = arr.shape
    kh = max(1, min(kh, h if h % 2 == 1 else max(1, h - 1)))
    kw = max(1, min(kw, w if w % 2 == 1 else max(1, w - 1)))
    return cv2.boxFilter(
        np.ascontiguousarray(arr, dtype=np.float32),
        cv2.CV_32F,
        (kw, kh),
        normalize=True,
        borderType=cv2.BORDER_REPLICATE,
    )


def _min_filter_5x5(arr):
    """Fast 5x5 local minimum used to detect 1-2px dark glyph outlines/drop-shadows."""
    return cv2.erode(
        np.ascontiguousarray(arr, dtype=np.float32),
        _BOX_FILTER_5X5,
        borderType=cv2.BORDER_REPLICATE,
    )


def _max_filter_5x5(arr):
    """Fast 5x5 local maximum used to detect bright strokes adjacent to dark outlines."""
    return cv2.dilate(
        np.ascontiguousarray(arr, dtype=np.float32),
        _BOX_FILTER_5X5,
        borderType=cv2.BORDER_REPLICATE,
    )


def _enclosed_outline_mask_np(dark_mask, radius=6):
    """Return pixels bounded on opposing sides by true dark outline pixels (erases open white flashes)."""
    r = max(2, int(radius))
    h, w = dark_mask.shape
    d = np.ascontiguousarray(dark_mask, dtype=np.uint8)
    # 1D directional dilations check whether a dark outline exists within r px on both left+right or up+down.
    k_h = np.ones((1, r + 1), dtype=np.uint8)
    k_v = np.ones((r + 1, 1), dtype=np.uint8)
    pad_h = np.pad(d, ((0, 0), (r, r)), mode="constant", constant_values=0)
    dil_h = cv2.dilate(pad_h, k_h, anchor=(0, 0))
    # dil_h[:, x] == max over [x .. x + r] in pad_h -> in original coords:
    # left [x - r .. x] is dil_h[:, :w]; right [x .. x + r] is dil_h[:, r : r + w].
    has_left = dil_h[:, :w] > 0
    has_right = dil_h[:, r : r + w] > 0
    pad_v = np.pad(d, ((r, r), (0, 0)), mode="constant", constant_values=0)
    dil_v = cv2.dilate(pad_v, k_v, anchor=(0, 0))
    has_up = dil_v[:h, :] > 0
    has_down = dil_v[r : r + h, :] > 0
    return (has_left & has_right) | (has_up & has_down)


def _compute_overlay_foreground_np(rgb_np, chroma_reject=1.15):
    """Isolates pure neutral-white HUD glyphs with true dark outlines; suppresses colored VFX and white flashes."""
    f = rgb_np.astype(np.float32)
    min_c = f.min(axis=2)
    max_c = f.max(axis=2)
    chroma = max_c - min_c
    lum = 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]

    # Strict neutral-white core: any pixel with R!=G!=B (blue portals, red fire, etc.) drops to 0
    white_core = np.clip(min_c - float(chroma_reject) * chroma, 0.0, 255.0)

    # Test luminance separately so saturated effects cannot pass as dark outlines.
    dark_val = 0.55 * max_c + 0.45 * lum
    local_min_w = _min_filter_5x5(white_core)
    local_min_dark = _min_filter_5x5(dark_val)
    effective_min = np.maximum(local_min_w, local_min_dark * 0.72)
    local_max_w = _max_filter_5x5(white_core)

    is_outline = (dark_val < 95.0) & (local_max_w > 110.0)
    is_glyph_core = (white_core > 155.0) & (effective_min < 65.0)
    bg_wt = np.where(is_outline | is_glyph_core, 0.0, 1.0).astype(np.float32)
    wt_mean = _box_filter_2d(bg_wt, 13, 27)
    val_mean = _box_filter_2d(white_core * bg_wt, 13, 27)
    local_bg = np.where(wt_mean > 0.02, val_mean / np.maximum(wt_mean, 0.02), white_core)

    # Estimate the local RGB background and recover the white overlay's alpha.
    rgb_bg = np.stack([
        _box_filter_2d(f[:, :, c] * bg_wt, 13, 27) / np.maximum(wt_mean, 0.02)
        for c in range(3)
    ], axis=2)
    headroom = 255.0 - rgb_bg
    valid_channels = headroom > 24.0
    alpha_channels = np.clip((f - rgb_bg) / np.maximum(headroom, 12.0), 0.0, 1.0)
    valid_count = valid_channels.sum(axis=2)
    alpha_mean = (alpha_channels * valid_channels).sum(axis=2) / np.maximum(valid_count, 1)
    alpha_low = np.min(np.where(valid_channels, alpha_channels, 1.0), axis=2)
    alpha_high = np.max(np.where(valid_channels, alpha_channels, 0.0), axis=2)
    alpha_spread = np.where(valid_count >= 2, alpha_high - alpha_low, 0.0)
    alpha_agreement = np.where(valid_count >= 2, np.clip(1.0 - alpha_spread / 0.35, 0.0, 1.0), 0.55)
    text_context = (local_max_w > 110.0) & (effective_min < 68.0)
    white_alpha = alpha_mean * alpha_agreement * text_context.astype(np.float32) * 255.0
    alpha_local_min = _min_filter_5x5(white_alpha)
    alpha_halo = np.clip((white_alpha - alpha_local_min) / 42.0, 0.05, 1.0)
    alpha_outline_gate = np.clip((76.0 - np.maximum(alpha_local_min, local_min_dark * 0.72)) / 54.0, 0.08, 1.0)
    alpha_signal = white_alpha * alpha_halo * alpha_outline_gate

    # A glyph stroke MUST sit next to its true dark HUD outline.
    halo_contrast = np.clip((white_core - local_min_w) / 42.0, 0.05, 1.0)
    dark_outline_gate = np.clip((76.0 - effective_min) / 54.0, 0.08, 1.0)
    outline_boost = np.clip((72.0 - effective_min) * (local_max_w * (1.0 / 255.0)), 0.0, 255.0)

    fg_signal = (
        np.clip(white_core - 0.88 * local_bg + 0.65 * outline_boost, 0.0, 255.0)
        * halo_contrast
        * dark_outline_gate
    )
    # Over bright pure-white flashes, erase open white background outside the 1px dark outline.
    white_bg_frac = float((white_core > 180.0).mean()) if white_core.size else 0.0
    if white_bg_frac > 0.25:
        encl = _enclosed_outline_mask_np(dark_val < 120.0, radius=max(5, int(round(f.shape[0] * 0.28))))
        is_wb = min(1.0, (white_bg_frac - 0.25) * 6.0)
        bg_gate = np.where(encl, 1.0, 1.0 - is_wb).astype(np.float32)
        fg_signal = fg_signal * bg_gate
        alpha_signal = alpha_signal * bg_gate

    support = _resource_white_support(min_c)
    fg_signal = np.maximum(fg_signal, alpha_signal) * support
    mx = float(fg_signal.max()) if fg_signal.size else 0.0
    if mx > 12.0:
        fg_u8 = np.clip(fg_signal * (255.0 / mx), 0.0, 255.0).astype(np.uint8)
    else:
        fg_u8 = np.clip(white_core * dark_outline_gate * support, 0.0, 255.0).astype(np.uint8)
    fg_rgb = np.ascontiguousarray(np.repeat(fg_u8[:, :, None], 3, axis=2))
    return fg_rgb, white_core, halo_contrast


def _score_box_foreground(white_core, halo_contrast, x0, y0, x1, y1):
    """Scores how strongly a detected box exhibits top-layer HUD white-stroke + dark-halo characteristics."""
    h, w = white_core.shape
    ix0 = max(0, min(w - 1, int(round(x0))))
    iy0 = max(0, min(h - 1, int(round(y0))))
    ix1 = max(ix0 + 1, min(w, int(round(x1))))
    iy1 = max(iy0 + 1, min(h, int(round(y1))))
    patch_w = white_core[iy0:iy1, ix0:ix1]
    patch_h = halo_contrast[iy0:iy1, ix0:ix1]
    if patch_w.size == 0:
        return 0.0
    p90 = float(np.percentile(patch_w, 90))
    mean_h = float(patch_h.mean())
    return (p90 / 255.0) * (0.45 + 0.55 * mean_h)


class SpatialAnchorMemory:
    """Remembers exact HUD number coordinates (in 1920x1080 ref space) to mask out numbers beneath."""

    def __init__(self, initial_dict=None):
        self.anchors = {}
        if isinstance(initial_dict, dict):
            self.load_dict(initial_dict)

    def load_dict(self, data):
        self.anchors.clear()
        if not isinstance(data, dict):
            return
        for name, item in data.items():
            if name not in STAT_NAMES or not isinstance(item, dict):
                continue
            box = item.get("box")
            if not (isinstance(box, (list, tuple)) and len(box) == 4):
                continue
            try:
                bx0, by0, bx1, by1 = [float(v) for v in box]
                if bx1 <= bx0 or by1 <= by0:
                    continue
                self.anchors[name] = {
                    "box": [bx0, by0, bx1, by1],
                    "xc": float(item.get("xc", (bx0 + bx1) * 0.5)),
                    "yc": float(item.get("yc", (by0 + by1) * 0.5)),
                    "glyph_h": max(8.0, float(item.get("glyph_h", by1 - by0))),
                    "halo_score": float(item.get("halo_score", 0.7)),
                    "hits": int(item.get("hits", 1)),
                    "locked": bool(item.get("locked", False)),
                    "reference": bool(item.get("reference", False)),
                }
            except (TypeError, ValueError):
                continue

    def to_dict(self):
        return {
            name: {
                "box": [round(v, 2) for v in a["box"]],
                "xc": round(a["xc"], 2),
                "yc": round(a["yc"], 2),
                "glyph_h": round(a["glyph_h"], 2),
                "halo_score": round(a["halo_score"], 3),
                "hits": int(a["hits"]),
                "locked": bool(a["locked"]),
                "reference": bool(a.get("reference", False)),
            }
            for name, a in self.anchors.items()
        }

    def clear(self):
        self.anchors.clear()

    def invalidate_outside_zones(self, search_zones):
        for name in list(self.anchors.keys()):
            side = "left" if name in SIDE_ORDER["left"] else "right"
            zone = search_zones.get(side)
            if not zone:
                continue
            zx0, zy0, zx1, zy1 = zone
            a = self.anchors[name]
            if not (zx0 - 8 <= a["xc"] <= zx1 + 8 and zy0 - 8 <= a["yc"] <= zy1 + 8):
                del self.anchors[name]

    def update_from_strip(self, name, glyph_box_union, union_origin, sx, sy, halo_score=0.75, stable=False, force=False):
        if sx <= 0 or sy <= 0:
            return
        ux0, uy0 = union_origin
        gx0 = (ux0 + glyph_box_union[0]) / sx
        gy0 = (uy0 + glyph_box_union[1]) / sy
        gx1 = (ux0 + glyph_box_union[2]) / sx
        gy1 = (uy0 + glyph_box_union[3]) / sy
        xc = (gx0 + gx1) * 0.5
        yc = (gy0 + gy1) * 0.5
        gh = max(8.0, gy1 - gy0)
        prev = self.anchors.get(name)
        if prev is None:
            self.anchors[name] = {
                "box": [gx0, gy0, gx1, gy1],
                "xc": xc,
                "yc": yc,
                "glyph_h": gh,
                "halo_score": float(halo_score),
                "hits": 1,
                "locked": False,
                "reference": False,
            }
            return
        if force:
            self.anchors[name] = {
                "box": [gx0, gy0, gx1, gy1],
                "xc": xc,
                "yc": yc,
                "glyph_h": gh,
                "halo_score": float(halo_score),
                "hits": 1,
                "locked": False,
                "reference": False,
            }
            return
        # If already locked, refuse wild jumps and only nudge smoothly via EMA
        if prev["locked"] and abs(yc - prev["yc"]) > max(8.0, prev["glyph_h"] * 0.75):
            return
        # Screenshot-derived anchors are conservative priors. Let verified detections
        # nudge them gradually, rather than immediately moving a permanent HUD seed.
        alpha = 0.12 if prev.get("reference", False) else (0.18 if prev["locked"] else 0.45)
        pbox = prev["box"]
        prev["box"] = [
            (1.0 - alpha) * pbox[0] + alpha * gx0,
            (1.0 - alpha) * pbox[1] + alpha * gy0,
            (1.0 - alpha) * pbox[2] + alpha * gx1,
            (1.0 - alpha) * pbox[3] + alpha * gy1,
        ]
        prev["xc"] = (1.0 - alpha) * prev["xc"] + alpha * xc
        prev["yc"] = (1.0 - alpha) * prev["yc"] + alpha * yc
        prev["glyph_h"] = (1.0 - alpha) * prev["glyph_h"] + alpha * gh
        prev["halo_score"] = (1.0 - alpha) * prev["halo_score"] + alpha * float(halo_score)
        if stable:
            prev["hits"] += 1
            if prev["hits"] >= 3:
                prev["locked"] = True
                prev["reference"] = False

    def confirm_stable(self, name):
        a = self.anchors.get(name)
        if a is not None:
            a["hits"] += 1
            if a["hits"] >= 3:
                a["locked"] = True
                a["reference"] = False

    def get_zone_anchor(self, name, zone_abs, sx, sy):
        a = self.anchors.get(name)
        if a is None:
            return None
        zx0, zy0, _, _ = zone_abs
        bx0, by0, bx1, by1 = a["box"]
        return {
            "x0": bx0 * sx - zx0,
            "y0": by0 * sy - zy0,
            "x1": bx1 * sx - zx0,
            "y1": by1 * sy - zy0,
            "xc": a["xc"] * sx - zx0,
            "yc": a["yc"] * sy - zy0,
            "glyph_h": a["glyph_h"] * sy,
            "locked": a["locked"],
            "reference": bool(a.get("reference", False)),
        }

    def get_strip_corridor(self, name, strip_box_union, union_origin, sx, sy):
        """Returns (yc_local, glyph_h_px, x0_local, x1_local, locked) inside strip_box_union."""
        sy0, sy1, sx0, sx1 = strip_box_union
        sh = max(1, sy1 - sy0)
        sw = max(1, sx1 - sx0)
        a = self.anchors.get(name)
        if a is None:
            return (sh * 0.5, max(10.0, sh * 0.72), 2.0, float(sw - 2), False)
        ux0, uy0 = union_origin
        bx0, _, bx1, _ = a["box"]
        yc_local = (a["yc"] * sy - uy0) - sy0
        x0_local = (bx0 * sx - ux0) - sx0
        x1_local = (bx1 * sx - ux0) - sx0
        if not 0 <= yc_local < sh or x1_local <= 0 or x0_local >= sw:
            return None
        return (yc_local, max(8.0, a["glyph_h"] * sy), x0_local, x1_local, a["locked"])


# Only labels used to identify HUD rows are accepted. Other known counters reserve
# their physical row without assigning it to an overlay bar.
_HUD_LABELS = (
    "life", "shield", "ward", "mana", "spirit", "rage", "infernal flame", "darkness",
    "guard", "honour", "glory", "valour", "combo", "flask charges", "charm charges",
    "flask and charm charges", "crossbow bolts", "ammo", "crossbow bolts ammo",
    "endurance charges", "frenzy charges", "power charges", "endurance frenzy and power charges",
    "elemental infusion", "elemental infusions",
)
_HUD_LABEL_KEYS = {label.replace(" ", ""): label for label in _HUD_LABELS}
_HUD_LABEL_KEYS.update(energyshield="shield", sorceryward="ward", health="life",
                       honor="honour", valor="valour", llfe="life", splrit="spirit")


class _HudLabel(NamedTuple):
    name: str
    y: float
    height: float
    right: float = 0.0
    number_box: tuple[float, float, float, float] | None = None


def _read_hud_labels(ocr, rgb):
    results = ocr.readtext(np.ascontiguousarray(rgb), detail=1, paragraph=False, min_size=5,
                           mag_ratio=2.0, width_ths=0.2, text_threshold=0.52, low_text=0.24,
                           link_threshold=0.28)
    lines = []
    numbers = []
    for box, text, confidence in results:
        left, right = min(pt[0] for pt in box), max(pt[0] for pt in box)
        top, bottom = min(pt[1] for pt in box), max(pt[1] for pt in box)
        y, height = (top + bottom) / 2, max(1, bottom - top)
        pair = _explicit_resource_pair(text)
        if pair is not None and confidence >= 0.44:
            patch = rgb[max(0, math.floor(top)):math.ceil(bottom), max(0, math.floor(left)):math.ceil(right), :3]
            if np.count_nonzero(patch.min(axis=2) >= RESOURCE_WHITE_LEVEL) >= 3:
                numbers.append((y, left, (left, top, right, bottom), confidence))
            continue
        # CRAFT can join a label to its numeric suffix or split a multiword label.
        digit = re.search(r"\d", text)
        prefix = text[:digit.start()] if digit else text
        words = re.sub(r"[^a-z]", "", prefix.lower().replace("&", "and"))
        if not words or confidence < 0.35:
            continue
        if (digit and words in _HUD_LABEL_KEYS and confidence >= 0.44
                and _explicit_resource_pair(text[digit.start():]) is not None):
            estimate = left + (right - left) * digit.start() / len(text)
            number_left = max(left, estimate - height * 0.65)
            patch = rgb[max(0, math.floor(top)):math.ceil(bottom), max(0, math.floor(number_left)):math.ceil(right), :3]
            if np.count_nonzero(patch.min(axis=2) >= RESOURCE_WHITE_LEVEL) >= 3:
                numbers.append((y, number_left, (number_left, top, right, bottom), confidence))
                right = number_left
        part = (left, words, right)
        for row_y, row_height, parts in lines:
            if abs(y - row_y) <= min(height, row_height) * 0.50:
                parts.append(part)
                break
        else:
            lines.append((y, height, [part]))
    labels = []
    for y, height, parts in lines:
        name = _HUD_LABEL_KEYS.get("".join(word for _, word, _ in sorted(parts)))
        if name:
            right = max(right for _, _, right in parts)
            number = min((item for item in numbers if item[1] >= right and abs(item[0] - y) <= max(4, height * 0.35)),
                         key=lambda item: (abs(item[0] - y), -item[3]), default=None)
            labels.append(_HudLabel(name, y, height, right, number[2] if number else None))
    return labels


def _bind_hud_labels(blocks, labels, expected):
    """Reserve named rows before positional assignment, including non-bar counters."""
    assigned, used = {}, set()
    for index, block in enumerate(blocks):
        y = block["yc"]
        label = min(labels, key=lambda item: abs(item.y - y), default=None)
        if label is None or abs(label.y - y) > max(4, min(label.height, block["bh"]) * 0.65):
            continue
        used.add(index)
        if label.name in expected:
            old = assigned.get(label.name)
            if old is None or abs(label.y - y) < abs(label.y - blocks[old]["yc"]):
                assigned[label.name] = index
    return assigned, used


def _conflicting_resource_rows(strips, labels, zone_top):
    """Identify numeric strips that line up with a different HUD label."""
    conflicts = set()
    rows = tuple(label for label in labels if label.name in SIDE_ORDER["right"])
    for name in SIDE_ORDER["right"]:
        if name not in strips:
            continue
        top, bottom, _, _ = strips[name]
        center = (top + bottom) / 2 - zone_top
        label = min(rows, key=lambda item: abs(item.y - center), default=None)
        if label is not None and label.name != name and abs(label.y - center) <= max(3, label.height * 0.6):
            conflicts.add(name)
    return conflicts


def _read_labeled_resource(ocr, bgr, label, labels, column_right, prev_max, *, scale=1.0):
    """Recover a number from a named row whose glyphs escaped the row detector."""
    height, width = bgr.shape[:2]
    glyph_box = label.number_box
    center_y = (glyph_box[1] + glyph_box[3]) / 2 if glyph_box else label.y
    # CRAFT's number box includes a margin that can pick up scenery above and below the digits.
    half_height = (glyph_box[3] - glyph_box[1]) * 0.40 if glyph_box else label.height * 0.65
    top = max(0, round(center_y) - math.ceil(half_height))
    bottom = min(height, round(center_y + half_height))
    for other in labels:
        other_box = other.number_box
        other_y = (other_box[1] + other_box[3]) / 2 if other_box else other.y
        midpoint = round((center_y + other_y) / 2)
        if other.y < label.y:
            top = max(top, midpoint)
        elif other.y > label.y:
            bottom = min(bottom, midpoint)
    if glyph_box is not None:
        left = min(width, round(label.right) + 1)
        right = width
        crop_left = max(left, math.floor(glyph_box[0] - label.height * 0.25))
        crop_right = min(right, math.ceil(glyph_box[2] + label.height * 0.25))
    else:
        right = min(width, round(column_right + label.height * 0.65))
        left = max(0, round(column_right - label.height * 3.2))
        if label.right < right - label.height * 1.5:
            left = max(left, round(label.right) + 2)
        else:
            left = max(left, round(right - label.height * 5))
        crop_left, crop_right = left, right
    sub_crop = bgr[top:bottom, crop_left:crop_right]
    # Try the native dual-channel HUD font reader first: avoids slow CRAFT calls and
    # prevents scenery specks next to digits from appending false trailing digits.
    nat_pair, nat_avg, nat_min, nat_mrg, nat_box, _ = _read_native_resource_pair(
        sub_crop, scale=scale, prev_max=prev_max,
    )
    if nat_pair is not None and nat_avg >= 0.66 and nat_min >= 0.52 and nat_mrg >= 0.035 and nat_box is not None:
        pair, glyphs = nat_pair, nat_box
    else:
        pair, confidence, glyphs = _easyocr_resource_pair(
            ocr, sub_crop, prev_max, numbered_box=True,
        )
        if pair is None or confidence < 0.48:
            return None, None, None
    x0, y0, x1, y1 = glyphs
    glyph_box = (crop_left + x0, top + y0, crop_left + x1, top + y1)
    # Leave room for additional current/maximum digits while excluding scenery
    # beyond the right-aligned value and the neighboring resource rows.
    current, maximum = pair
    extra_digits = len(f"{max(maximum * 10, current * 2):,}") - len(f"{current:,}")
    digit_width = (glyph_box[2] - glyph_box[0]) / len(f"{current:,}/{maximum:,}")
    left_pad = max(label.height * 0.60, extra_digits * digit_width)
    strip_left = left if pair == (0, 0) else max(left, math.floor(glyph_box[0] - left_pad))
    strip_right = min(right, math.ceil(glyph_box[2] + label.height * 0.20))
    if bottom <= top or strip_right - strip_left < 8:
        return None, None, None
    return pair, (top, bottom, strip_left, strip_right), glyph_box


def _channel_bounds(bgr):
    blue, green, red = np.moveaxis(bgr, -1, 0)
    return np.minimum(np.minimum(blue, green), red), np.maximum(np.maximum(blue, green), red)


_RESOURCE_OUTLINE_KERNEL = np.ones((5, 5), dtype=np.uint8)


def _resource_glyph_ink(bgr):
    # Keep a bright stroke core and a softer antialiasing band. The band lets
    # the same glyph match across changes in the scenery behind it.
    lo, hi = _channel_bounds(bgr)
    chroma = hi - lo
    edge = lo - cv2.erode(lo, _RESOURCE_OUTLINE_KERNEL)
    core = (lo >= RESOURCE_WHITE_LEVEL) & (edge >= 65)
    stroke = (lo >= 140) & (chroma <= 65) & (edge >= 32) & _resource_white_support(lo)
    return core.astype(np.uint8) + stroke


def _resource_glyphs_match(ink, previous):
    if previous is None:
        return False
    # A few isolated pixels may change as scenery passes along the outline.
    diff = ((ink == 2) & (previous == 0)) | ((previous == 2) & (ink == 0))
    return np.count_nonzero(diff) <= 3


def _resource_scan_ink(crop, accepted, last_ink, now, *, changed, due, failed, pending):
    """Return the ink to scan and whether the frame matches the last accepted read."""
    if accepted is not None and np.array_equal(crop, accepted[0]):
        return None, True
    ink = _resource_glyph_ink(crop)
    has_digits = np.count_nonzero(ink == 2) >= 16
    if (accepted is not None and has_digits
            and (np.array_equal(ink, accepted[1])
                 or (now - accepted[2] < 1.0 and _resource_glyphs_match(ink, accepted[1])))):
        return None, True
    # Retry fresh glyphs immediately, including small changes missed by the GPU diff.
    # Keep scenery over an unreadable row from repeatedly triggering OCR.
    fresh_digits = has_digits and not _resource_glyphs_match(ink, last_ink)
    if due or fresh_digits or pending or (changed and not failed):
        return ink, False
    return None, False


# Native 1080p PoE 2 resource glyphs (0-9, ',', '/') aligned to a shared 20-row
# vertical coordinate frame so oldstyle ascenders/descenders (6/8 vs 3/4/5/7/9)
# and full-height '/' stay anchored relative to each other across resolutions.
_RESOURCE_GLYPH_REF_H = 20
_RESOURCE_GLYPH_CHARS = "0123456789,/"
_RESOURCE_GLYPH_BODY_CHARS = "0123456789,"
_RESOURCE_GLYPH_STRINGS = {
    "0": (3, "000042000 006889830 069305970 494000794 780000387 970000088 980000087 980000087 890000097 794000593 388300860 059978700 000341000"),
    "1": (3, "00020 04883 69983 01593 01593 01593 01593 01583 01593 00593 00593 01594"),
    "2": (3, "0023100 4888851 7722783 3200585 0000594 0000672 0004862 0006620 0057200 0472000 5854444 6999997"),
    "3": (3, "0032100 4899951 7622793 3100693 0001682 0027720 0058851 0002794 0000595 0000595 0000694 0004872 4678620 5652000"),
    "4": (3, "00000310 00005841 00048920 00177820 00666820 03725820 06515820 37205820 67546954 89998999 00005820 00005820 00004861 00003631"),
    "5": (4, "699999 686663 660000 860000 899850 004897 000089 000089 000089 000089 000696 458960 665000"),
    "6": (2, "00047762 00797668 05960002 08800000 49600000 69678870 89644798 89400099 89400079 69500069 39800079 08940086 02898860 00034000"),
    "7": (4, "8999997 5788883 0000681 0002761 0006820 0007610 0048200 0077100 0483100 0781000 2741000 6820000 5410000"),
    "8": (2, "00577500 08855880 49400593 59400580 49840770 05988600 01789800 07748980 68000896 87000397 88000097 69400595 08988850 00133000 00000001"),
    "9": (3, "00033000 03889850 09600893 49000596 89000089 89000089 89400099 59840498 05898498 00000097 00000594 20000880 77568930 06886000"),
    ",": (13, "64 69 45 70"),
    "/": (2, "00077 00097 00296 00493 00690 00880 00960 03940 05900 06800 09700 09500 49000 69000 97000 96000 94000 80000"),
}
_RESOURCE_GLYPH_ADVANCE_1080P = {
    "0": 10.0, "1": 6.0, "2": 8.0, "3": 8.0, "4": 9.5,
    "5": 8.0, "6": 9.5, "7": 8.0, "8": 9.5, "9": 9.5,
    ",": 4.0, "/": 6.5,
}
_NATIVE_NO_READ = (None, 0.0, 0.0, 0.0, None, None)


@lru_cache(maxsize=16)
def _resource_glyph_bank(scale_key):
    """Build dual-channel (white core + black outline ring) kernels and packed GEMM matrices."""
    scale = float(scale_key)
    h_s = max(10, int(round(_RESOURCE_GLYPH_REF_H * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    templates = {}
    for ch in _RESOURCE_GLYPH_CHARS:
        y0, encoded = _RESOURCE_GLYPH_STRINGS[ch]
        rows = encoded.split()
        raw = np.zeros((_RESOURCE_GLYPH_REF_H, len(rows[0])), dtype=np.float32)
        for ri, row in enumerate(rows):
            if y0 + ri < _RESOURCE_GLYPH_REF_H:
                raw[y0 + ri] = [ord(c) - 48 for c in row]
        padded = np.pad(raw, ((0, 0), (1, 1)), mode="constant", constant_values=0.0)
        mx = float(padded.max())
        if mx > 0.0:
            padded *= (1.0 / mx)
        # Build core, peak, and 1px outline ring at 1080p FIRST so outline thickness scales proportionally.
        core_ref = np.clip((padded - 0.28) * (1.0 / 0.72), 0.0, 1.0).astype(np.float32)
        peak_ref = (padded >= 0.58).astype(np.float32)
        if peak_ref.sum() < 1.0:
            peak_ref = (padded >= 0.40).astype(np.float32)
        dil_ref = cv2.dilate((padded >= 0.26).astype(np.uint8), _KERNEL_3X3)
        ring_ref = ((dil_ref > 0) & (padded < 0.14)).astype(np.float32)
        if ring_ref.shape[1] >= 3:
            ring_ref[:, 0] *= 0.45
            ring_ref[:, -1] *= 0.45
        if ch == "1":
            # Emphasize top & bottom black caps so vertical white UI/loot-box borders never imitate '1'.
            ring_ref[1:3, :] *= 2.4
            ring_ref[15:17, :] *= 2.4

        w_s = max(4, int(round(padded.shape[1] * scale)))
        if abs(scale - 1.0) > 1e-3:
            core = cv2.resize(core_ref, (w_s, h_s), interpolation=interp)
            peak = cv2.resize(peak_ref, (w_s, h_s), interpolation=interp)
            ring = cv2.resize(ring_ref, (w_s, h_s), interpolation=interp)
            peak = (peak >= max(0.25, float(peak.max()) * 0.55)).astype(np.float32)
            ring = np.where(core >= 0.25, 0.0, ring).astype(np.float32)
        else:
            core, peak, ring = core_ref, peak_ref, ring_ref

        templates[ch] = {
            "core": np.ascontiguousarray(core / max(1e-6, float(core.sum())), dtype=np.float32),
            "peak_mask": peak > 0,
            "ring": np.ascontiguousarray(ring / max(1e-6, float(ring.sum())), dtype=np.float32),
            "w": w_s,
            "h": h_s,
            "adv": _RESOURCE_GLYPH_ADVANCE_1080P[ch] * scale,
        }

    # Pack all 11 non-slash templates into contiguous (W_max * H_s, 11) matrices for zero-copy BLAS GEMM.
    w_max = max(templates[ch]["w"] for ch in _RESOURCE_GLYPH_BODY_CHARS)
    n_body = len(_RESOURCE_GLYPH_BODY_CHARS)
    k_core = np.zeros((w_max, h_s, n_body), dtype=np.float32)
    k_ring = np.zeros((w_max, h_s, n_body), dtype=np.float32)
    for idx, ch in enumerate(_RESOURCE_GLYPH_BODY_CHARS):
        t = templates[ch]
        w_c = t["w"]
        k_core[:w_c, :, idx] = t["core"].T
        k_ring[:w_c, :, idx] = t["ring"].T
    k_core_2d = np.ascontiguousarray(k_core.reshape(w_max * h_s, n_body))
    k_ring_2d = np.ascontiguousarray(k_ring.reshape(w_max * h_s, n_body))
    return templates, h_s, w_max, k_core_2d, k_ring_2d


def _read_native_resource_pair(bgr, *, scale=1.0, prev_max=None, hint=None):
    """Match resource digits using white strokes and dark outlines.

    Return (pair, avg_score, min_score, min_margin, glyph_box, next_hint) or _NATIVE_NO_READ.
    """
    if bgr is None or bgr.ndim != 3 or bgr.shape[0] < 8 or bgr.shape[1] < 14:
        return _NATIVE_NO_READ
    scale = max(0.5, min(3.0, float(scale)))
    templates, h_t, w_max, k_core_2d, k_ring_2d = _resource_glyph_bank(round(scale, 3))
    h, w = bgr.shape[:2]

    b = bgr[:, :, 0]
    g = bgr[:, :, 1]
    r = bgr[:, :, 2]
    lo = np.minimum(np.minimum(b, g), r)
    white_thr = RESOURCE_WHITE_LEVEL if scale >= 0.85 else max(
        180, int(round(RESOURCE_WHITE_LEVEL * (0.78 + 0.25 * scale)))
    )
    if int(np.count_nonzero(lo >= white_thr)) < max(5, int(round(10 * scale * scale))):
        return _NATIVE_NO_READ
    hi = np.maximum(np.maximum(b, g), r)

    lo_f = lo.astype(np.float32)
    hi_f = hi.astype(np.float32)
    chroma = hi_f - lo_f
    lum_f = 0.114 * b.astype(np.float32) + 0.587 * g.astype(np.float32) + 0.299 * r.astype(np.float32)

    # True black outline metric (0.55*hi + 0.45*lum): zero on EVERY saturated bright color
    # and pure white (255), while staying strong on black outlines even with 4:2:0 portal bleed.
    dark_metric = 0.55 * hi_f + 0.45 * lum_f
    d_obs = np.clip((162.0 - dark_metric) * (1.0 / 120.0), 0.0, 1.0).astype(np.float32)

    # White core: soft-chroma neutral white + outline-boosted thin-stroke recovery inside true dark outlines.
    w_floor = 105.0 if scale >= 0.85 else 90.0
    w_neutral = np.clip((lo_f - 0.55 * chroma - w_floor) * (1.0 / 120.0), 0.0, 1.0)
    local_max_d = cv2.dilate(d_obs, _KERNEL_3X3)
    w_outlined = (
        np.clip((lum_f - 130.0) * (1.0 / 100.0), 0.0, 1.0)
        * np.clip((local_max_d - 0.22) * (1.0 / 0.55), 0.0, 1.0)
        * np.clip((lo_f - 85.0) * (1.0 / 85.0), 0.0, 1.0)
    )
    w_obs = np.maximum(w_neutral, 0.88 * w_outlined).astype(np.float32)
    o_obs = (0.76 * d_obs + 0.24 * (1.0 - w_obs)).astype(np.float32)

    pad_y = max(2, (h_t - h + 5) // 2) if h < h_t + 4 else 2
    pad_x = max(2, int(round(2 * scale)))
    w_pad = np.pad(w_obs, ((pad_y, pad_y), (pad_x, pad_x)), mode="constant", constant_values=0.0)
    o_pad = np.pad(o_obs, ((pad_y, pad_y), (pad_x, pad_x)), mode="constant", constant_values=0.5)
    d_pad = np.pad(d_obs, ((pad_y, pad_y), (pad_x, pad_x)), mode="constant", constant_values=0.5)
    lo_pad = np.pad(lo, ((pad_y, pad_y), (pad_x, pad_x)), mode="constant", constant_values=0)

    t_sl = templates["/"]
    sl_w_px = t_sl["w"]
    if w_pad.shape[0] < h_t or w_pad.shape[1] < sl_w_px:
        return _NATIVE_NO_READ

    # Step 1: Locate slash '/' candidates (fast hinted window check first when available).
    slash_cands = []
    if hint is not None:
        hy, hx = int(hint[0]), int(hint[1])
        y_lo = max(0, hy - 1)
        y_hi = min(w_pad.shape[0] - h_t, hy + 1)
        x_lo = max(0, hx - 2)
        x_hi = min(w_pad.shape[1] - sl_w_px, hx + 2)
        if y_lo <= y_hi and x_lo <= x_hi:
            sub_w = cv2.matchTemplate(w_pad[y_lo : y_hi + h_t, x_lo : x_hi + sl_w_px], t_sl["core"], cv2.TM_CCORR)
            sub_o = cv2.matchTemplate(o_pad[y_lo : y_hi + h_t, x_lo : x_hi + sl_w_px], t_sl["ring"], cv2.TM_CCORR)
            sub_sc = np.where((sub_w >= 0.32) & (sub_o >= 0.42) & ((sub_w + sub_o) >= 0.94),
                              0.48 * sub_w + 0.52 * sub_o, -1.0)
            bi = int(np.argmax(sub_sc))
            by, bx = divmod(bi, sub_sc.shape[1])
            if float(sub_sc[by, bx]) > 0.0:
                sy_h, sx_h = y_lo + by, x_lo + bx
                sl_d = float((d_pad[sy_h : sy_h + h_t, sx_h : sx_h + sl_w_px] * t_sl["ring"]).sum())
                if sl_d >= 0.25:
                    slash_cands.append((sy_h, sx_h, float(sub_sc[by, bx])))

    full_slash_searched = False

    def _find_all_slashes():
        nonlocal full_slash_searched
        if full_slash_searched:
            return
        full_slash_searched = True
        sl_w = cv2.matchTemplate(w_pad, t_sl["core"], cv2.TM_CCORR)
        sl_o = cv2.matchTemplate(o_pad, t_sl["ring"], cv2.TM_CCORR)
        sl_score = np.where((sl_w >= 0.32) & (sl_o >= 0.42) & ((sl_w + sl_o) >= 0.94),
                            0.48 * sl_w + 0.52 * sl_o, -1.0)
        flat_idx = np.flatnonzero(sl_score > 0.0)
        if not flat_idx.size:
            return
        order = flat_idx[np.argsort(sl_score.ravel()[flat_idx])[::-1]]
        sw_cols = sl_score.shape[1]
        min_sep = max(2, int(round(2.5 * scale)))
        for fi in order:
            sy, sx = divmod(int(fi), sw_cols)
            if all(abs(sx - ox) > min_sep or abs(sy - oy) > min_sep for oy, ox, _ in slash_cands):
                sl_d = float((d_pad[sy : sy + h_t, sx : sx + sl_w_px] * t_sl["ring"]).sum())
                if sl_d >= 0.25:
                    slash_cands.append((sy, sx, float(sl_score[sy, sx])))
                    if len(slash_cands) >= 4:
                        break

    if not slash_cands:
        _find_all_slashes()
    if not slash_cands:
        return _NATIVE_NO_READ

    tol = max(1, int(round(1.6 * scale)))
    sl_adv = t_sl["adv"]
    comma_adv = templates[","]["adv"]
    w_pad_w = w_pad.shape[1]
    min_char_w = min(templates[ch]["w"] for ch in _RESOURCE_GLYPH_BODY_CHARS)
    hud_core_bin = None

    def get_hud_core_bin():
        nonlocal hud_core_bin
        if hud_core_bin is None:
            hud_core_bin = (lo_pad >= white_thr) & (cv2.dilate((d_pad >= 0.42).astype(np.uint8), _KERNEL_3X3) > 0)
        return hud_core_bin

    def eval_y_scores(y0):
        # Zero-copy BLAS GEMM scores all 11 chars across both channels in ~25 microseconds.
        n_pos = w_pad_w - min_char_w + 1
        if n_pos <= 0:
            return {}
        w_slice_p = np.pad(w_pad[y0 : y0 + h_t], ((0, 0), (0, w_max)), mode="constant", constant_values=0.0)
        o_slice_p = np.pad(o_pad[y0 : y0 + h_t], ((0, 0), (0, w_max)), mode="constant", constant_values=0.5)
        wt = np.ascontiguousarray(w_slice_p.T)
        ot = np.ascontiguousarray(o_slice_p.T)
        stride0 = wt.strides[0]
        win_w = np.lib.stride_tricks.as_strided(wt, shape=(n_pos, w_max * h_t), strides=(stride0, 4))
        win_o = np.lib.stride_tricks.as_strided(ot, shape=(n_pos, w_max * h_t), strides=(stride0, 4))
        cw_all = win_w @ k_core_2d
        co_all = win_o @ k_ring_2d
        ch_map = {}
        for idx, ch in enumerate(_RESOURCE_GLYPH_BODY_CHARS):
            t = templates[ch]
            valid_len = w_pad_w - t["w"] + 1
            if valid_len <= 0:
                continue
            cw = cw_all[:valid_len, idx]
            co = co_all[:valid_len, idx]
            if ch == ",":
                sc = np.where((cw >= 0.36) & (co >= 0.34), 0.52 * cw + 0.48 * co, -1.0)
            else:
                sc = np.where((cw >= 0.44) & (co >= 0.44), 0.50 * cw + 0.50 * co, -1.0)
            ch_map[ch] = (sc.tolist(), valid_len, t["adv"])
        return ch_map

    def verify_placements(y0, placements):
        peak_hits = 0
        digit_cnt = 0
        max_lo_seen = 0
        for ch, bx in placements:
            t = templates[ch]
            w_c = t["w"]
            d_val = float((d_pad[y0 : y0 + h_t, bx : bx + w_c] * t["ring"]).sum())
            if ch != ",":
                if d_val < 0.24:
                    return False
                if ch == "1":
                    # A true '1' is bounded above and below by dark outline, unlike a full-height UI box border.
                    r_top = max(0, int(round(2 * scale)))
                    r_bot = min(h_t - 1, int(round(15 * scale)))
                    c_mid0 = max(1, w_c // 2 - 1)
                    c_mid1 = min(w_c, c_mid0 + max(2, int(round(2 * scale))))
                    if (float(w_pad[y0 + r_top, bx + c_mid0 : bx + c_mid1].max()) > 0.65
                            and float(w_pad[y0 + r_bot, bx + c_mid0 : bx + c_mid1].max()) > 0.65):
                        return False
                lo_patch = lo_pad[y0 : y0 + h_t, bx : bx + w_c]
                p_mask = t["peak_mask"]
                if p_mask.any():
                    lo_core = lo_patch[p_mask]
                    lo_max = int(lo_core.max())
                    if lo_max > max_lo_seen:
                        max_lo_seen = lo_max
                    if lo_max >= white_thr:
                        peak_hits += 1
                    elif float(lo_core.mean()) < white_thr - 65:
                        return False
                digit_cnt += 1
        return digit_cnt > 0 and max_lo_seen >= white_thr and peak_hits >= max(1, int(math.ceil(digit_cnt * 0.65)))

    def _has_outlined_digit_in_span(y0, x0, x1):
        hcb = get_hud_core_bin()
        ry0 = y0 + max(1, int(round(3 * scale)))
        ry1 = min(hcb.shape[0], y0 + int(round(15 * scale)))
        x0 = max(0, int(x0))
        x1 = min(w_pad_w, int(x1))
        if x1 - x0 < 3 or ry1 <= ry0:
            return False
        patch = hcb[ry0:ry1, x0:x1]
        # Ignore full-height vertical UI/loot-box borders that run straight past top & bottom of the row.
        r_above = y0 + max(0, int(round(1 * scale)))
        r_below = min(w_pad.shape[0] - 1, y0 + h_t - max(1, int(round(2 * scale))))
        border_cols = (w_pad[r_above, x0:x1] > 0.65) & (w_pad[r_below, x0:x1] > 0.65)
        if border_cols.any():
            patch = patch & (~border_cols[None, :])
        if int(np.count_nonzero(patch)) < max(5, int(round(7 * scale * scale))):
            return False
        ys = np.flatnonzero(patch.any(axis=1))
        return (ys[-1] - ys[0] + 1) >= max(5, int(round(7.5 * scale)))

    def has_undecoded_digit_next(y0, x_edge, direction, *, check_across_comma=False):
        span_w = max(4, int(round(5.0 * scale)))
        gap = max(1, int(round(1.0 * scale)))
        if direction < 0:
            x1 = int(round(x_edge)) - gap
            if _has_outlined_digit_in_span(y0, x1 - span_w, x1):
                return True
            if check_across_comma:
                # Guard against dropping a leading '1,' (e.g., 1,663 -> 663) when a bright streak hits ','.
                cx1 = int(round(x_edge - comma_adv))
                if _has_outlined_digit_in_span(y0, cx1 - max(4, int(round(5.5 * scale))), cx1):
                    return True
            return False
        x0 = int(round(x_edge)) + gap
        return _has_outlined_digit_in_span(y0, x0, x0 + span_w)

    surplus_base = 0.58
    min_mrg_req = 0.025 if scale < 0.90 else 0.030
    digits = "0123456789"
    digits_and_comma = "0123456789,"

    def decode_side(ch_map, start_x, going_right):
        results = []
        beam = [(float(start_x), "", 1.0, 0.0, 0.0, 1.0, ())]
        for _ in range(len(f"{MAX_RESOURCE_VALUE:,}")):
            next_beam = []
            for x_pos, txt, min_s, sum_s, surp, min_m, pl in beam:
                cands_here = []
                nd_since = len(txt) - txt.rfind(",") - 1 if "," in txt else len(txt)
                # Split into explicit branches; Cython 3.3 miscompiles mixed-type bool/ternary into ((PyObject *)int).
                if going_right:
                    if not txt or txt[-1] == ",":
                        allow_comma = False
                    elif "," in txt:
                        allow_comma = nd_since == 3
                    else:
                        allow_comma = 1 <= len(txt) <= 3
                else:
                    allow_comma = nd_since == 3
                for ch in (digits_and_comma if allow_comma else digits):
                    entry = ch_map.get(ch)
                    if entry is None:
                        continue
                    sc_list, sc_len, adv = entry
                    ix = int(round(x_pos if going_right else (x_pos - adv)))
                    lo_x = 0 if ix - tol < 0 else ix - tol
                    hi_x = sc_len - 1 if ix + tol >= sc_len else ix + tol
                    if lo_x > hi_x:
                        continue
                    bs = -1.0
                    bx = lo_x
                    for xi in range(lo_x, hi_x + 1):
                        v = sc_list[xi]
                        if v > bs:
                            bs = v
                            bx = xi
                    if bs > 0.0:
                        cands_here.append((bs, ch, bx, (bx + adv) if going_right else float(bx), adv))
                if allow_comma and not any(c[1] == "," and c[0] >= 0.52 for c in cands_here):
                    x_shifted = (x_pos + comma_adv) if going_right else (x_pos - comma_adv)
                    for ch in digits:
                        entry = ch_map.get(ch)
                        if entry is None:
                            continue
                        sc_list, sc_len, adv = entry
                        ix = int(round(x_shifted if going_right else (x_shifted - adv)))
                        lo_x = 0 if ix - tol < 0 else ix - tol
                        hi_x = sc_len - 1 if ix + tol >= sc_len else ix + tol
                        if lo_x > hi_x:
                            continue
                        bs = -1.0
                        bx = lo_x
                        for xi in range(lo_x, hi_x + 1):
                            v = sc_list[xi]
                            if v > bs:
                                bs = v
                                bx = xi
                        if bs >= 0.64:
                            cands_here.append((bs - 0.03, "," + ch, bx, (bx + adv) if going_right else float(bx), adv))
                if not cands_here:
                    if txt and txt[-1] != ",":
                        final_t = txt if going_right else txt[::-1]
                        results.append((final_t, sum_s / max(1, len(pl)), min_s, surp, min_m, x_pos, pl))
                    continue
                best_d_s = 0.0
                best_d_ch = ""
                second_d_s = 0.0
                for bs, ch, _, _, _ in cands_here:
                    if ch != ",":
                        if bs > best_d_s:
                            second_d_s = best_d_s
                            best_d_s = bs
                            best_d_ch = ch
                        elif bs > second_d_s:
                            second_d_s = bs
                if txt and txt[-1] != ",":
                    final_t = txt if going_right else txt[::-1]
                    results.append((final_t, sum_s / max(1, len(pl)), min_s, surp, min_m, x_pos, pl))
                cands_here.sort(key=lambda c: -c[0])
                for bs, ch, bx, nx, adv in cands_here[:3]:
                    if ch == ",":
                        m = 0.20
                        new_pl = (*pl, (",", bx))
                        add_surp = max(0.0, bs - 0.50) * (0.35 * adv / max(1.0, 8.0 * scale))
                    else:
                        dch = ch[-1]
                        other = second_d_s if ch == best_d_ch else best_d_s
                        m = max(0.0, bs - other)
                        new_pl = (*pl, (dch, bx))
                        # Weight surplus by normalized glyph width so two mediocre '1's never outscore one crisp '0'.
                        add_surp = (bs - surplus_base) * (adv / max(1.0, 8.0 * scale))
                    next_beam.append((
                        nx, txt + ch, bs if bs < min_s else min_s, sum_s + bs,
                        surp + add_surp, m if m < min_m else min_m, new_pl,
                    ))
            if not next_beam:
                break
            next_beam.sort(key=lambda b: b[4], reverse=True)
            beam = next_beam[:5]
        for x_pos, txt, min_s, sum_s, surp, min_m, pl in beam:
            if txt and txt[-1] != ",":
                final_t = txt if going_right else txt[::-1]
                results.append((final_t, sum_s / max(1, len(pl)), min_s, surp, min_m, x_pos, pl))
        valid = []
        for txt, avg_s, min_s, surp, min_m, edge_x, pl in results:
            if "," in txt:
                parts = txt.split(",")
                if not (1 <= len(parts[0]) <= 3 and all(len(p) == 3 for p in parts[1:])) or parts[0].startswith("0"):
                    continue
            elif len(txt) > 1 and txt.startswith("0"):
                continue
            val = int(txt.replace(",", ""))
            valid.append((val, txt, avg_s, min_s, surp, min_m, edge_x, pl))
        return valid

    scores_cache = {}
    best_overall = None
    idx_cand = 0
    while idx_cand < len(slash_cands):
        sy, sx, sl_s = slash_cands[idx_cand]
        idx_cand += 1
        ch_map = scores_cache.get(sy)
        if ch_map is None:
            ch_map = eval_y_scores(sy)
            scores_cache[sy] = ch_map
        if not ch_map:
            continue
        rights = decode_side(ch_map, sx + sl_adv, True)
        if not rights:
            if idx_cand == len(slash_cands) and not full_slash_searched:
                _find_all_slashes()
            continue
        lefts = decode_side(ch_map, sx, False)
        if not lefts:
            if idx_cand == len(slash_cands) and not full_slash_searched:
                _find_all_slashes()
            continue
        cands = []
        for cur, cur_t, c_avg, c_min, c_surp, c_m, lx, c_pl in lefts:
            cur_digits_len = len(cur_t.replace(",", ""))
            for mx, mx_t, m_avg, m_min, m_surp, m_m, rx, m_pl in rights:
                if not _valid_resource_pair(cur, mx):
                    continue
                n_pl = len(c_pl) + 1 + len(m_pl)
                avg_all = (c_avg * len(c_pl) + sl_s + m_avg * len(m_pl)) / n_pl
                min_all = min(c_min, sl_s, m_min)
                min_margin = min(c_m, m_m)
                if avg_all < 0.65 or min_all < 0.48 or min_margin < min_mrg_req:
                    continue
                comma_pen = 0.22 * ((cur >= 1000 and "," not in cur_t) + (mx >= 1000 and "," not in mx_t))
                max_bonus = 0.10 if (prev_max is not None and mx == prev_max) else 0.0
                rank = c_surp + m_surp + (sl_s - surplus_base) + 0.30 * avg_all + 0.20 * min_all + max_bonus - comma_pen
                cands.append((rank, (cur, mx), avg_all, min_all, min_margin, lx, rx, c_pl, m_pl, cur_digits_len))
        cands.sort(key=lambda x: -x[0])
        for rank, pair, avg_all, min_all, min_margin, lx, rx, c_pl, m_pl, cur_dlen in cands[:5]:
            if best_overall is not None and rank <= best_overall[0]:
                break
            all_pl = (*c_pl, ("/", sx), *m_pl)
            if not verify_placements(sy, all_pl):
                continue
            check_comma_left = (cur_dlen > 0 and cur_dlen % 3 == 0 and pair[1] >= 1000)
            if (has_undecoded_digit_next(sy, lx, -1, check_across_comma=check_comma_left)
                    or has_undecoded_digit_next(sy, rx, +1)):
                continue
            gx0 = max(0.0, float(min(bx for _, bx in all_pl) - pad_x + 1))
            gx1 = min(float(w), float(max(bx + templates[ch]["w"] for ch, bx in all_pl) - pad_x - 1))
            gy0 = max(0.0, float(sy - pad_y + int(round(2 * scale))))
            gy1 = min(float(h), float(sy - pad_y + h_t - int(round(1 * scale))))
            best_overall = (rank, pair, avg_all, min_all, min_margin, (gx0, gy0, max(gx0 + 4.0, gx1), max(gy0 + 4.0, gy1)), (sy, sx))
            break
        if best_overall is not None and best_overall[2] >= 0.74 and best_overall[3] >= 0.62 and best_overall[4] >= 0.035:
            break
        if idx_cand == len(slash_cands) and not full_slash_searched:
            _find_all_slashes()

    if best_overall is None:
        return _NATIVE_NO_READ
    _, pair, avg_all, min_all, min_margin, gbox, next_hint = best_overall
    return pair, float(avg_all), float(min_all), float(min_margin), gbox, next_hint


def _resource_isolation_geometry(bgr):
    low, high = _channel_bounds(bgr)
    support = _resource_white_support(low)
    if not support.any():
        return None
    neutral = low.astype(np.float32) - 1.05 * (high - low)
    ink = np.clip((neutral - 130) * 2.75, 0, 255).astype(np.uint8) * support
    height, width = ink.shape
    # Over bright white explosions/flashes, open white background floods neutral >= 130;
    # keep only white strokes enclosed by true dark HUD outlines.
    if float((ink >= 120).mean()) > 0.28:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        dark = (0.55 * high.astype(np.float32) + 0.45 * gray) < 120.0
        encl = _enclosed_outline_mask_np(dark, radius=max(5, int(round(height * 0.28))))
        ink = np.where(encl, ink, 0).astype(np.uint8)
        support = support & encl
    _, labels_cc, stats, _ = cv2.connectedComponentsWithStats((ink >= 45).astype(np.uint8), connectivity=8)
    components = stats[1:]
    keep = (components[:, cv2.CC_STAT_HEIGHT] >= height * 0.29) & (components[:, cv2.CC_STAT_AREA] >= height * 0.17)
    digit_indices = np.flatnonzero(keep) + 1
    if len(digit_indices) < 2:
        return None
    digits = stats[digit_indices]
    # Reject stray distant left/right background text separated by a large horizontal gap from the main cluster.
    if len(digits) >= 3:
        order = np.argsort(digits[:, cv2.CC_STAT_LEFT])
        ordered = digits[order]
        max_gap = max(14.0, height * 0.90)
        groups = [[ordered[0]]]
        for row in ordered[1:]:
            prev_right = max(r[cv2.CC_STAT_LEFT] + r[cv2.CC_STAT_WIDTH] for r in groups[-1])
            if row[cv2.CC_STAT_LEFT] - prev_right > max_gap:
                groups.append([row])
            else:
                groups[-1].append(row)
        if len(groups) > 1:
            # Prefer the rightmost group that still has at least 2 digit-sized components.
            valid_groups = [grp for grp in groups if len(grp) >= 2]
            if valid_groups:
                digits = np.asarray(valid_groups[-1])
    left = max(0, int(digits[:, cv2.CC_STAT_LEFT].min()) - 2)
    right = min(width, int((digits[:, cv2.CC_STAT_LEFT] + digits[:, cv2.CC_STAT_WIDTH]).max()) + 2)
    return slice(left, right), ink, support


def _isolated_resource_image(bgr, *, projection="neutral"):
    """Trim around opaque, digit-sized strokes in a calibrated number strip."""
    if projection == "bright":
        low, high = _channel_bounds(bgr)
        support = _resource_white_support(low)
        if not support.any():
            return None
        # The native digits are brighter (~240-254) than scenery and quest tracker labels (~175-194) drawn beneath them.
        neutral = low.astype(np.float32) - 1.05 * (high - low)
        ink = np.clip((neutral - 190) * (255 / 50), 0, 255).astype(np.uint8) * support
        if float((ink >= 120).mean()) > 0.28:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            dark = (0.55 * high.astype(np.float32) + 0.45 * gray) < 120.0
            encl = _enclosed_outline_mask_np(dark, radius=max(5, int(round(ink.shape[0] * 0.28))))
            ink = np.where(encl, ink, 0).astype(np.uint8)
        columns = np.flatnonzero((ink >= 40).any(axis=0))
        if len(columns) < 8:
            return None
        left = max(0, int(columns[0]) - 2)
        right = min(ink.shape[1], int(columns[-1]) + 3)
        return 255 - ink[:, left:right]
    return _resource_isolation_view(bgr, _resource_isolation_geometry(bgr), projection)


def _resource_isolation_view(bgr, geometry, projection):
    if geometry is None:
        return None
    span, ink, support = geometry
    if projection == "luminance":
        return 255 - cv2.cvtColor(bgr[:, span], cv2.COLOR_BGR2GRAY) * support[:, span]
    return 255 - ink[:, span]


def _recognize_isolated_resources(ocr, crops, *, projection="neutral", gpu_reader=None, geometry_cache=None):
    """Recognize verified HUD rows without rerunning the full OCR detector."""
    images = {}
    for name, crop in crops.items():
        if geometry_cache is None or projection == "bright":
            image = _isolated_resource_image(crop, projection=projection)
        else:
            if name not in geometry_cache:
                geometry_cache[name] = _resource_isolation_geometry(crop)
            image = _resource_isolation_view(crop, geometry_cache[name], projection)
        if image is not None:
            images[name] = image
    if not images:
        return {}
    if (gpu_reader is not None and gpu_reader.enabled and gpu_reader.use_cuda
            and all(image.shape[1] >= image.shape[0] for image in images.values())):
        try:
            reads = gpu_reader.recognize_number_images(tuple(images.values()))
        except (RuntimeError, ValueError):
            pass
        else:
            return {name: pair for name, (text, confidence) in zip(images, reads)
                    if confidence >= 0.86 and (pair := _explicit_resource_pair(text)) is not None}
    panel = np.full((sum(image.shape[0] for image in images.values()),
                     max(image.shape[1] for image in images.values())), 255, dtype=np.uint8)
    rows, bounds = {}, []
    top = 0
    for name, image in images.items():
        height, width = image.shape
        bottom = top + height
        panel[top:bottom, :width] = image
        bounds.append([0, width, top, bottom])
        rows[top] = name
        top = bottom
    try:
        reads = ocr.recognize(panel, horizontal_list=bounds, free_list=[],
                              allowlist="0123456789,./|\\ ", contrast_ths=0.0,
                              batch_size=len(bounds), detail=1)
    except (RuntimeError, ValueError, TypeError, IndexError):
        return {}
    results = {}
    for box, text, confidence in reads:
        name = rows.get(int(box[0][1]))
        if name is None or confidence < 0.86:
            continue
        pair = _explicit_resource_pair(text)
        if pair is not None:
            results[name] = pair
    return results


def _read_anchored_resource(ocr, bgr, name, anchor, labels, *, scale=1.0, prev_max=None, gpu_reader=None):
    """Read an obscured row at a previously measured number location."""
    if anchor is None or anchor["reference"]:
        return None, None
    glyph_h = anchor["glyph_h"]
    center_y = anchor["yc"]
    if any(label.name != name and abs(label.y - center_y) <= label.height / 2 for label in labels):
        return None, None
    height, width = bgr.shape[:2]
    top = max(0, math.floor(center_y - glyph_h * 0.40))
    bottom = min(height, math.ceil(center_y + glyph_h * 0.40))
    left = max(0, math.floor(anchor["x0"] - glyph_h * 0.55))
    right = min(width, math.ceil(anchor["x1"] + glyph_h * 0.18))
    if bottom - top < 6 or right - left < 8:
        return None, None
    sub = bgr[top:bottom, left:right]
    nat_pair, nat_avg, nat_min, nat_mrg, nat_box, _ = _read_native_resource_pair(
        sub, scale=scale, prev_max=prev_max,
    )
    if nat_pair is not None and nat_avg >= 0.66 and nat_min >= 0.52 and nat_mrg >= 0.035 and nat_box is not None:
        return nat_pair, (top, bottom, left, right)
    readings = _recognize_isolated_resources(ocr, {name: sub}, projection="bright", gpu_reader=gpu_reader)
    return readings.get(name), (top, bottom, left, right)


def _read_extrapolated_mana(
    ocr, bgr, strips, glyph_boxes, labels, zone_origin, *, scale=1.0, prev_max=None, hint_pitch=None, gpu_reader=None
):
    """Recover an obscured Mana row directly above calibrated right-side rows (e.g., behind quest tracker text)."""
    height, width = bgr.shape[:2]
    if height < 16 or width < 24:
        return None, None, None
    rx0, ry0 = zone_origin
    known_rows = []
    right_edges = []
    row_heights = []
    for name in ("spirit", "rage", "darkness"):
        gbox = glyph_boxes.get(name)
        strip = strips.get(name)
        if gbox is not None:
            gx0, gy0, gx1, gy1 = gbox
            yc = (gy0 + gy1) * 0.5 - ry0
            rh = max(8.0, gy1 - gy0)
            known_rows.append((name, yc, gy0 - ry0, rh))
            right_edges.append(gx1 - rx0)
            row_heights.append(rh)
        elif strip is not None:
            sy0, sy1, sx0, sx1 = strip
            yc = (sy0 + sy1) * 0.5 - ry0
            rh = max(8.0, sy1 - sy0)
            known_rows.append((name, yc, sy0 - ry0, rh))
            right_edges.append(sx1 - rx0)
            row_heights.append(rh)
    for label in labels:
        if label.name in ("spirit", "rage", "darkness") and not any(r[0] == label.name for r in known_rows):
            nbox = label.number_box
            if nbox is not None:
                yc = (nbox[1] + nbox[3]) * 0.5
                rh = max(8.0, nbox[3] - nbox[1])
                known_rows.append((label.name, yc, nbox[1], rh))
                right_edges.append(nbox[2])
                row_heights.append(rh)
            else:
                known_rows.append((label.name, label.y, label.y - label.height * 0.5, max(8.0, label.height)))
                row_heights.append(max(8.0, label.height))
    if not known_rows:
        return None, None, None

    known_rows.sort(key=lambda item: item[1])
    top_name, top_yc, top_y0, top_h = known_rows[0]
    row_h = float(np.median(row_heights)) if row_heights else max(12.0, 16.0 * scale)

    # Compute row pitch from calibrated right-side neighbors, left-side hint_pitch, or 1080p reference spacing.
    diffs = [known_rows[i + 1][1] - known_rows[i][1] for i in range(len(known_rows) - 1)]
    valid_diffs = [d for d in diffs if max(10.0, 14.0 * scale) <= d <= max(44.0, 38.0 * scale)]
    if valid_diffs:
        pitch = float(np.median(valid_diffs))
    elif hint_pitch is not None and max(10.0, 14.0 * scale) <= hint_pitch <= max(44.0, 38.0 * scale):
        pitch = float(hint_pitch)
    else:
        pitch = max(12.0, 23.5 * scale)

    y_mana = top_yc - pitch
    if y_mana < 4.0 or y_mana >= top_yc - max(8.0, row_h * 0.6):
        return None, None, None
    if any(label.name != "mana" and abs(label.y - y_mana) <= max(4.0, label.height * 0.5) for label in labels):
        return None, None, None

    half_h = max(9.0 * scale, pitch * 0.50)
    top = max(0, math.floor(y_mana - half_h))
    midpoint = round((y_mana + top_yc) * 0.5)
    bottom = min(height, midpoint, math.ceil(y_mana + half_h))
    if bottom - top < 8:
        return None, None, None

    col_right = float(max(right_edges)) if right_edges else float(width)
    right = min(width, math.ceil(col_right + max(6.0, 6.0 * scale)))
    span_w = max(84.0 * scale, row_h * 5.2)
    left = max(0, math.floor(col_right - span_w))
    label_rights = [
        float(getattr(label, "right", 0.0) or 0.0)
        for label in labels
        if label.name in ("spirit", "rage", "darkness") and float(getattr(label, "right", 0.0) or 0.0) > 0.0
    ]
    if label_rights:
        max_lbl_r = max(label_rights)
        if max_lbl_r < right - max(36.0, 42.0 * scale):
            left = max(left, round(max_lbl_r) + 1)
    if right - left < 16:
        return None, None, None

    sub = bgr[top:bottom, left:right]
    nat_pair, nat_avg, nat_min, nat_mrg, nat_box, _ = _read_native_resource_pair(
        sub, scale=scale, prev_max=prev_max,
    )
    pair = None
    gbox = None
    if nat_pair is not None and nat_avg >= 0.66 and nat_min >= 0.52 and nat_mrg >= 0.035 and nat_box is not None:
        pair = nat_pair
        nx0, ny0, nx1, ny1 = nat_box
        gbox = (left + nx0, top + ny0, left + nx1, top + ny1)
    else:
        bright_reads = _recognize_isolated_resources(ocr, {"mana": sub}, projection="bright", gpu_reader=gpu_reader)
        pair = bright_reads.get("mana")
        if pair is None:
            return None, None, None
        # Derive a tight glyph box from the bright neutral digit columns.
        low, high = _channel_bounds(sub)
        support = _resource_white_support(low)
        neutral = low.astype(np.float32) - 1.05 * (high - low)
        ink_b = np.clip((neutral - 190) * (255 / 50), 0, 255).astype(np.uint8) * support
        cols = np.flatnonzero((ink_b >= 40).any(axis=0))
        rows_nz = np.flatnonzero((ink_b >= 40).any(axis=1))
        if len(cols) >= 6 and len(rows_nz) >= 5:
            gbox = (left + float(cols[0]), top + float(rows_nz[0]), left + float(cols[-1] + 1), top + float(rows_nz[-1] + 1))

    if gbox is not None:
        current, maximum = pair
        extra_digits = len(f"{max(maximum * 10, current * 2):,}") - len(f"{current:,}")
        digit_width = max(4.0, (gbox[2] - gbox[0]) / max(3, len(f"{current:,}/{maximum:,}")))
        gh = max(8.0, gbox[3] - gbox[1])
        left_pad = max(gh * 0.75, extra_digits * digit_width + gh * 0.35)
        strip_left = left if pair == (0, 0) else max(left, math.floor(gbox[0] - left_pad))
        strip_right = min(right, math.ceil(gbox[2] + max(4.0, gh * 0.25)))
    else:
        strip_left, strip_right = left, right
    if strip_right - strip_left < 8:
        return None, None, None
    return pair, (top, bottom, strip_left, strip_right), gbox


def detect_resource_rows(ocr, image_or_array, side, anchor_memory=None, zone_abs=None, scale=(1.0, 1.0)):
    rgb = np.asarray(image_or_array if isinstance(image_or_array, np.ndarray) else image_or_array.convert("RGB"))
    h, w = rgb.shape[:2]
    readings, _, _, scores = _calibrate_side_strips(
        ocr, rgb, side, (0, 0, w, h), (w, h), anchor_memory=anchor_memory, abs_zone=zone_abs, scale=scale,
    )
    return [{"pair": pair, "name": name, "confidence": min(0.99, 0.65 + scores[name] * 0.35)}
            for name, pair in readings.items()]


def _calibrate_side_strips(ocr, rgb_np, side, rel_zone, union_size, anchor_memory=None, abs_zone=None, scale=(1.0, 1.0), prev_max_map=None, chroma_reject=0.68, use_anchor_prior=True, labels=None):
    """Fallback CPU/CRAFT locator using foreground isolation, right-aligned HUD stack ordering, and spatial anchor memory."""
    src_np = np.ascontiguousarray(rgb_np)
    white = src_np.min(axis=2)
    support = _resource_white_support(white)
    if not support.any():
        return {}, {}, {}, {}
    h, w = int(src_np.shape[0]), int(src_np.shape[1])
    fg_rgb, white_core, halo_contrast = _compute_overlay_foreground_np(src_np, chroma_reject=chroma_reject)
    if labels is None:
        labels = _read_hud_labels(ocr, src_np)
    expected = tuple(name for name in SIDE_ORDER[side]
                     if name != "darkness" or any(label.name == name for label in labels))
    sx, sy = scale

    def _extract(img_arr):
        results = ocr.readtext(img_arr, detail=1, allowlist="0123456789,./|\\ ", min_size=5, canvas_size=2560, mag_ratio=1.8, text_threshold=0.52, low_text=0.24, link_threshold=0.28, contrast_ths=0.04, adjust_contrast=0.75)
        raw_items = []
        for bbox, text, conf in results:
            xs = [float(p[0]) for p in bbox]
            ys = [float(p[1]) for p in bbox]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            fg_s = _score_box_foreground(white_core, halo_contrast, x0, y0, x1, y1)
            raw_items.append({
                "x0": x0, "x1": x1, "y0": y0, "y1": y1,
                "yc": (y0 + y1) / 2.0,
                "bh": max(6.0, y1 - y0),
                "text": str(text),
                "fg_score": fg_s,
                "conf": float(conf),
            })

        # Merge same-row CRAFT fragments ONLY when vertical alignment, font height, and horizontal gap match
        raw_items.sort(key=lambda r: (r["yc"], r["x0"]))
        rows = []
        for item in raw_items:
            placed = False
            for row in rows:
                min_bh = min(row["bh"], item["bh"])
                max_bh = max(row["bh"], item["bh"])
                row_x1 = max(it["x1"] for it in row["items"])
                row_x0 = min(it["x0"] for it in row["items"])
                h_gap = max(0.0, max(item["x0"] - row_x1, row_x0 - item["x1"]))
                if (
                    abs(item["yc"] - row["yc"]) <= max(4.5, min_bh * 0.45)
                    and (max_bh / max(1.0, min_bh)) <= 1.55
                    and h_gap <= max(28.0, max_bh * 1.9)
                ):
                    row["items"].append(item)
                    row["yc"] = sum(it["yc"] for it in row["items"]) / len(row["items"])
                    row["bh"] = sum(it["bh"] for it in row["items"]) / len(row["items"])
                    placed = True
                    break
            if not placed:
                rows.append({"yc": item["yc"], "bh": item["bh"], "items": [item]})

        blocks = []
        for row in rows:
            items = sorted(row["items"], key=lambda it: it["x0"])
            merged_text = " ".join(it["text"] for it in items)
            merged_pair = _parse_number_pair(merged_text)
            if merged_pair is not None:
                bx0 = min(it["x0"] for it in items)
                by0 = min(it["y0"] for it in items)
                bx1 = max(it["x1"] for it in items)
                by1 = max(it["y1"] for it in items)
                fg_s = _score_box_foreground(white_core, halo_contrast, bx0, by0, bx1, by1)
                blocks.append({
                    "yc": (by0 + by1) * 0.5,
                    "xc": (bx0 + bx1) * 0.5,
                    "x1": bx1,
                    "bh": max(6.0, by1 - by0),
                    "pair": merged_pair,
                    "box": (bx0, by0, bx1, by1),
                    "fg_score": fg_s,
                    "conf": sum(it["conf"] for it in items) / len(items),
                })
            else:
                for it in items:
                    p = _parse_number_pair(it["text"])
                    if p is not None:
                        blocks.append({
                            "yc": it["yc"],
                            "xc": (it["x0"] + it["x1"]) * 0.5,
                            "x1": it["x1"],
                            "bh": it["bh"],
                            "pair": p,
                            "box": (it["x0"], it["y0"], it["x1"], it["y1"]),
                            "fg_score": it["fg_score"],
                            "conf": it["conf"],
                        })
                        break
        blocks.sort(key=lambda b: b["yc"])
        return blocks

    all_blocks = _extract(fg_rgb)
    if len(all_blocks) < len(expected):
        all_blocks.extend(_extract(src_np * support[:, :, None]))
    if not all_blocks:
        white_np = np.repeat((white * support)[:, :, None], 3, axis=2)
        all_blocks.extend(_extract(white_np))

    # Multiple OCR projections often report the same physical readout.
    distinct = []
    for block in sorted(all_blocks, key=lambda b: b["conf"] + b["fg_score"], reverse=True):
        if all(abs(block["yc"] - other["yc"]) > min(block["bh"], other["bh"]) * 0.55 for other in distinct):
            distinct.append(block)
    all_blocks = distinct
    named, used_indices = _bind_hud_labels(all_blocks, labels, expected)
    assigned = {name: all_blocks[i] for name, i in named.items()}
    reserved = {label.name for label in labels}

    # Pass 1: Match anchored slots if prior allowed
    if use_anchor_prior and anchor_memory and abs_zone:
        for i, name in enumerate(expected):
            if name in reserved:
                continue
            anchor = anchor_memory.get_zone_anchor(name, abs_zone, sx, sy)
            if anchor is None:
                continue
            p_max = prev_max_map.get(name) if prev_max_map else None
            best_idx = None
            best_score = -1.0
            for b_idx, block in enumerate(all_blocks):
                if b_idx in used_indices:
                    continue
                dy = abs(block["yc"] - anchor["yc"])
                dx = abs(block["xc"] - anchor["xc"])
                h_ratio = max(block["bh"], anchor["glyph_h"]) / max(1.0, min(block["bh"], anchor["glyph_h"]))
                dy_limit = (
                    max(18.0, anchor["glyph_h"] * 1.35)
                    if anchor.get("reference", False)
                    else max(10.0, anchor["glyph_h"] * 0.90)
                )
                if dy > dy_limit or (anchor["locked"] and h_ratio > 1.75):
                    continue
                spatial_s = max(0.0, 2.5 - dy / max(5.0, anchor["glyph_h"] * 0.6)) + max(0.0, 1.0 - dx / max(40.0, anchor["glyph_h"] * 3.0))
                max_bonus = 1.2 if (p_max is not None and block["pair"][1] == p_max) else 0.0
                score = spatial_s + block["fg_score"] * 1.6 + block["conf"] * 0.4 + max_bonus
                if score > best_score:
                    best_score = score
                    best_idx = b_idx
            if best_idx is not None:
                assigned[name] = all_blocks[best_idx]
                used_indices.add(best_idx)

    # Pass 2: Right-aligned HUD vertical stack assignment (supports compact top-half stacks as well as full zones)
    remaining = [(idx, b) for idx, b in enumerate(all_blocks) if idx not in used_indices]
    remaining.sort(key=lambda item: item[1]["yc"])
    if remaining:
        slot_cursor = 0
        for idx, blk in remaining:
            while slot_cursor < len(expected) and (expected[slot_cursor] in assigned or expected[slot_cursor] in reserved):
                slot_cursor += 1
            if slot_cursor >= len(expected):
                break
            assigned[expected[slot_cursor]] = blk
            used_indices.add(idx)
            slot_cursor += 1

    zx0, zy0, zx1, zy1 = rel_zone
    uw, uh = union_size
    strips = {}
    readings = {}
    glyph_boxes = {}
    halo_scores = {}
    raw_boxes = []
    for name in expected:
        if name not in assigned:
            continue
        block = assigned[name]
        readings[name] = block["pair"]
        halo_scores[name] = block["fg_score"]
        bx0, by0, bx1, by1 = block["box"]
        glyph_boxes[name] = (zx0 + bx0, zy0 + by0, zx0 + bx1, zy0 + by1)
        bh = max(8.0, by1 - by0)
        pad_x_left = max(12, int(round(bh * 1.35)))
        pad_x_right = max(6, int(round(bh * 0.55)))
        pad_y = max(2, int(round(bh * 0.25)))
        # Leave room for wider readings when a zero-capacity resource becomes available.
        sx0 = zx0 if block["pair"] == (0, 0) else max(zx0, min(zx1 - 4, zx0 + int(round(bx0)) - pad_x_left))
        sy0 = max(zy0, min(zy1 - 4, zy0 + int(round(by0)) - pad_y))
        sx1 = max(sx0 + 4, min(zx1, uw, zx0 + int(round(bx1)) + pad_x_right))
        sy1 = max(sy0 + 4, min(zy1, uh, zy0 + int(round(by1)) + pad_y))
        raw_boxes.append([name, block["yc"], sy0, sy1, sx0, sx1])

    # Clamp vertical boundaries between neighbor bars on the same side so rows never overlap
    raw_boxes.sort(key=lambda item: item[1])
    for i in range(len(raw_boxes) - 1):
        upper = raw_boxes[i]
        lower = raw_boxes[i + 1]
        if upper[3] > lower[2]:
            mid = zy0 + int(round((upper[1] + lower[1]) * 0.5))
            upper[3] = max(upper[2] + 4, min(upper[3], mid))
            lower[2] = min(lower[3] - 4, max(lower[2], mid))

    for name, _yc, sy0, sy1, sx0, sx1 in raw_boxes:
        strips[name] = (sy0, sy1, sx0, sx1)
    return readings, strips, glyph_boxes, halo_scores


class Stat:
    def __init__(self, on_change=None):
        self._on_change = on_change
        self.reset()

    def reset(self):
        self.cur = None
        self.max = None
        self.previous_max = None
        self.last_good = 0.0
        self.reset_confirmation()

    def reset_confirmation(self):
        self._pending_pair = None
        self._pending_at = 0.0

    def needs_digit_confirmation(self, reading):
        # Both projections can lose a digit or pick up a bright stroke from
        # the scenery. Natural transitions such as 9 -> 10 remain immediate.
        if reading is None or self.cur is None or reading[1] != self.max:
            return False
        current, maximum = reading
        return (current > 0 and current != maximum and len(str(current)) != len(str(self.cur))
                and abs(current - self.cur) > max(2, math.ceil(maximum * 0.04)))

    def needs_current_confirmation(self, reading):
        if self.cur is None:
            return False
        current, maximum = reading
        return (current > 0 and current != maximum and (
            len(str(current)) != len(str(self.cur))
            or abs(current - self.cur) > max(2, math.ceil(maximum * 0.04))
        ))

    def feed(self, reading, now=None, *, corroborated=False, confirmed_maximum=False):
        if reading is None:
            return False
        current, maximum = reading
        if maximum < 0 or current < 0 or (maximum == 0 and current != 0):
            return False
        now = time.monotonic() if now is None else now

        if self.cur is not None and self.max is not None:
            max_changed = maximum != self.max
            # Confirm a new maximum independently of the current value, which
            # can keep changing between reads as the resource regenerates.
            needs_confirmation = (max_changed and not confirmed_maximum) or (
                not max_changed and not corroborated and self.needs_current_confirmation(reading)
            )
            if needs_confirmation:
                pending = self._pending_pair
                confirmed = pending is not None and pending[1] == maximum and now - self._pending_at <= 1.2
                if confirmed and not max_changed:
                    pending_current = pending[0]
                    # A regenerating resource may change on every frame, even below a digit boundary.
                    confirmed = current == pending_current or (
                        (pending_current - self.cur) * (current - self.cur) > 0
                        and abs(current - pending_current) <= max(2, math.ceil(maximum * 0.04))
                    )
                if not confirmed:
                    self._pending_pair = (current, maximum)
                    self._pending_at = now
                    return False

        self._pending_pair = None
        changed = (current != self.cur or maximum != self.max)
        if maximum != self.max:
            self.previous_max = self.max
        self.cur, self.max = current, maximum
        self.last_good = now
        if changed and self._on_change is not None:
            self._on_change()
        return True

    def touch(self, now=None):
        if self.cur is not None and self.max is not None:
            self.last_good = time.monotonic() if now is None else now
