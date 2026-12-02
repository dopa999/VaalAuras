"""Screen-capture backends, monitor coordinates, and game window focus."""

import ctypes
from ctypes import wintypes as _wintypes
import os
import re
import sys
import time

import mss
import numpy as np

from va_linux import (
    focus_window as _linux_focus_window,
    get_active_window as _linux_get_active_window,
    is_poe2_in_foreground_linux as _linux_is_poe2_in_foreground,
    make_linux_click_through as _linux_make_click_through,
)


try:
    import dxcam
except ImportError:
    dxcam = None

try:
    from dxcam._libs.d3d11 import D3D11_BOX as _D3D11_BOX
    from dxcam.core.stagesurf import StageSurface as _DXCAM_STAGE_SURFACE
except Exception:
    _D3D11_BOX = None
    _DXCAM_STAGE_SURFACE = None


def _open_mss():
    factory = getattr(mss, "MSS", None)
    return factory() if factory is not None else mss.mss()


_USER32 = ctypes.windll.user32 if sys.platform == "win32" else None
if _USER32 is not None:
    _USER32.GetForegroundWindow.argtypes = []
    _USER32.GetForegroundWindow.restype = _wintypes.HWND
    _USER32.GetWindowThreadProcessId.argtypes = [_wintypes.HWND, ctypes.POINTER(_wintypes.DWORD)]
    _USER32.GetWindowThreadProcessId.restype = _wintypes.DWORD
    _USER32.GetWindowTextLengthW.argtypes = [_wintypes.HWND]
    _USER32.GetWindowTextLengthW.restype = ctypes.c_int
    _USER32.GetWindowTextW.argtypes = [_wintypes.HWND, _wintypes.LPWSTR, ctypes.c_int]
    _USER32.GetWindowTextW.restype = ctypes.c_int
    _USER32.SetForegroundWindow.argtypes = [_wintypes.HWND]
    _USER32.SetForegroundWindow.restype = _wintypes.BOOL
    _USER32.GetAncestor.argtypes = [_wintypes.HWND, _wintypes.UINT]
    _USER32.GetAncestor.restype = _wintypes.HWND
    _USER32.GetWindowLongW.argtypes = [_wintypes.HWND, ctypes.c_int]
    _USER32.GetWindowLongW.restype = _wintypes.LONG
    _USER32.SetWindowLongW.argtypes = [_wintypes.HWND, ctypes.c_int, _wintypes.LONG]
    _USER32.SetWindowLongW.restype = _wintypes.LONG
    _USER32.SetWindowPos.argtypes = [
        _wintypes.HWND, _wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, _wintypes.UINT,
    ]
    _USER32.SetWindowPos.restype = _wintypes.BOOL
_FG_CACHE = (None, 0.0, True)


def is_poe2_in_foreground():
    global _FG_CACHE
    if sys.platform != "win32":
        return _linux_is_poe2_in_foreground()
    if _USER32 is None:
        return True
    try:
        hwnd = _USER32.GetForegroundWindow()
        if not hwnd:
            return True
        now = time.monotonic()
        cached_hwnd, cached_at, cached_result = _FG_CACHE
        if hwnd == cached_hwnd and now - cached_at < 0.5:
            return cached_result

        process_id = _wintypes.DWORD()
        if not _USER32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id)):
            return True
        # A title query on our own window synchronously calls its UI thread.
        if process_id.value == os.getpid():
            result = False
        else:
            length = _USER32.GetWindowTextLengthW(hwnd)
            result = True
            if length:
                title = ctypes.create_unicode_buffer(length + 1)
                _USER32.GetWindowTextW(hwnd, title, len(title))
                result = "path of exile" in title.value.lower()
        _FG_CACHE = hwnd, now, result
        return result
    except Exception:
        return True


def _clamp_box(box, width, height):
    x0, y0, x1, y1 = box
    x0 = max(0, min(width - 1, int(x0)))
    y0 = max(0, min(height - 1, int(y0)))
    x1 = max(x0 + 1, min(width, int(x1)))
    y1 = max(y0 + 1, min(height, int(y1)))
    return (x0, y0, x1, y1)


def _watchdog_sample(frame, box, skill_boxes):
    if frame is None:
        return None
    if not skill_boxes:
        return (frame[::8, ::8, :3].tobytes(),)
    left, top, _, _ = box
    return tuple(frame[y0 - top:y1 - top:3, x0 - left:x1 - left:3, :3].tobytes()
                 for x0, y0, x1, y1 in skill_boxes.values())


def _watchdog_capture_changed(previous, probe):
    if previous is None:
        return True
    for old, new in zip(previous, probe):
        if len(old) != len(new):
            return True
        before = np.frombuffer(old, dtype=np.uint8).astype(np.int16)
        after = np.frombuffer(new, dtype=np.uint8)
        if np.count_nonzero(np.abs(before - after) >= 12) > len(old) * 0.015:
            return True
    return False


def _create_dxcam_for_monitor(monitor, monitor_index):
    if dxcam is None or sys.platform != "win32":
        return None
    target_w = int(monitor["width"])
    target_h = int(monitor["height"])
    preferred_out = max(0, int(monitor_index) - 1)
    candidates = [(0, preferred_out)]
    try:
        info = dxcam.output_info()
        for match in re.finditer(r"Device\[(\d+)\]\s+Output\[(\d+)\]:\s+Res:\((\d+),\s*(\d+)\)", info):
            dev_idx = int(match.group(1))
            out_idx = int(match.group(2))
            rw = int(match.group(3))
            rh = int(match.group(4))
            if rw == target_w and rh == target_h and (dev_idx, out_idx) not in candidates:
                candidates.append((dev_idx, out_idx))
    except Exception:
        pass

    for dev_idx, out_idx in candidates:
        cam = None
        try:
            # BGRA avoids dxcam's internal CPU cv2.cvtColor pass
            cam = dxcam.create(device_idx=dev_idx, output_idx=out_idx, output_color="BGRA")
            if cam is not None and int(cam.width) == target_w and int(cam.height) == target_h:
                return cam
            if cam is not None:
                del cam
        except Exception:
            if cam is not None:
                try:
                    del cam
                except Exception:
                    pass
    return None


def _box_contains(outer, inner):
    if outer is None or inner is None:
        return False
    return (
        inner[0] >= outer[0]
        and inner[1] >= outer[1]
        and inner[2] <= outer[2]
        and inner[3] <= outer[3]
    )


class _DxgiMultiRoiCapture:
    """GPU-side multi-ROI D3D11 CopySubresourceRegion packer over an existing DXcam camera.

    Copies only the requested HUD rectangles from the duplicated desktop VRAM texture into
    one persistent D3D11 staging texture, maps it once, and copies only those ROI rows into
    reusable double-buffered NumPy arrays — cutting VRAM->RAM traffic by ~70% on 1080p/4K
    with zero per-tick full-frame heap allocations.
    """

    def __init__(self, camera, monitor_width, monitor_height, *, box_cls=None, stage_factory=None):
        self._camera = camera
        self._mw = max(1, int(monitor_width))
        self._mh = max(1, int(monitor_height))
        self._box_cls = box_cls if box_cls is not None else _D3D11_BOX
        self._stage_factory = stage_factory if stage_factory is not None else _DXCAM_STAGE_SURFACE
        self._stage = None
        self._stage_dev_id = None
        self._cap_w = 0
        self._cap_h = 0
        self._bufs = {}  # (key, w, h) -> (buf0, buf1)
        self._buf_phase = 0
        self._failures = 0
        self._src_box = self._box_cls() if self._box_cls is not None else None
        if self._src_box is not None:
            self._src_box.front = 0
            self._src_box.back = 1
        self._supported = (
            camera is not None
            and self._box_cls is not None
            and self._stage_factory is not None
            and getattr(camera, "rotation_angle", 0) == 0
            and not getattr(camera, "is_capturing", False)
            and getattr(camera, "_duplicator", None) is not None
            and getattr(camera, "_device", None) is not None
            and getattr(camera, "_output", None) is not None
            and callable(getattr(camera, "_acquire_new_frame", None))
            and callable(getattr(camera, "_multithread_guard", None))
            and callable(getattr(camera, "_release_frame_if_early_release", None))
            and callable(getattr(camera, "_release_frame_if_late_release", None))
        )

    @property
    def enabled(self):
        return self._supported and self._failures < 3

    def _ensure_stage(self, req_w, req_h):
        dev = self._camera._device
        dev_id = id(getattr(dev, "device", dev))
        if self._stage is not None and self._stage_dev_id == dev_id and self._cap_w >= req_w and self._cap_h >= req_h:
            return self._stage
        self._release_stage()
        cap_w = min(self._mw, max(self._cap_w, req_w))
        # Pad initial height modestly so toggling upper_box / probe boxes avoids rebuilds.
        cap_h = min(self._mh, max(self._cap_h, req_h + 64))
        stage = self._stage_factory(output=self._camera._output, device=dev)
        if stage.width != cap_w or stage.height != cap_h:
            stage.release()
            stage.rebuild(output=self._camera._output, device=dev, dim=(cap_w, cap_h))
        self._stage = stage
        self._stage_dev_id = dev_id
        self._cap_w = stage.width
        self._cap_h = stage.height
        return stage

    def _release_stage(self):
        if self._stage is not None:
            try:
                self._stage.release()
            except Exception:
                pass
            self._stage = None
            self._stage_dev_id = None

    def release(self):
        self._release_stage()
        self._bufs.clear()
        self._camera = None
        self._supported = False

    def _get_dst(self, key, rw, rh):
        slot = (key, rw, rh)
        pair = self._bufs.get(slot)
        if pair is None:
            for existing in tuple(self._bufs):
                if existing[0] == key:
                    del self._bufs[existing]
            pair = (
                np.empty((rh, rw, 4), dtype=np.uint8),
                np.empty((rh, rw, 4), dtype=np.uint8),
            )
            self._bufs[slot] = pair
        return pair[self._buf_phase]

    def grab_rois(self, rois):
        """Acquire one DXGI frame and copy only ``rois`` (dict of key -> (x0, y0, x1, y1)).

        Returns ``(handled, frames_dict_or_none, present_info_or_none)``:
        - ``handled=False`` means multi-ROI could not handle this call; fall back to camera.grab().
        - ``handled=True, frames=None`` means DXGI had no new frame yet (timeout).
        - ``handled=True, frames={...}`` means all requested ROIs were read back cleanly.
        """
        if not self.enabled or not rois:
            return False, None, None
        cam = self._camera
        if getattr(cam, "rotation_angle", 0) != 0 or getattr(cam, "is_capturing", False):
            self._supported = False
            return False, None, None

        packed = []
        req_w = 0
        req_h = 0
        for key, box in rois.items():
            if box is None:
                continue
            x0, y0, x1, y1 = _clamp_box(box, self._mw, self._mh)
            rw, rh = x1 - x0, y1 - y0
            if rw <= 0 or rh <= 0:
                continue
            packed.append((key, x0, y0, x1, y1, req_h, rw, rh))
            if rw > req_w:
                req_w = rw
            req_h += rh
        if not packed or req_h > self._mh:
            return False, None, None

        try:
            if not cam._acquire_new_frame(wait_for_frame=True):
                return True, None, None
            dup = cam._duplicator
            tex = getattr(dup, "texture", None)
            if tex is None or (isinstance(tex, ctypes._Pointer) and not bool(tex)):
                cam._release_frame_if_early_release()
                cam._release_frame_if_late_release()
                return True, None, None

            acc = getattr(dup, "accumulated_frames", 0)
            ticks = getattr(dup, "latest_frame_ticks", 0)
            present_info = (
                (acc, ticks)
                if isinstance(acc, int) and not isinstance(acc, bool) and acc > 0
                and isinstance(ticks, int) and not isinstance(ticks, bool)
                else None
            )

            self._buf_phase ^= 1
            out = {}
            early_released = False
            try:
                with cam._multithread_guard():
                    stage = self._ensure_stage(req_w, req_h)
                    im_ctx = cam._device.im_context
                    src_box = self._src_box
                    perf_mod = sys.modules.get("va_perf_monitor")
                    track_gpu = perf_mod is not None and perf_mod.is_perf_tracking_active()
                    gpu_t0 = time.perf_counter() if track_gpu else 0.0
                    for _key, x0, y0, x1, y1, dst_y, _rw, _rh in packed:
                        src_box.left = x0
                        src_box.top = y0
                        src_box.right = x1
                        src_box.bottom = y1
                        im_ctx.CopySubresourceRegion(
                            stage.texture, 0, 0, dst_y, 0, tex, 0, ctypes.byref(src_box),
                        )
                    cam._release_frame_if_early_release()
                    early_released = True
                    rect = stage.map()
                    if track_gpu:
                        perf_mod.add_thread_gpu_ms((time.perf_counter() - gpu_t0) * 1000.0)
                    try:
                        pitch = int(rect.Pitch)
                        if pitch < req_w * 4:
                            raise RuntimeError(f"Unexpected DXGI staging pitch {pitch} < {req_w * 4}")
                        if isinstance(rect.pBits, np.ndarray):
                            mapped = rect.pBits[:req_h, :pitch]
                        else:
                            ptr = ctypes.cast(rect.pBits, ctypes.POINTER(ctypes.c_ubyte))
                            mapped = np.ctypeslib.as_array(ptr, shape=(req_h, pitch))
                        for key, _x0, _y0, _x1, _x1_unused, dst_y, rw, rh in packed:
                            dst = self._get_dst(key, rw, rh)
                            dst.reshape(rh, rw * 4)[:] = mapped[dst_y:dst_y + rh, :rw * 4]
                            out[key] = dst
                    finally:
                        stage.unmap()
            finally:
                if not early_released:
                    cam._release_frame_if_early_release()
                cam._release_frame_if_late_release()
            self._failures = 0
            return True, out, present_info
        except Exception:
            self._failures += 1
            self._release_stage()
            return False, None, None


def get_foreground_window():
    if sys.platform == "win32":
        if _USER32 is None:
            return None
        try:
            return _USER32.GetForegroundWindow() or None
        except Exception:
            return None
    return _linux_get_active_window()


def set_foreground_window(window_id):
    if not window_id:
        return False
    if sys.platform == "win32":
        if _USER32 is None:
            return False
        try:
            return bool(_USER32.SetForegroundWindow(window_id))
        except Exception:
            return False
    return _linux_focus_window(window_id)


def make_click_through(window, *, no_activate=False):
    if sys.platform != "win32":
        _linux_make_click_through(window)
        return
    try:
        window.update_idletasks()
        user32 = ctypes.windll.user32
        hwnd = user32.GetAncestor(window.winfo_id(), 2) or window.winfo_id()
        style = user32.GetWindowLongW(hwnd, -20)
        style |= 0x80000 | 0x20 | 0x80 | 0x8
        if no_activate:
            style |= 0x08000000  # WS_EX_NOACTIVATE
        user32.SetWindowLongW(hwnd, -20, style)
        user32.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010 | 0x0040)
    except Exception: pass

def scaled_box(box, sx, sy):
    x0, y0, x1, y1 = box
    return (int(round(x0 * sx)), int(round(y0 * sy)), int(round(x1 * sx)), int(round(y1 * sy)))
