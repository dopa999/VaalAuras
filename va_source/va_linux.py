"""Linux X11 / XWayland window management, shaped transparent click-through overlays, and focus helpers."""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
import threading
import time


SHAPE_BOUNDING = 0
SHAPE_INPUT = 2
SHAPE_SET = 0
SHAPE_UNSORTED = 0

PROP_MODE_REPLACE = 0
XA_ATOM = 4
XA_STRING = 31
XA_WINDOW = 33

CLIENT_MESSAGE = 33
KEY_PRESS = 2
SUBSTRUCTURE_REDIRECT_MASK = 1 << 20
SUBSTRUCTURE_NOTIFY_MASK = 1 << 19
GRAB_MODE_ASYNC = 1

SHIFT_MASK = 1          # Shift
LOCK_MASK = 1 << 1       # Caps Lock
CONTROL_MASK = 1 << 2    # Ctrl
MOD1_MASK = 1 << 3       # Alt
MOD2_MASK = 1 << 4       # Num Lock


class XRectangle(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_short),
        ("y", ctypes.c_short),
        ("width", ctypes.c_ushort),
        ("height", ctypes.c_ushort),
    ]


class XKeyEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("serial", ctypes.c_ulong),
        ("send_event", ctypes.c_int),
        ("display", ctypes.c_void_p),
        ("window", ctypes.c_ulong),
        ("root", ctypes.c_ulong),
        ("subwindow", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("x", ctypes.c_int),
        ("y", ctypes.c_int),
        ("x_root", ctypes.c_int),
        ("y_root", ctypes.c_int),
        ("state", ctypes.c_uint),
        ("keycode", ctypes.c_uint),
        ("same_screen", ctypes.c_int),
    ]


class _ClientMessageData(ctypes.Union):
    _fields_ = [
        ("b", ctypes.c_char * 20),
        ("s", ctypes.c_short * 10),
        ("l", ctypes.c_long * 5),
    ]


class XClientMessageEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("serial", ctypes.c_ulong),
        ("send_event", ctypes.c_int),
        ("display", ctypes.c_void_p),
        ("window", ctypes.c_ulong),
        ("message_type", ctypes.c_ulong),
        ("format", ctypes.c_int),
        ("data", _ClientMessageData),
    ]


class XEvent(ctypes.Union):
    _fields_ = [
        ("type", ctypes.c_int),
        ("xkey", XKeyEvent),
        ("xclient", XClientMessageEvent),
        ("pad", ctypes.c_long * 24),
    ]


_ERROR_HANDLER_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)

_LIB_LOCK = threading.Lock()
_LIB_LOADED = False
_X11 = None
_XEXT = None
_THREAD_LOCAL = threading.local()

_FG_CACHE_XID = None
_FG_CACHE_TIME = 0.0
_FG_CACHE_RESULT = True


def _configure_xlib(x11, xext):
    c_void_p = ctypes.c_void_p
    c_ulong = ctypes.c_ulong
    c_int = ctypes.c_int
    c_uint = ctypes.c_uint
    c_long = ctypes.c_long
    c_char_p = ctypes.c_char_p

    x11.XOpenDisplay.argtypes = (c_char_p,)
    x11.XOpenDisplay.restype = c_void_p
    x11.XCloseDisplay.argtypes = (c_void_p,)
    x11.XCloseDisplay.restype = c_int
    x11.XDefaultRootWindow.argtypes = (c_void_p,)
    x11.XDefaultRootWindow.restype = c_ulong
    x11.XInternAtom.argtypes = (c_void_p, c_char_p, c_int)
    x11.XInternAtom.restype = c_ulong
    x11.XGetWindowProperty.argtypes = (
        c_void_p, c_ulong, c_ulong, c_long, c_long, c_int, c_ulong,
        ctypes.POINTER(c_ulong), ctypes.POINTER(c_int),
        ctypes.POINTER(c_ulong), ctypes.POINTER(c_ulong),
        ctypes.POINTER(ctypes.c_void_p),
    )
    x11.XGetWindowProperty.restype = c_int
    x11.XChangeProperty.argtypes = (
        c_void_p, c_ulong, c_ulong, c_ulong, c_int, c_int, c_void_p, c_int,
    )
    x11.XChangeProperty.restype = c_int
    x11.XSendEvent.argtypes = (c_void_p, c_ulong, c_int, c_long, ctypes.POINTER(XEvent))
    x11.XSendEvent.restype = c_int
    x11.XRaiseWindow.argtypes = (c_void_p, c_ulong)
    x11.XRaiseWindow.restype = c_int
    x11.XFlush.argtypes = (c_void_p,)
    x11.XFlush.restype = c_int
    x11.XSync.argtypes = (c_void_p, c_int)
    x11.XSync.restype = c_int
    x11.XFree.argtypes = (c_void_p,)
    x11.XFree.restype = c_int
    x11.XConnectionNumber.argtypes = (c_void_p,)
    x11.XConnectionNumber.restype = c_int
    x11.XPending.argtypes = (c_void_p,)
    x11.XPending.restype = c_int
    x11.XNextEvent.argtypes = (c_void_p, ctypes.POINTER(XEvent))
    x11.XNextEvent.restype = c_int
    x11.XKeysymToKeycode.argtypes = (c_void_p, c_ulong)
    x11.XKeysymToKeycode.restype = ctypes.c_ubyte
    x11.XKeycodeToKeysym.argtypes = (c_void_p, ctypes.c_ubyte, ctypes.c_int)
    x11.XKeycodeToKeysym.restype = c_ulong
    x11.XKeysymToString.argtypes = (c_ulong,)
    x11.XKeysymToString.restype = ctypes.c_char_p
    x11.XStringToKeysym.argtypes = (ctypes.c_char_p,)
    x11.XStringToKeysym.restype = c_ulong
    x11.XGrabKey.argtypes = (c_void_p, c_int, c_uint, c_ulong, c_int, c_int, c_int)
    x11.XGrabKey.restype = c_int
    x11.XUngrabKey.argtypes = (c_void_p, c_int, c_uint, c_ulong)
    x11.XUngrabKey.restype = c_int
    x11.XSetErrorHandler.argtypes = (c_void_p,)
    x11.XSetErrorHandler.restype = c_void_p

    if xext is not None:
        xext.XShapeCombineRectangles.argtypes = (
            c_void_p, c_ulong, c_int, c_int, c_int,
            ctypes.POINTER(XRectangle), c_int, c_int, c_int,
        )
        xext.XShapeCombineRectangles.restype = None


def load_x11():
    """Return (libX11, libXext) on Linux/X11 sessions, or (None, None) otherwise."""
    global _LIB_LOADED, _X11, _XEXT
    if sys.platform == "win32":
        return None, None
    if _LIB_LOADED:
        return _X11, _XEXT
    with _LIB_LOCK:
        if _LIB_LOADED:
            return _X11, _XEXT
        _LIB_LOADED = True
        if not os.environ.get("DISPLAY"):
            return None, None
        try:
            x11_name = ctypes.util.find_library("X11") or "libX11.so.6"
            x11 = ctypes.CDLL(x11_name)
        except OSError:
            return None, None
        xext = None
        try:
            xext_name = ctypes.util.find_library("Xext") or "libXext.so.6"
            xext = ctypes.CDLL(xext_name)
        except OSError:
            xext = None
        try:
            _configure_xlib(x11, xext)
        except AttributeError:
            return None, None
        _X11, _XEXT = x11, xext
        return _X11, _XEXT


class _ThreadDisplayHandle:
    """Own a per-thread X11 Display* and close it automatically when the thread exits."""

    __slots__ = ("_x11", "dpy")

    def __init__(self, x11, dpy):
        self._x11 = x11
        self.dpy = dpy

    def __del__(self):
        dpy = self.dpy
        self.dpy = None
        if dpy:
            try:
                self._x11.XCloseDisplay(dpy)
            except Exception:
                pass


def _thread_display():
    """Return a thread-local X11 Display* so Tk and worker threads never share a connection."""
    x11, xext = load_x11()
    if x11 is None:
        return None, None, None
    handle = getattr(_THREAD_LOCAL, "display", None)
    if handle is None or not handle.dpy:
        dpy = x11.XOpenDisplay(None)
        if not dpy:
            return None, None, None
        handle = _ThreadDisplayHandle(x11, dpy)
        _THREAD_LOCAL.display = handle
    return x11, xext, handle.dpy


def _window_xids(window) -> tuple[int, ...]:
    """Return the Tk widget's X11 window IDs (outer frame + inner client window if distinct)."""
    ids = []
    try:
        frame_hex = window.wm_frame()
        if frame_hex:
            fid = int(frame_hex, 16)
            if fid:
                ids.append(fid)
    except Exception:
        pass
    try:
        wid = int(window.winfo_id())
        if wid and wid not in ids:
            ids.append(wid)
    except Exception:
        pass
    return tuple(ids)


def toplevel_window_id(window) -> int | None:
    ids = _window_xids(window)
    return ids[0] if ids else None


def configure_linux_overlay(window) -> bool:
    """Apply EWMH always-on-top / skip-taskbar hints and click-through input shape on X11."""
    x11, xext, dpy = _thread_display()
    if x11 is None:
        return False
    xids = _window_xids(window)
    if not xids:
        return False
    try:
        state_atom = x11.XInternAtom(dpy, b"_NET_WM_STATE", 0)
        states = (ctypes.c_ulong * 4)(
            x11.XInternAtom(dpy, b"_NET_WM_STATE_ABOVE", 0),
            x11.XInternAtom(dpy, b"_NET_WM_STATE_SKIP_TASKBAR", 0),
            x11.XInternAtom(dpy, b"_NET_WM_STATE_SKIP_PAGER", 0),
            x11.XInternAtom(dpy, b"_NET_WM_STATE_STICKY", 0),
        )
        for xid in xids:
            x11.XChangeProperty(dpy, xid, state_atom, XA_ATOM, 32, PROP_MODE_REPLACE, states, 4)
            if xext is not None:
                xext.XShapeCombineRectangles(
                    dpy, xid, SHAPE_INPUT, 0, 0, None, 0, SHAPE_SET, SHAPE_UNSORTED
                )
        x11.XFlush(dpy)
        return True
    except Exception:
        return False


def make_linux_click_through(window) -> bool:
    """Make an X11 window ignore all pointer input by setting an empty ShapeInput region."""
    x11, xext, dpy = _thread_display()
    if x11 is None or xext is None:
        return False
    xids = _window_xids(window)
    if not xids:
        return False
    try:
        for xid in xids:
            xext.XShapeCombineRectangles(
                dpy, xid, SHAPE_INPUT, 0, 0, None, 0, SHAPE_SET, SHAPE_UNSORTED
            )
        x11.XFlush(dpy)
        return True
    except Exception:
        return False


def set_linux_overlay_shape(window, rects) -> bool:
    """Cut an X11 overlay window to only the visible HUD rectangles so empty areas are transparent."""
    x11, xext, dpy = _thread_display()
    if x11 is None or xext is None:
        return False
    xids = _window_xids(window)
    if not xids:
        return False
    clean = []
    for x, y, w, h in rects:
        ix, iy, iw, ih = int(x), int(y), int(w), int(h)
        if iw <= 0 or ih <= 0:
            continue
        if ix < 0:
            iw += ix
            ix = 0
        if iy < 0:
            ih += iy
            iy = 0
        if iw > 0 and ih > 0:
            clean.append((ix, iy, min(32767, iw), min(32767, ih)))
    try:
        count = len(clean)
        arr = (XRectangle * count)(*(XRectangle(x, y, w, h) for x, y, w, h in clean)) if count else None
        for xid in xids:
            xext.XShapeCombineRectangles(
                dpy, xid, SHAPE_BOUNDING, 0, 0, arr, count, SHAPE_SET, SHAPE_UNSORTED
            )
            xext.XShapeCombineRectangles(
                dpy, xid, SHAPE_INPUT, 0, 0, None, 0, SHAPE_SET, SHAPE_UNSORTED
            )
        x11.XFlush(dpy)
        return True
    except Exception:
        return False


def get_active_window() -> int | None:
    """Return the X11 window ID of the currently focused window via _NET_ACTIVE_WINDOW."""
    x11, _xext, dpy = _thread_display()
    if x11 is None:
        return None
    try:
        root = x11.XDefaultRootWindow(dpy)
        atom = x11.XInternAtom(dpy, b"_NET_ACTIVE_WINDOW", 0)
        actual_type = ctypes.c_ulong()
        actual_format = ctypes.c_int()
        nitems = ctypes.c_ulong()
        bytes_after = ctypes.c_ulong()
        prop = ctypes.c_void_p()
        status = x11.XGetWindowProperty(
            dpy, root, atom, 0, 1, 0, XA_WINDOW,
            ctypes.byref(actual_type), ctypes.byref(actual_format),
            ctypes.byref(nitems), ctypes.byref(bytes_after),
            ctypes.byref(prop),
        )
        if status != 0 or not prop.value:
            return None
        try:
            if nitems.value < 1:
                return None
            xid = int(ctypes.cast(prop, ctypes.POINTER(ctypes.c_ulong)).contents.value)
            return xid or None
        finally:
            x11.XFree(prop)
    except Exception:
        return None


def get_window_title(xid: int) -> str:
    """Read _NET_WM_NAME (UTF-8) or WM_NAME from an X11 window ID."""
    if not xid:
        return ""
    x11, _xext, dpy = _thread_display()
    if x11 is None:
        return ""
    utf8_atom = x11.XInternAtom(dpy, b"UTF8_STRING", 0)
    for prop_name, req_type in ((b"_NET_WM_NAME", utf8_atom), (b"WM_NAME", XA_STRING)):
        try:
            atom = x11.XInternAtom(dpy, prop_name, 0)
            actual_type = ctypes.c_ulong()
            actual_format = ctypes.c_int()
            nitems = ctypes.c_ulong()
            bytes_after = ctypes.c_ulong()
            prop = ctypes.c_void_p()
            status = x11.XGetWindowProperty(
                dpy, xid, atom, 0, 256, 0, req_type,
                ctypes.byref(actual_type), ctypes.byref(actual_format),
                ctypes.byref(nitems), ctypes.byref(bytes_after),
                ctypes.byref(prop),
            )
            if status == 0 and prop.value:
                try:
                    if nitems.value > 0:
                        raw = ctypes.string_at(prop.value, int(nitems.value))
                        text = raw.decode("utf-8", errors="ignore").strip("\x00 ").strip()
                        if text:
                            return text
                finally:
                    x11.XFree(prop)
        except Exception:
            continue
    return ""


def is_poe2_in_foreground_linux() -> bool:
    """Check whether Path of Exile 2 is the active X11 window (fails open on Wayland/headless)."""
    global _FG_CACHE_XID, _FG_CACHE_TIME, _FG_CACHE_RESULT
    xid = get_active_window()
    if not xid:
        return True
    now = time.monotonic()
    if xid == _FG_CACHE_XID and (now - _FG_CACHE_TIME) < 0.5:
        return _FG_CACHE_RESULT
    title = get_window_title(xid)
    if not title:
        _FG_CACHE_XID = xid
        _FG_CACHE_TIME = now
        _FG_CACHE_RESULT = True
        return True
    result = "path of exile" in title.lower()
    _FG_CACHE_XID = xid
    _FG_CACHE_TIME = now
    _FG_CACHE_RESULT = result
    return result


def focus_window(xid: int) -> bool:
    """Activate and raise an X11 window via EWMH _NET_ACTIVE_WINDOW client message."""
    if not xid:
        return False
    x11, _xext, dpy = _thread_display()
    if x11 is None:
        return False
    try:
        root = x11.XDefaultRootWindow(dpy)
        atom = x11.XInternAtom(dpy, b"_NET_ACTIVE_WINDOW", 0)
        event = XEvent()
        event.xclient.type = CLIENT_MESSAGE
        event.xclient.send_event = 1
        event.xclient.display = dpy
        event.xclient.window = xid
        event.xclient.message_type = atom
        event.xclient.format = 32
        event.xclient.data.l[0] = 2  # pager / user-initiated activation
        event.xclient.data.l[1] = 0
        event.xclient.data.l[2] = 0
        x11.XSendEvent(dpy, root, 0, SUBSTRUCTURE_REDIRECT_MASK | SUBSTRUCTURE_NOTIFY_MASK, ctypes.byref(event))
        x11.XRaiseWindow(dpy, xid)
        x11.XFlush(dpy)
        return True
    except Exception:
        return False
