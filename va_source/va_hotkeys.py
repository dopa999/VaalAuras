"""Listen for global hotkeys (Windows and Linux X11) and dispatch their actions on the Tk thread."""

import ctypes
import queue
import re
import select
import sys
import threading
from collections import Counter

if sys.platform == "win32":
    from ctypes import wintypes
else:
    wintypes = None

from va_linux import (
    CONTROL_MASK,
    GRAB_MODE_ASYNC,
    KEY_PRESS,
    LOCK_MASK,
    MOD1_MASK,
    MOD2_MASK,
    SHIFT_MASK,
    XEvent,
    focus_window as _linux_focus_window,
    load_x11,
    toplevel_window_id as _linux_toplevel_window_id,
)


DEFAULT_HOTKEYS = {
    "overlay": "Ctrl+1",
    "visibility": "Ctrl+2",
    "activate": "Ctrl+3",
    "calibration": "Ctrl+4",
    "unlock": "Ctrl+Alt+L",
    "cooldown_modifier": "Ctrl+Y",
}

HOTKEY_LABELS = {
    "overlay": "Start or stop live tracking",
    "visibility": "Toggle overlay visibility",
    "activate": "Show VaalAuras",
    "calibration": "Recalibration",
    "unlock": "Unlock layout mode",
    "cooldown_modifier": "Toggle skill cooldown modifier",
}

_MODIFIERS = ("Ctrl", "Shift", "Alt")
_WIN_MODIFIERS = {"Ctrl": 0x0002, "Shift": 0x0004, "Alt": 0x0001}
_WIN_MODIFIER_KEYS = {"Ctrl": 0x11, "Shift": 0x10, "Alt": 0x12}
_X11_MODIFIERS = {"Ctrl": CONTROL_MASK, "Shift": SHIFT_MASK, "Alt": MOD1_MASK}
_MOD_NOREPEAT = 0x4000
_WM_HOTKEY = 0x0312
_WM_QUIT = 0x0012
_X11_LOCK_MASKS = (0, LOCK_MASK, MOD2_MASK, LOCK_MASK | MOD2_MASK)
_KEY_NAME = re.compile(r"[a-zA-Z0-9_]+\Z")
_MODIFIER_KEY = re.compile(r"(?:Alt|Control|Shift|Meta|Super|Hyper)_[LR]\Z")
_NON_KEYS = {*_MODIFIERS, "Caps_Lock", "Num_Lock", "Scroll_Lock", "ISO_Level3_Shift", "Mode_switch", "NoSymbol"}

_WIN_KEYS = {
    **{key: ord(key) for key in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"},
    **{f"F{number}": 0x6F + number for number in range(1, 25)},
    **{f"KP_{number}": 0x60 + number for number in range(10)},
    "BackSpace": 0x08, "Tab": 0x09, "Return": 0x0D, "Pause": 0x13, "Escape": 0x1B,
    "space": 0x20, "Prior": 0x21, "Next": 0x22, "End": 0x23, "Home": 0x24,
    "Left": 0x25, "Up": 0x26, "Right": 0x27, "Down": 0x28, "Print": 0x2C,
    "Insert": 0x2D, "Delete": 0x2E, "Menu": 0x5D,
    "KP_Multiply": 0x6A, "KP_Add": 0x6B, "KP_Subtract": 0x6D, "KP_Decimal": 0x6E, "KP_Divide": 0x6F,
    "semicolon": 0xBA, "equal": 0xBB, "comma": 0xBC, "minus": 0xBD, "period": 0xBE,
    "slash": 0xBF, "grave": 0xC0, "bracketleft": 0xDB, "backslash": 0xDC,
    "bracketright": 0xDD, "apostrophe": 0xDE,
}
_WIN_NAMES = {code: name for name, code in _WIN_KEYS.items()}
_WIN_NON_KEYS = {*_WIN_MODIFIER_KEYS.values(), 0x14, 0x5B, 0x5C, 0x90, 0x91, *range(0xA0, 0xA6)}
_KEY_LABELS = {
    "space": "Space", "Prior": "Page Up", "Next": "Page Down", "Return": "Enter", "BackSpace": "Backspace",
    "semicolon": ";", "equal": "=", "comma": ",", "minus": "-", "period": ".", "slash": "/", "grave": "`",
    "bracketleft": "[", "backslash": "\\", "bracketright": "]", "apostrophe": "'",
}


def _parse_hotkey(binding):
    if not isinstance(binding, str):
        return None
    *modifiers, key = (part.strip() for part in binding.split("+"))
    if (len(modifiers) > 2 or len(set(modifiers)) != len(modifiers)
            or any(modifier not in _MODIFIERS for modifier in modifiers)):
        return None
    if not _KEY_NAME.fullmatch(key) or _MODIFIER_KEY.fullmatch(key) or key in _NON_KEYS:
        return None
    if len(key) == 1:
        key = key.upper()
    return tuple(modifier for modifier in _MODIFIERS if modifier in modifiers), key


def normalize_hotkeys(value):
    if not isinstance(value, dict):
        return DEFAULT_HOTKEYS.copy()
    bindings = DEFAULT_HOTKEYS.copy()
    adding_calibration = "calibration" not in value
    adding_cooldown_modifier = "cooldown_modifier" not in value
    if adding_calibration:
        bindings.pop("calibration")
    if adding_cooldown_modifier:
        bindings.pop("cooldown_modifier")
    for action, binding in value.items():
        parsed = _parse_hotkey(binding) if action in bindings else None
        if parsed is not None:
            modifiers, key = parsed
            chord = "+".join((*modifiers, key))
            if action == "visibility" and "test_overlay" in value and chord == "Ctrl+S":
                continue  # Move the previous default to Ctrl+2 when upgrading.
            bindings[action] = chord
    # Reject duplicate assignments while allowing users to swap two defaults.
    while len(set(bindings.values())) < len(bindings):
        counts = Counter(bindings.values())
        for action, key in bindings.items():
            if counts[key] > 1:
                bindings[action] = DEFAULT_HOTKEYS[action]
    if adding_calibration:
        # Keep older custom bindings if they already use Ctrl+4.
        chords = (f"Ctrl+{number}" for number in range(4, 9))
        bindings["calibration"] = next(chord for chord in chords if chord not in bindings.values())
    if adding_cooldown_modifier:
        chords = ("Ctrl+Y", "Ctrl+Shift+Y", "Ctrl+Alt+Y", "Alt+Y", "Shift+Alt+Y", "Shift+Y")
        bindings["cooldown_modifier"] = next(chord for chord in chords if chord not in bindings.values())
    return bindings


def hotkey_label(binding):
    modifiers, key = _parse_hotkey(binding)
    display_key = _KEY_LABELS.get(key, key.replace("KP_", "Numpad ").replace("_", " "))
    return " + ".join((*modifiers, display_key))


def _windows_key(key):
    if key in _WIN_KEYS:
        return _WIN_KEYS[key]
    if re.fullmatch(r"VK_[0-9A-F]{2}", key):
        code = int(key[3:], 16)
        if 0 < code < 0xFF and code not in _WIN_NON_KEYS:
            return code
    return 0


def windows_hotkey_pressed(binding):
    modifiers, key = _parse_hotkey(binding)
    code = _windows_key(key)
    if not code or not _user32.GetAsyncKeyState(code) & 0x8000:
        return False
    return all(bool(_user32.GetAsyncKeyState(vk) & 0x8000) == (modifier in modifiers)
               for modifier, vk in _WIN_MODIFIER_KEYS.items())


def hotkey_from_event(event):
    key = event.keysym
    if _MODIFIER_KEY.fullmatch(key) or key in _NON_KEYS:
        return None
    masks = {**_X11_MODIFIERS, "Alt": 0x20000} if sys.platform == "win32" else _X11_MODIFIERS
    modifiers = tuple(modifier for modifier in _MODIFIERS if event.state & masks[modifier])
    if sys.platform == "win32":
        code = event.keycode
        key = _WIN_NAMES.get(code, f"VK_{code:02X}")
        if not _windows_key(key):
            return None
    else:
        x11, _ = load_x11()
        display = x11.XOpenDisplay(None) if x11 is not None else None
        if display:
            try:
                keysym = x11.XKeycodeToKeysym(display, event.keycode, 0)
                name = x11.XKeysymToString(keysym)
                if name:
                    key = name.decode("ascii")
            finally:
                x11.XCloseDisplay(display)
    if len(key) == 1:
        key = key.upper()
    binding = "+".join((*modifiers, key))
    return binding if _parse_hotkey(binding) is not None else None

if sys.platform == "win32":
    _user32 = ctypes.windll.user32
    _user32.RegisterHotKey.argtypes = (wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT)
    _user32.UnregisterHotKey.argtypes = (wintypes.HWND, ctypes.c_int)
    _user32.PeekMessageW.argtypes = (
        ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT,
    )
    _user32.GetMessageW.argtypes = (ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT)
    _user32.PostThreadMessageW.argtypes = (wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


def _configured_actions(actions, bindings, unlock_action, visibility_action):
    # Keep the numbered actions usable by callers of the native listeners.
    names = {1: "overlay", 2: "visibility", 3: "activate", 4: "calibration"}
    callbacks = {names.get(number, number): action for number, action in actions.items()}
    if unlock_action is not None:
        callbacks["unlock"] = unlock_action
    if visibility_action is not None:
        callbacks["visibility"] = visibility_action
    return [(name, _parse_hotkey(bindings[name]), action) for name, action in callbacks.items()]


class WindowsHotkeys:
    def __init__(self, actions, *, bindings=DEFAULT_HOTKEYS, visibility_action=None):
        configured = _configured_actions(actions, bindings, None, visibility_action)
        self._pending = queue.SimpleQueue()
        self._ready = threading.Event()
        self.unavailable = tuple(name for name, _, _ in configured)
        self._thread = threading.Thread(target=self._listen, args=(configured,), name="Windows hotkeys", daemon=True)
        self._thread.start()
        self._ready.wait()

    def _listen(self, configured):
        message = wintypes.MSG()
        registered = {}
        try:
            # Give the listener its own message queue, separate from Tk's event loop.
            _user32.PeekMessageW(ctypes.byref(message), None, 0, 0, 0)
            unavailable = []
            for number, (name, (modifiers, key), action) in enumerate(configured, start=1):
                code = _windows_key(key)
                mask = sum(_WIN_MODIFIERS[modifier] for modifier in modifiers)
                if code and _user32.RegisterHotKey(None, number, mask | _MOD_NOREPEAT, code):
                    registered[number] = action
                else:
                    unavailable.append(name)
            self.unavailable = tuple(unavailable)
            self._ready.set()
            while registered and _user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
                if message.message == _WM_HOTKEY and message.wParam in registered:
                    self._pending.put(registered[message.wParam])
        finally:
            for number in registered:
                _user32.UnregisterHotKey(None, number)
            self._ready.set()

    def dispatch(self):
        while True:
            try:
                action = self._pending.get_nowait()
            except queue.Empty:
                return
            action()

    def close(self):
        if self._thread.is_alive() and _user32.PostThreadMessageW(self._thread.native_id, _WM_QUIT, 0, 0):
            self._thread.join()


class X11Hotkeys:
    """Global hotkey listener using a dedicated X11 display connection."""

    def __init__(self, actions, *, bindings=DEFAULT_HOTKEYS, unlock_action=None, visibility_action=None):
        configured = _configured_actions(actions, bindings, unlock_action, visibility_action)
        self._pending = queue.SimpleQueue()
        self._ready = threading.Event()
        self._stop = threading.Event()
        self.unavailable = tuple(name for name, _, _ in configured)
        self._thread = threading.Thread(
            target=self._listen,
            args=(configured,),
            name="X11 hotkeys",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait(timeout=2.0)

    def _listen(self, configured):
        x11, _xext = load_x11()
        if x11 is None:
            self._ready.set()
            return
        dpy = x11.XOpenDisplay(None)
        if not dpy:
            self._ready.set()
            return

        root = x11.XDefaultRootWindow(dpy)
        grab_failed = False

        @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
        def _err_handler(_display, _error_event):
            nonlocal grab_failed
            grab_failed = True
            return 0

        grabbed = []          # [(keycode, base_mod), ...]
        dispatch_map = {}     # {(keycode, base_mod): action}
        def try_grab(keysym, base_mod, action):
            nonlocal grab_failed
            keycode = int(x11.XKeysymToKeycode(dpy, keysym))
            if not keycode or (keycode, base_mod) in dispatch_map:
                return False
            grab_failed = False
            for lock_mod in _X11_LOCK_MASKS:
                x11.XGrabKey(dpy, keycode, base_mod | lock_mod, root, 0, GRAB_MODE_ASYNC, GRAB_MODE_ASYNC)
            x11.XSync(dpy, 0)
            if grab_failed:
                for lock_mod in _X11_LOCK_MASKS:
                    x11.XUngrabKey(dpy, keycode, base_mod | lock_mod, root)
                x11.XSync(dpy, 0)
                return False
            grabbed.append((keycode, base_mod))
            dispatch_map[(keycode, base_mod)] = action
            return True

        prev_handler = x11.XSetErrorHandler(ctypes.cast(_err_handler, ctypes.c_void_p))
        unavailable = []
        try:
            for name, (modifiers, key), action in configured:
                keysym = ord(key.lower()) if len(key) == 1 else x11.XStringToKeysym(key.encode("ascii"))
                mask = sum(_X11_MODIFIERS[modifier] for modifier in modifiers)
                if not keysym or not try_grab(keysym, mask, action):
                    unavailable.append(name)
        finally:
            x11.XSetErrorHandler(prev_handler)

        self.unavailable = tuple(unavailable)
        self._ready.set()

        fd = x11.XConnectionNumber(dpy)
        ev = XEvent()
        mask_filter = CONTROL_MASK | MOD1_MASK | SHIFT_MASK
        try:
            while not self._stop.is_set() and dispatch_map:
                try:
                    readable, _, _ = select.select([fd], [], [], 0.15)
                except (OSError, ValueError):
                    break
                if not readable:
                    continue
                while x11.XPending(dpy) > 0:
                    x11.XNextEvent(dpy, ctypes.byref(ev))
                    if ev.type == KEY_PRESS:
                        key = (int(ev.xkey.keycode), int(ev.xkey.state) & mask_filter)
                        action = dispatch_map.get(key)
                        if action is not None:
                            self._pending.put(action)
        finally:
            for keycode, base_mod in grabbed:
                for lock_mod in _X11_LOCK_MASKS:
                    try:
                        x11.XUngrabKey(dpy, keycode, base_mod | lock_mod, root)
                    except Exception:
                        pass
            try:
                x11.XCloseDisplay(dpy)
            except Exception:
                pass
            self._ready.set()

    def dispatch(self):
        while True:
            try:
                action = self._pending.get_nowait()
            except queue.Empty:
                return
            action()

    def close(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)


def create_global_hotkeys(actions, *, bindings=DEFAULT_HOTKEYS, unlock_action=None, visibility_action=None):
    """Create the platform-appropriate global hotkey listener, or None if unavailable."""
    if sys.platform == "win32":
        return WindowsHotkeys(actions, bindings=bindings, visibility_action=visibility_action)
    x11, _ = load_x11()
    if x11 is not None:
        return X11Hotkeys(actions, bindings=bindings, unlock_action=unlock_action, visibility_action=visibility_action)
    return None


def activate_main_window(window):
    if window.state() in ("iconic", "withdrawn"):
        window.deiconify()
        window.update_idletasks()
    if sys.platform == "win32":
        # The Tk client HWND sits inside the native top-level window.
        _user32.SetForegroundWindow(wintypes.HWND(int(window.wm_frame(), 16)))
        window.focus_set()
    else:
        window.lift()
        xid = _linux_toplevel_window_id(window)
        if xid:
            _linux_focus_window(xid)
        try:
            window.focus_force()
        except Exception:
            window.focus_set()
