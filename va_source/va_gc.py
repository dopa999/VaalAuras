"""Keep cyclic garbage collection on the thread that owns the app's Tcl interpreter."""

import atexit
import gc
import sys
import threading


# Retain the interpreter after destroying its window. Late workers may still
# release Tk references, and the final Tcl reference belongs to this process's UI thread.
_ui_interpreter = None


def create_ui_root():
    import tkinter as tk

    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("The VaalAuras UI must start on the main thread.")
    global _ui_interpreter
    gc.disable()
    root = tk.Tk()
    if _ui_interpreter is None:
        atexit.register(gc.collect)
    _ui_interpreter = root.tk
    return root


def can_collect_here():
    if threading.current_thread() is threading.main_thread():
        return True
    return _ui_interpreter is None and getattr(sys.modules.get("tkinter"), "_default_root", None) is None


def collect_ui_cycles(*, young_only=False):
    if _ui_interpreter is None or threading.current_thread() is not threading.main_thread():
        return
    count0, count1, count2 = gc.get_count()
    threshold0, threshold1, threshold2 = gc.get_threshold()
    if count0 <= threshold0:
        return
    if young_only:
        gc.collect(0)
    elif count2 > threshold2:
        gc.collect(2)
    elif count1 > threshold1:
        gc.collect(1)
    else:
        gc.collect(0)
