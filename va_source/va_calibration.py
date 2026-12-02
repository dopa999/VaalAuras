"""Manual calibration interface and debug captures."""

import ctypes
import gc
import sys
import tkinter as tk

import numpy as np
from PIL import Image

from va_capture_backend import _clamp_box, _open_mss, scaled_box
from va_config import (
    CD_BRIGHTNESS_CAP,
    DEFAULT_SKILL_REGIONS,
    REFERENCE_SIZE,
    SEARCH,
    SKILL_REGION_ROWS,
    app_theme_name,
)
from va_gpu_backend import DirectMLOcrBackend, resolve_detection_backend
from va_overlay import ImageTk
from va_perf_monitor import trim_process_working_set
from va_resources import _open_ocr_reader, detect_resource_rows
from va_skills import _resize_skill_row, _skill_artwork_roi, _skill_artwork_values, _skill_row_bounds
from va_theme import get_app_theme


class CalibrationControls:
    """Capture and edit native HUD detection zones."""

    def request_calibration(self):
        if self.stop_event is None or self.stop_event.is_set():
            self.start(calibration_only=True)
            return
        self._calibration_notice_until = 0.0
        self.status = "calibrating"
        self._hide_overlay()
        self.calibration_requested.set()
        self.detection_note.config(text="Return to Path of Exile 2 to set up the overlay.")

    def select_zones(self):
        busy = self.stop_event is not None and not self.stop_event.is_set()
        was_running = busy and not self._calibration_only
        if busy:
            self.stop()
        self.detection_note.config(text="Return to Path of Exile 2 to show the game screen.")
        self.root.iconify()
        self.root.after(900, lambda: self._show_zone_selector(was_running))

    def _show_zone_selector(self, was_running):
        try:
            with _open_mss() as capture:
                monitor = self._selected_monitor(capture)
                shot = capture.grab(monitor)
                screenshot = Image.frombytes("RGB", shot.size, shot.rgb)
        except Exception as error:
            self.root.deiconify()
            self.messages.put(("log", ("Couldn’t take a screenshot of the selected display.",
                                      f"Could not capture monitor: {error}")))
            if was_running: self.root.after(150, self.start)
            return

        if ImageTk is None:
            self.root.deiconify()
            self.messages.put(("log", ("Couldn’t open the screen preview.", "PIL ImageTk unavailable.")))
            if was_running: self.root.after(150, self.start)
            return

        self.root.deiconify()
        window = tk.Toplevel(self.root)
        window.overrideredirect(True)
        window.attributes("-topmost", True)
        window.geometry(f"{monitor['width']}x{monitor['height']}+{monitor['left']}+{monitor['top']}")
        canvas = tk.Canvas(window, width=monitor["width"], height=monitor["height"], highlightthickness=0, cursor="crosshair")
        canvas.pack(fill="both", expand=True)
        self.calibration_photo = ImageTk.PhotoImage(screenshot)
        canvas.create_image(0, 0, image=self.calibration_photo, anchor="nw")

        theme = get_app_theme(app_theme_name(getattr(self, "settings", None)))
        instruction = canvas.create_rectangle(12, 12, 548, 76, fill=theme.panel, outline=theme.accent)
        instruction_text = canvas.create_text(24, 22, anchor="nw", fill=theme.text, font=("Segoe UI", 11, "bold"), text="")

        phases = [
            ("left", "drag", "Life / Shield / Ward values", theme.accent, None),
            ("right", "drag", "Mana / Spirit / Rage / Darkness values", theme.blue, None),
            ("qertf", "group", "Q · E · R · T · F", theme.green, SKILL_REGION_ROWS[0]),
            ("mouse", "group", "LMB · MMB · RMB", theme.green, SKILL_REGION_ROWS[1]),
        ]

        sx_to_screen = monitor["width"] / REFERENCE_SIZE[0]
        sy_to_screen = monitor["height"] / REFERENCE_SIZE[1]
        sx_to_ref = REFERENCE_SIZE[0] / monitor["width"]
        sy_to_ref = REFERENCE_SIZE[1] / monitor["height"]

        state = {
            "start": None,
            "rect": None,
            "phase_idx": 0,
            "group_slots": None,
            "resize_slots": None,
            "drag_mode": None,
            "drag_offset": (0, 0),
            "drag_active": False,
            "drag_poll_job": None,
        }

        def clear_group_items():
            canvas.delete("group_ui")

        def move_group(left, top):
            boxes = state["group_slots"]
            x0, y0, x1, y1 = _skill_row_bounds(boxes)
            dx = max(0, min(monitor["width"] - (x1 - x0), left)) - x0
            dy = max(0, min(monitor["height"] - (y1 - y0), top)) - y0
            state["group_slots"] = [(x + dx, y + dy, right + dx, bottom + dy)
                                    for x, y, right, bottom in boxes]

        def adjust_spacing(step):
            boxes = state["group_slots"]
            if boxes is None or state["drag_active"]:
                return
            moved = [(x0 + i * step, y0, x1 + i * step, y1)
                     for i, (x0, y0, x1, y1) in enumerate(boxes)]
            if moved[-1][2] > monitor["width"] or any(a[2] > b[0] for a, b in zip(moved, moved[1:])):
                return
            state["group_slots"] = moved
            draw_group_box()

        def draw_group_box():
            clear_group_items()
            if state["phase_idx"] >= len(phases): return
            key, mode, title, color, sub_keys = phases[state["phase_idx"]]
            boxes = state["group_slots"]
            if mode != "group" or boxes is None:
                return

            gx0, gy0, gx1, gy1 = _skill_row_bounds(boxes)
            canvas.create_rectangle(gx0 - 4, gy0 - 4, gx1 + 4, gy1 + 4,
                                    outline=color, dash=(4, 3), tags="group_ui")

            for k_label, box in zip(sub_keys, boxes):
                ref_box = scaled_box(box, sx_to_ref, sy_to_ref)
                screen_box = _clamp_box(scaled_box(ref_box, sx_to_screen, sy_to_screen),
                                        monitor["width"], monitor["height"])
                sx0, sy0, sx1, sy1 = screen_box
                canvas.create_rectangle(*screen_box, outline=theme.accent_hi, tags="group_ui")
                canvas.create_rectangle(*_skill_artwork_roi(screen_box), outline=color, dash=(2, 2), tags="group_ui")
                cx, cy = (sx0 + sx1) / 2, (sy0 + sy1) / 2
                canvas.create_text(cx + 1, cy + 1, text=k_label, fill="#000000", font=("Segoe UI", 10, "bold"), tags="group_ui")
                canvas.create_text(cx, cy, text=k_label, fill="#ffffff", font=("Segoe UI", 10, "bold"), tags="group_ui")

            hs = 12
            canvas.create_rectangle(gx1 - hs, gy1 - hs, gx1 + 3, gy1 + 3, fill=theme.accent_hi, outline="#101016", width=1, tags="group_ui")

        def update_instruction():
            clear_group_items()
            if state["rect"] is not None:
                canvas.delete(state["rect"])
                state["rect"] = None

            if state["phase_idx"] >= len(phases):
                self._schedule_save()
                finish_selector(False)
                self.detection_note.config(text="Screen setup complete.")
                if was_running: self.root.after(150, self.start)
                return

            key, mode, title, color, sub_keys = phases[state["phase_idx"]]
            canvas.itemconfigure(instruction, outline=color)
            shortcuts = "←/→  Spacing   ·   Enter  Confirm   ·   " if mode == "group" else ""
            canvas.itemconfigure(instruction_text, text=f"{title}\n{shortcuts}Right-click  Skip   ·   Esc  Cancel")

            if mode == "group":
                canvas.config(cursor="fleur")
                regions = self.settings["skills"]["detect_regions"]
                boxes = [regions.get(key, DEFAULT_SKILL_REGIONS[key]) for key in sub_keys]
                state["group_slots"] = [(x0 * sx_to_screen, y0 * sy_to_screen, x1 * sx_to_screen, y1 * sy_to_screen)
                                        for x0, y0, x1, y1 in boxes]
                draw_group_box()
            else:
                canvas.config(cursor="crosshair")
                state["group_slots"] = None

        def stop_drag_tracking():
            state["drag_active"] = False
            job = state.get("drag_poll_job")
            state["drag_poll_job"] = None
            if job is not None:
                try:
                    window.after_cancel(job)
                except tk.TclError:
                    pass
            try:
                if canvas.grab_current() is canvas:
                    canvas.grab_release()
            except tk.TclError:
                pass

        def finish_selector(restart):
            stop_drag_tracking()
            try: window.destroy()
            except tk.TclError: pass
            self.calibration_photo = None
            self.root.deiconify()
            self.root.lift()
            if restart and was_running: self.root.after(150, self.start)

        def cancel(_event=None):
            finish_selector(True)

        def skip_phase(_event=None):
            if state["phase_idx"] < len(phases):
                state["phase_idx"] += 1
                update_instruction()

        def confirm_zone(event=None):
            if state["phase_idx"] >= len(phases): return
            key, mode, title, color, sub_keys = phases[state["phase_idx"]]
            if mode != "group" or state["group_slots"] is None:
                return

            regions = self.settings["skills"]["detect_regions"]
            for k_label, box in zip(sub_keys, state["group_slots"]):
                regions[k_label] = list(scaled_box(box, sx_to_ref, sy_to_ref))
            self._layout_version += 1
            state["drag_mode"] = None
            state["phase_idx"] += 1
            update_instruction()

        def start_drag_tracking():
            state["drag_active"] = True
            # A local Tk grab keeps release/motion events routed to the selector
            # even when the cursor briefly leaves the canvas/window.
            try:
                canvas.grab_set()
            except tk.TclError:
                pass
            if sys.platform == "win32":
                schedule_drag_poll()

        def schedule_drag_poll():
            if state["drag_active"] and state["drag_poll_job"] is None:
                try:
                    state["drag_poll_job"] = window.after(8, poll_drag_position)
                except tk.TclError:
                    state["drag_poll_job"] = None

        def poll_drag_position():
            state["drag_poll_job"] = None
            if not state["drag_active"]:
                return
            try:
                # Tk's B1-Motion notifications can occasionally be dropped on
                # Windows when another top-level briefly takes mouse capture.
                # Polling the actual cursor/button state keeps the drag alive.
                class _POINT(ctypes.Structure):
                    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

                point = _POINT()
                user32 = ctypes.windll.user32
                if not user32.GetCursorPos(ctypes.byref(point)):
                    schedule_drag_poll()
                    return
                local_x = point.x - canvas.winfo_rootx()
                local_y = point.y - canvas.winfo_rooty()
                button_down = bool(user32.GetAsyncKeyState(0x01) & 0x8000)
                if button_down:
                    move_to(local_x, local_y)
                else:
                    finish_drag_at(local_x, local_y)
            except (AttributeError, OSError, tk.TclError):
                # Fall back to normal Tk mouse events if global polling is not
                # available (for example, under a restricted desktop session).
                schedule_drag_poll()
                return
            schedule_drag_poll()

        def down(event):
            if state["phase_idx"] >= len(phases): return
            key, mode, title, color, sub_keys = phases[state["phase_idx"]]

            if mode == "group" and state["group_slots"] is not None:
                gx0, gy0, gx1, gy1 = _skill_row_bounds(state["group_slots"])
                if abs(event.x - gx1) <= 18 and abs(event.y - gy1) <= 18:
                    state["drag_mode"] = "resize"
                    state["resize_slots"] = tuple(state["group_slots"])
                    state["drag_offset"] = (gx1 - event.x, gy1 - event.y)
                elif gx0 <= event.x <= gx1 and gy0 <= event.y <= gy1:
                    state["drag_mode"] = "move"
                    state["drag_offset"] = (event.x - gx0, event.y - gy0)
                else:
                    w, h = gx1 - gx0, gy1 - gy0
                    move_group(event.x - w / 2, event.y - h / 2)
                    nx0, ny0, _, _ = _skill_row_bounds(state["group_slots"])
                    state["drag_mode"] = "move"
                    state["drag_offset"] = (event.x - nx0, event.y - ny0)
                    draw_group_box()
                start_drag_tracking()
                return

            state["start"] = (event.x, event.y)
            if state["rect"] is not None: canvas.delete(state["rect"])
            state["rect"] = canvas.create_rectangle(event.x, event.y, event.x, event.y, outline=theme.accent_hi, width=3, dash=(6, 3))
            start_drag_tracking()

        def move_to(x, y):
            if state["phase_idx"] >= len(phases): return
            key, mode, title, color, sub_keys = phases[state["phase_idx"]]

            if mode == "group" and state["group_slots"] is not None and state["drag_mode"]:
                ox, oy = state["drag_offset"]
                if state["drag_mode"] == "move":
                    move_group(x - ox, y - oy)
                else:
                    state["group_slots"] = _resize_skill_row(
                        state["resize_slots"], x + ox, y + oy, (monitor["width"], monitor["height"])
                    )
                draw_group_box()
                return

            if state["start"] and state["rect"] is not None:
                x0, y0 = state["start"]
                canvas.coords(state["rect"], x0, y0, x, y)

        def move(event):
            # Event-driven updates provide immediate feedback; the Windows
            # cursor poll is a second, loss-resistant source during active drags.
            if state["drag_active"]:
                move_to(event.x, event.y)

        def finish_drag_at(x, y):
            if not state["drag_active"]:
                return
            stop_drag_tracking()
            if state["phase_idx"] >= len(phases): return
            key, mode, title, color, sub_keys = phases[state["phase_idx"]]

            if mode == "group":
                move_to(x, y)
                state["drag_mode"] = None
                state["resize_slots"] = None
                return

            if not state["start"]: return
            x0, y0 = state["start"]
            x1, y1 = x, y
            cx0 = max(0, min(monitor["width"], x0))
            cx1 = max(0, min(monitor["width"], x1))
            cy0 = max(0, min(monitor["height"], y0))
            cy1 = max(0, min(monitor["height"], y1))
            left, right = sorted((cx0, cx1))
            top, bottom = sorted((cy0, cy1))
            state["start"] = None

            if right - left < 10 or bottom - top < 10:
                if state["rect"] is not None:
                    canvas.delete(state["rect"])
                    state["rect"] = None
                canvas.itemconfigure(instruction_text, text="Selection too small")
                return

            box = [int(round(left * sx_to_ref)), int(round(top * sy_to_ref)), int(round(right * sx_to_ref)), int(round(bottom * sy_to_ref))]
            self.settings["search_zones"][key] = box
            self.anchor_memory.invalidate_outside_zones(self.settings["search_zones"])
            self._layout_version += 1

            state["phase_idx"] += 1
            update_instruction()

        def up(event):
            finish_drag_at(event.x, event.y)

        canvas.bind("<ButtonPress-1>", down)
        canvas.bind("<B1-Motion>", move)
        canvas.bind("<Motion>", move)
        canvas.bind("<ButtonRelease-1>", up)
        window.bind("<Return>", confirm_zone)
        window.bind("<Left>", lambda _event: adjust_spacing(-1))
        window.bind("<Right>", lambda _event: adjust_spacing(1))
        canvas.bind("<ButtonPress-3>", skip_phase)
        window.bind("<Escape>", cancel)

        update_instruction()
        window.focus_force()

    def debug_dump_zones(self):
        self.detection_note.config(text="Checking what the overlay can read…")
        self.root.update()
        backend = resolve_detection_backend(self.settings)
        dml_backend = None
        print(f"Initializing EasyOCR for debug ({backend.active_system} · {backend.gpu_name})...")
        if backend.use_torch_gpu:
            try:
                import torch
                torch.cuda.set_device(backend.torch_device)
            except Exception:
                pass
            gpu_idx = backend.torch_gpu_index if backend.torch_gpu_index is not None else 0
            ocr = _open_ocr_reader(f"cuda:{gpu_idx}")
        elif backend.use_directml:
            ocr = _open_ocr_reader(False, quantize=False)
            dml_backend = DirectMLOcrBackend(ocr, dml_index=backend.dml_index or 0)
        else:
            ocr = _open_ocr_reader(False)
        try:
            with _open_mss() as capture:
                monitor = self._selected_monitor(capture)
                sx = monitor["width"] / REFERENCE_SIZE[0]
                sy = monitor["height"] / REFERENCE_SIZE[1]
                zones = self.settings.get("search_zones", SEARCH)
                for side in ("left", "right"):
                    box = _clamp_box(scaled_box(zones[side], sx, sy), monitor["width"], monitor["height"])
                    x0, y0, x1, y1 = box
                    shot = capture.grab({"left": monitor["left"] + x0, "top": monitor["top"] + y0, "width": max(1, x1 - x0), "height": max(1, y1 - y0)})
                    image = Image.frombytes("RGB", shot.size, shot.rgb)
                    print(f"\n--- DEBUG {side.upper()} ZONE ---")
                    rows = detect_resource_rows(ocr, image, side, anchor_memory=self.anchor_memory, zone_abs=box, scale=(sx, sy))
                    if not rows: print("    ERROR: no rows detected.")
                    for row in rows: print(f"    Found: {row['name']} | Pair: {row['pair']}")

                print("\n--- DEBUG SKILL REGIONS ---")
                regions = self.settings["skills"]["detect_regions"]
                for key, box in regions.items():
                    x0, y0, x1, y1 = _clamp_box(scaled_box(box, sx, sy), monitor["width"], monitor["height"])
                    w, h = max(1, x1 - x0), max(1, y1 - y0)
                    shot = capture.grab({"left": monitor["left"] + x0, "top": monitor["top"] + y0, "width": w, "height": h})
                    icon = np.frombuffer(shot.bgra, dtype=np.uint8).reshape(h, w, 4)
                    brightness = np.minimum(_skill_artwork_values(icon), CD_BRIGHTNESS_CAP).mean()
                    print(f"    {key}: brightness={brightness:.1f}")
        finally:
            if dml_backend is not None:
                dml_backend.release()
                dml_backend = None
            ocr = None
            gc.collect()
            if backend.use_torch_gpu:
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            trim_process_working_set()
        self.detection_note.config(text="Screen check complete.")
