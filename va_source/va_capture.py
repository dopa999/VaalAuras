"""Background capture loop, OCR orchestration, and effect detection."""

import contextlib
import copy
import gc
import math
import os
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np

from va_capture_backend import (
    _box_contains,
    _clamp_box,
    _create_dxcam_for_monitor,
    _DxgiMultiRoiCapture,
    _open_mss,
    _watchdog_capture_changed,
    _watchdog_sample,
    is_poe2_in_foreground,
    scaled_box,
)
from va_charms import CHARM_SCAN_INTERVAL, CharmDetector, charm_capture_box
from va_flasks import FLASK_SCAN_INTERVAL, FlaskDetector, flask_capture_box
from va_incidents import ResourceOcrIncidents
from va_config import (
    DEFAULT_POLL_DELAY,
    DEFAULT_RESOURCE_ANCHORS,
    DEFAULT_SKILL_REGIONS,
    EFFECT_CAPTURE_PROBE_INTERVAL,
    EFFECT_CATALOGS,
    EFFECT_SCAN_INTERVAL,
    FOREGROUND_POLL_INTERVAL,
    effect_capture_enabled,
    exerted_counter_config,
    is_warcry_skill,
    REFERENCE_SIZE,
    RESOURCE_LABEL_CHECK_INTERVAL,
    RESOURCE_MAX_CONFIRM_WINDOW,
    RESOURCE_MAX_RECHECK_INTERVAL,
    SEARCH,
    SIDE_ORDER,
    SKILL_REGION_ROWS,
    STAT_NAMES,
)
from va_debuff_detection import BuffDetector, DebuffDetector
from va_debuff_tracking import fill_unread_debuff_badges
from va_game_screens import (
    GAME_SCREEN_POLL_INTERVAL, GameScreenDetector, gameplay_capture_box, panel_capture_box, pause_capture_box,
)
from va_gc import can_collect_here
from va_gpu_backend import DirectMLOcrBackend, configure_rocm_env, resolve_detection_backend
from va_perf_monitor import (
    exception_details,
    add_thread_gpu_ms,
    is_perf_tracking_active,
    monitor_refresh_hz,
    reset_thread_gpu_ms,
    take_thread_gpu_ms,
    trim_process_working_set,
)
from va_resources import (
    _calibrate_side_strips,
    _conflicting_resource_rows,
    _easyocr_resource_pair,
    _explicit_resource_pair,
    _open_ocr_reader,
    _parse_number_pair,
    _read_anchored_resource,
    _read_extrapolated_mana,
    _read_hud_labels,
    _read_labeled_resource,
    _read_native_resource_pair,
    _recognize_isolated_resources,
    _resource_glyph_ink,
    _resource_glyphs_match,
    _resource_scan_ink,
    _small_resource_max_change,
)
from va_sound_alerts import RESOURCE_SOUND_STATS
from va_skills import (
    _GLORY_SKILLS, _SkillGloryTracker, _SkillSwipeTracker, _auto_skill_regions,
    _has_skill_artwork_detail, _is_empty_skill_slot, _skill_artwork_roi, _skill_counts_in_frame, _skill_exerted_in_frame,
    _glory_became_full, _glory_ready_glow, _skill_glory_box, _skill_glory_dimmed,
    _skill_name_key, _skill_ready_brightness, detect_skill_keybinds,
)
from va_watchdog import ClientAreaLog, HudWatchdog, STALL_SECONDS


RESOURCE_CRAFT_INTERVAL = 0.30
_FOCUS_SETTLE_SECONDS = 0.50
_FOCUS_REFRESH_WINDOW = 0.20
_SKILL_CAL_MAX_ATTEMPTS = 8
_SKILL_ROSTER_INTERVAL = 8.0
_SKILL_ROSTER_RETRY = 0.25
_SKILL_ROSTER_ATTEMPTS = 4
_SKILL_ROSTER_FOCUS_SETTLE = 2.0
_SKILL_CAL_RETRY_DELAY = 0.14
_SKILL_CAL_CONFIRM_STABLE = 2
_SKILL_CAL_UNRESOLVED_STABLE = 4
_SKILL_CAL_MAX_DURATION = 2.4
_STARTUP_RES_MAX_ATTEMPTS = 6
_STARTUP_RES_RETRY_DELAY = 0.16
_STARTUP_RES_CONFIRM_STABLE = 2
_STARTUP_RES_MAX_DURATION = 2.0
_VRAM_IDLE_CLEANUP_MB = 32.0
_VRAM_CHECK_INTERVAL = 4.0
_MEM_TRIM_COOLDOWN = 6.0
_PERIODIC_GC_INTERVAL = 45.0


def _reclaim_cuda_idle_cache(torch_mod, device, *, force=False, min_idle_mb=_VRAM_IDLE_CLEANUP_MB):
    """Release idle PyTorch CUDA/ROCm caching-allocator blocks when forced or above min_idle_mb."""
    if torch_mod is None or device is None or getattr(device, "type", None) != "cuda":
        return False
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is None:
        return False
    try:
        if not force:
            reserved = cuda_mod.memory_reserved(device)
            allocated = cuda_mod.memory_allocated(device)
            if not (isinstance(reserved, (int, float)) and isinstance(allocated, (int, float))):
                return False
            if (reserved - allocated) < int(min_idle_mb * 1048576):
                return False
        cuda_mod.empty_cache()
        return True
    except Exception:
        return False


def __getattr__(name):
    if name == "torch":
        import torch as _torch
        globals()["torch"] = _torch
        return _torch
    if name == "_GpuFrameChecker":
        from va_gpu_capture import _GpuFrameChecker as _cls
        globals()["_GpuFrameChecker"] = _cls
        return _cls
    if name == "_GpuCrnnReader":
        from va_gpu_ocr import _GpuCrnnReader as _cls
        globals()["_GpuCrnnReader"] = _cls
        return _cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _mod_attr(name):
    val = globals().get(name)
    return __getattr__(name) if val is None else val


def _install_cuda_ocr_gpu_timer(ocr):
    """Time actual CUDA/ROCm EasyOCR invocations without charging surrounding CPU work to gpu_ms."""
    if ocr is None or getattr(ocr, "_vaalauras_gpu_timed", False):
        return ocr
    depth = [0]

    def _wrap(method_name):
        orig = getattr(ocr, method_name, None)
        if not callable(orig):
            return

        def _timed(*args, **kwargs):
            track = depth[0] == 0 and is_perf_tracking_active()
            depth[0] += 1
            t0 = time.perf_counter() if track else 0.0
            try:
                return orig(*args, **kwargs)
            finally:
                depth[0] -= 1
                if track:
                    add_thread_gpu_ms((time.perf_counter() - t0) * 1000.0)

        setattr(ocr, method_name, _timed)

    for method_name in ("readtext", "recognize", "detect"):
        _wrap(method_name)
    try:
        setattr(ocr, "_vaalauras_gpu_timed", True)
    except Exception:
        pass
    return ocr


def _skill_row_is_gray(frame, frame_box, skill_boxes):
    """Recognize the desaturated town skill row without counting empty slots."""
    offset_x, offset_y, _, _ = frame_box
    inspected = 0
    for x0, y0, x1, y1 in skill_boxes:
        crop = frame[y0 - offset_y:y1 - offset_y, x0 - offset_x:x1 - offset_x, :3]
        if not _has_skill_artwork_detail(crop):
            continue
        height, width = crop.shape[:2]
        inset_y, inset_x = round(height * 0.22), round(width * 0.22)
        artwork = crop[inset_y:height - inset_y, inset_x:width - inset_x]
        brightest = artwork.max(axis=2)
        spread = brightest - artwork.min(axis=2)
        if float((spread <= np.maximum(7, brightest * 0.07)).mean()) < 0.90:
            return False
        inspected += 1
    return inspected >= 3


class _SkillRosterScan:
    """Confirm skill names and empty slots on successive gameplay frames."""

    def __init__(self, now):
        self.next_scan = now + _SKILL_ROSTER_INTERVAL
        self.focus_ready_at = now
        self.request = None
        self.previous = {}
        self.attempts = 0

    def pause_for_focus(self, now):
        self.focus_ready_at = now + _SKILL_ROSTER_FOCUS_SETTLE
        self.next_scan = self.focus_ready_at
        self.previous, self.attempts = {}, 0

    def due(self, now, *, new_hud, request, cooldown_active=False):
        if new_hud or (request is not None and request is not self.request):
            self.next_scan = now + _SKILL_ROSTER_RETRY
            self.request, self.previous, self.attempts = request, {}, 0
        if cooldown_active and request is None:
            if self.attempts:
                self.previous, self.attempts = {}, 0
            return False
        return now >= max(self.next_scan, self.focus_ready_at)

    def observe(self, matches, now):
        stable = {key: name for key, name in matches.items()
                  if key in self.previous and _skill_name_key(name) == _skill_name_key(self.previous[key])}
        self.attempts += 1
        if (stable and len(stable) == len(matches) == len(self.previous)) or self.attempts >= _SKILL_ROSTER_ATTEMPTS:
            self.next_scan = now + _SKILL_ROSTER_INTERVAL
            self.previous, self.attempts = {}, 0
            return stable
        self.next_scan = now + _SKILL_ROSTER_RETRY
        self.previous = matches
        return None


class CaptureWorker:
    """Prepare capture regions and run the detection pipeline."""

    def _tracks_sound(self, group):
        return bool(self.settings["sound_alerts"].get(group))

    def _tracks_effects(self, group):
        return (self._tracks_sound(group) or effect_capture_enabled(self.settings, group)
                or (group == "debuffs" and effect_capture_enabled(self.settings, "buffs")))

    def _tracks_resource(self, name, visibility):
        return visibility.get(name, name != "spirit") or (
            name in RESOURCE_SOUND_STATS and self._tracks_sound(name)
        )

    def _compute_scan_layout(self, monitor):
        mw = int(monitor["width"])
        mh = int(monitor["height"])
        sx = mw / REFERENCE_SIZE[0]
        sy = mh / REFERENCE_SIZE[1]
        zones = self.settings.get("search_zones", SEARCH)
        abs_zones = {
            side: _clamp_box(scaled_box(zones[side], sx, sy), mw, mh)
            for side in ("left", "right")
        }

        skill_cfg = self.settings["skills"]
        cooldown_multiplier = getattr(self, "_skill_cooldown_multiplier", 1.0)
        defer_skill_ready_glow = cooldown_multiplier > 1.0
        skills_enabled = (bool(skill_cfg.get("enabled", True)) or self._tracks_sound("skills")
                          or self._tracks_sound("glory"))
        regions = skill_cfg.get("detect_regions", {})
        slots_meta = []
        skill_scan_regions = {}
        skill_tracking = []
        glory_references = {}
        glory_boxes = {}
        dim_references = {}
        catalog = getattr(self, "skill_catalog", None)
        if skills_enabled:
            sound_alerts = self.settings["sound_alerts"]
            sound_skills = sound_alerts.get("skills", {}).keys() | sound_alerts.get("glory", {}).keys()
            for slot in skill_cfg["slots"]:
                slot_id = slot["id"]
                slot_name = slot.get("name", "")
                if not slot.get("enabled", True) and _skill_name_key(slot_name) not in sound_skills:
                    continue
                detect_id = slot.get("detect_id") or slot.get("key", "")
                configured_cd = float(slot.get("cooldown", 0.0)) * cooldown_multiplier
                dynamic_cd = slot.get("dynamic_cd", False)
                if detect_id in regions:
                    sbox = _clamp_box(scaled_box(regions[detect_id], sx, sy), mw, mh)
                    if slot.get("enabled", True):
                        skill_scan_regions[detect_id] = regions[detect_id]
                    skill_tracking.append((slot_id, detect_id, _skill_name_key(slot_name), configured_cd, dynamic_cd))
                    slot_icon = slot.get("icon", "")
                    if _skill_name_key(slot_name) in _GLORY_SKILLS:
                        reference = _skill_ready_brightness(
                            catalog.icon_path(slot_name, slot_icon) if catalog is not None else None
                        )
                        glory_references[slot_id] = reference
                        glory_boxes[slot_id] = _skill_glory_box(sbox, mw, mh)
                    elif catalog is not None and (slot_name or slot_icon):
                        reference = _skill_ready_brightness(catalog.icon_path(slot_name, slot_icon))
                        if reference:
                            dim_references[slot_id] = reference
                else:
                    sbox = None
                slots_meta.append((slot_id, sbox, configured_cd, dynamic_cd))

        gray_skill_boxes = ()
        if not self.settings["show_overlay_in_hideouts"]:
            gray_skill_boxes = tuple(
                _clamp_box(scaled_box(regions[key], sx, sy), mw, mh)
                for key in SKILL_REGION_ROWS[0] if key in regions
            )
        all_boxes = [abs_zones["left"], abs_zones["right"], *gray_skill_boxes]
        all_boxes.extend(b for _, b, _, _ in slots_meta if b is not None)
        all_boxes.extend(glory_boxes.values())
        ux0 = min(b[0] for b in all_boxes)
        uy0 = min(b[1] for b in all_boxes)
        ux1 = max(b[2] for b in all_boxes)
        uy1 = max(b[3] for b in all_boxes)
        union_box = (ux0, uy0, ux1, uy1)

        rel_zones = {
            side: (b[0] - ux0, b[1] - uy0, b[2] - ux0, b[3] - uy0)
            for side, b in abs_zones.items()
        }

        active_slots = []
        inactive_slot_ids = []
        skill_boxes = {}
        for slot_id, sbox, configured_cd, dynamic_cd in slots_meta:
            if sbox is None:
                inactive_slot_ids.append(slot_id)
                continue
            left, top, right, bottom = _skill_artwork_roi(sbox)
            roi = (top - uy0, bottom - uy0, left - ux0, right - ux0)
            if (configured_cd > 0 or dynamic_cd) and slot_id not in glory_references:
                active_slots.append((slot_id, roi, configured_cd))
            skill_boxes[slot_id] = sbox

        sig = (
            int(self.settings.get("monitor", 1)),
            abs_zones["left"],
            abs_zones["right"],
            skills_enabled,
            defer_skill_ready_glow,
            tuple((sid, roi, cd) for sid, roi, cd in active_slots),
            tuple(skill_boxes.items()),
            tuple(inactive_slot_ids),
            tuple(skill_tracking),
            tuple((key, tuple(bounds)) for key, bounds in skill_scan_regions.items()),
            tuple(glory_references.items()),
            tuple(glory_boxes.items()),
            gray_skill_boxes,
        )
        return {
            "sig": sig,
            "union_box": union_box,
            "abs_zones": abs_zones,
            "rel_zones": rel_zones,
            "scale": (sx, sy),
            "active_slots": active_slots,
            "skills_enabled": skills_enabled,
            "defer_skill_ready_glow": defer_skill_ready_glow,
            "skill_boxes": skill_boxes,
            "skill_scan_regions": skill_scan_regions,
            "skill_tracking": tuple(skill_tracking),
            "warcry_cooldown_slots": frozenset(sid for sid, _, name, _, _ in skill_tracking if is_warcry_skill(name)),
            "dynamic_cooldown_slots": frozenset(sid for sid, _, _, _, dynamic in skill_tracking if dynamic),
            "glory_references": glory_references,
            "glory_boxes": glory_boxes,
            "gray_skill_boxes": gray_skill_boxes,
            "dim_references": dim_references,
            "inactive_slot_ids": inactive_slot_ids,
        }

    def _worker_loop(self, stop_event, *, calibration_only=False):
        perf_mon = getattr(self, "perf_monitor", None)
        incidents = getattr(self, "_incident_log", None)
        ocr_incidents = ResourceOcrIncidents() if incidents is not None and not calibration_only else None
        _torch = _mod_attr("torch")
        _crnn_cls = _mod_attr("_GpuCrnnReader")
        _checker_cls = _mod_attr("_GpuFrameChecker")
        dml_backend = None
        use_gpu = False
        use_rocm = False
        device = _torch.device("cpu")
        try:
            cv2.setNumThreads(1)
            try:
                _torch.set_num_threads(1)
                _torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
            backend = resolve_detection_backend(self.settings)
            use_gpu = backend.use_torch_gpu
            use_rocm = backend.use_rocm
            device = backend.torch_device
            if use_gpu:
                if use_rocm:
                    configure_rocm_env()
                try:
                    _torch.cuda.set_device(device)
                except Exception:
                    pass
                # OCR crop widths and batch sizes vary between frames.
                try:
                    _torch.backends.cudnn.benchmark = False
                    if not use_rocm:
                        _torch.backends.cuda.matmul.allow_tf32 = True
                        _torch.backends.cudnn.allow_tf32 = True
                except Exception:
                    pass

            if backend.fallback_reason:
                if incidents is not None:
                    incidents.record("ocr_backend_fallback", target=backend.requested_system,
                                     active_backend=backend.active_system)
                text = ("Using your processor to read the game screen." if backend.active_system == "CPU"
                        else "Using a different graphics option.")
                self.messages.put(("log", (text, backend.fallback_reason)))
            if perf_mon is not None:
                perf_mon.record_event("backend", "Resolved OCR backend", requested=backend.requested_system,
                                      resolved=backend.active_system, gpu=backend.gpu_name,
                                      torch_index=backend.torch_gpu_index, directml_index=backend.dml_index,
                                      fallback=backend.fallback_reason)
            if use_gpu:
                gpu_idx = backend.torch_gpu_index if backend.torch_gpu_index is not None else 0
                self.messages.put(("diagnostic", ("Starting the overlay…",
                                                  f"Loading EasyOCR ({backend.active_system} · {backend.gpu_name})...")))
                ocr = _install_cuda_ocr_gpu_timer(_open_ocr_reader(f"cuda:{gpu_idx}"))
            elif backend.use_directml:
                self.messages.put(("diagnostic", ("Starting the overlay…",
                                                  f"Loading EasyOCR (DirectML · {backend.gpu_name})...")))
                ocr = _open_ocr_reader(False, quantize=False)
                dml_backend = DirectMLOcrBackend(ocr, dml_index=backend.dml_index or 0)
                if dml_backend.enabled and incidents is not None:
                    def report_dml_failure(stage, exception):
                        incidents.record("ocr_backend_runtime_fallback", target=stage,
                                         failed_backend="DirectML", active_backend="CPU",
                                         exception=exception)

                    dml_backend.set_fallback_callback(report_dml_failure)
                if not dml_backend.enabled:
                    if incidents is not None:
                        incidents.record("ocr_backend_fallback", target="DirectML", active_backend="CPU")
                    if getattr(ocr, "detector", None) is None or getattr(ocr, "recognizer", None) is None:
                        ocr = _open_ocr_reader(False)
                    if dml_backend.error:
                        self.messages.put(("log", ("Using your processor to read the game screen.",
                                                   f"DirectML unavailable ({dml_backend.error}); using CPU.")))
            else:
                self.messages.put(("diagnostic", ("Starting the overlay…", "Loading EasyOCR (CPU)...")))
                ocr = _open_ocr_reader(False)
            gpu_crnn = _crnn_cls(ocr, device)
        except Exception as error:
            if incidents is not None:
                incidents.record("ocr_backend_failed", exception=type(error).__name__)
            if perf_mon is not None:
                perf_mon.record_event("error", "OCR initialization failed", **exception_details(*sys.exc_info()))
            if dml_backend is not None:
                dml_backend.release()
            self.messages.put(("status", "error"))
            self.messages.put(("log", ("Couldn’t start reading the game screen.", f"OCR initialization failed: {error}")))
            return

        dml_active = dml_backend is not None and dml_backend.enabled
        camera = None
        multi_roi = None
        checker = None
        cuda_stream = None
        prev_stream = None
        prev_gc_threshold = None
        effect_scans = {}
        charm_detector = None
        flask_detector = None
        game_screens = None
        cpu_frame = upper_frame = full_frame = init_frame = fallback = None
        try:
            with contextlib.ExitStack() as capture_stack:
                capture = capture_stack.enter_context(_open_mss())
                monitor = self._selected_monitor(capture)
                monitor_idx = int(self.settings.get("monitor", 1))
                camera = _create_dxcam_for_monitor(monitor, monitor_idx)
                multi_roi = (
                    _DxgiMultiRoiCapture(camera, monitor["width"], monitor["height"])
                    if camera is not None
                    else None
                )
                live_polling = False
                if multi_roi is not None and multi_roi.enabled:
                    backend_name = "DXcam ROI-GPU"
                else:
                    backend_name = "DXcam BGRA" if camera is not None else "mss fallback"
                if incidents is not None and camera is None and sys.platform == "win32":
                    incidents.record("capture_backend_fallback", target="DXcam", active_backend="MSS")
                engine_name = backend.active_system if use_gpu else ("DirectML" if dml_active else "CPU")
                if perf_mon is not None:
                    perf_mon.set_monitor_refresh_hz(monitor_refresh_hz(monitor))
                    perf_mon.set_active_backend(
                        engine_name,
                        cuda_index=(backend.torch_gpu_index if use_gpu else None),
                        dml_index=backend.dml_index,
                    )

                @contextlib.contextmanager
                def default_cuda_stream():
                    if use_gpu and cuda_stream is not None and prev_stream is not None:
                        try:
                            cuda_stream.synchronize()
                        except Exception:
                            pass
                        _torch.cuda.set_stream(prev_stream)
                        try:
                            with _torch.inference_mode(False):
                                yield
                        finally:
                            try:
                                prev_stream.synchronize()
                            except Exception:
                                pass
                            _torch.cuda.set_stream(cuda_stream)
                    elif use_gpu:
                        with _torch.inference_mode(False):
                            yield
                    else:
                        yield
                if gpu_crnn.enabled:
                    if getattr(gpu_crnn, "use_cuda_graphs", False):
                        ocr_mode = "CRNN-Graph"
                    elif getattr(gpu_crnn, "infer_dtype", None) == _torch.float16:
                        ocr_mode = "CRNN-FP16"
                    else:
                        ocr_mode = "CRNN-FP32"
                else:
                    ocr_mode = "EasyOCR"
                self.messages.put(("diagnostic", ("Looking for Path of Exile 2…",
                                                  f"Ready ({backend_name} · {engine_name} + {ocr_mode}). Scanning…")))

                layout = self._compute_scan_layout(monitor)
                if perf_mon is not None:
                    perf_mon.record_event("capture", "Capture initialized", capture_backend=backend_name,
                                          engine=engine_name, ocr_mode=ocr_mode, monitor_index=monitor_idx,
                                          monitor_box={k: monitor[k] for k in ("left", "top", "width", "height")},
                                          resource_zones=layout["abs_zones"])
                last_layout_ver = self._layout_version

                calibrated_strips = {}
                verified_number_rows = set()
                strip_corridors = []
                parse_fail_counts = {}
                last_strip_scan = {}
                last_native_ocr_retry = {}
                last_native_decode = -math.inf
                native_read_cache = {}
                native_slash_hints = {}
                accepted_strips = {}
                last_scanned_ink = {}
                pending_resource_reads = set()
                verified_maximums = {}
                swipe_trackers = {}
                glory_trackers = {}
                exerted_trackers = {}
                exerted_cache = {}
                skill_darkness = {}
                last_sent_skills = None
                last_sent_exerted = None
                checker_stats = ()
                active_grab_box = layout["union_box"]
                last_diagnostic = None
                last_diag_time = 0.0
                last_touch_time = 0.0
                last_recal_attempt = {"left": 0.0, "right": 0.0}
                ocr_tuning = self.settings.get("ocr_tuning", {})
                use_spatial_mem = bool(ocr_tuning.get("use_spatial_memory", True))
                chroma_reject = float(ocr_tuning.get("chroma_reject", 0.68))
                corridor_margin = float(ocr_tuning.get("corridor_margin", 0.52))
                halo_weight = float(ocr_tuning.get("halo_weight", 0.45))
                pause_box = pause_capture_box(monitor["width"], monitor["height"])
                panel_box = panel_capture_box(monitor["width"], monitor["height"])
                gameplay_box = gameplay_capture_box(monitor["width"], monitor["height"])
                game_screens = GameScreenDetector(ocr, monitor["height"])
                count_cache = {}
                last_screen_probe = -math.inf
                resume_pending = False
                focus_resume_pending = False
                focus_resume_at = None
                focus_refresh_until = -math.inf
                sound_resource_readings = {}
                resource_diagnostics = {}
                last_logged_layout = None
                skill_signals = {}
                hud_frames = no_new_frame = 0
                next_capture_report = time.monotonic() + 5.0

                def publish_resource_alerts():
                    for name, reading in sound_resource_readings.items():
                        if self._tracks_sound(name):
                            self.messages.put(("sound_resource", (stop_event, name, reading)))

                def rebuild_checker(seed_frame=None, *, reset_skills=False):
                    nonlocal checker, checker_stats, active_grab_box, strip_corridors, last_logged_layout
                    with _torch.inference_mode(False):
                        accepted_strips.clear()
                        last_scanned_ink.clear()
                        native_slash_hints.clear()
                        pending_resource_reads.clear()
                        verified_maximums.clear()
                        verified_number_rows.intersection_update(calibrated_strips)
                        baselines = {}
                        if checker is not None:
                            if not reset_skills:
                                baselines = {sid: level for (sid, _, _), level in
                                             zip(checker.active_slots, checker.baseline_vec.tolist())}
                            checker.release(cuda_stream)
                            checker = None

                        strip_boxes = [(n, calibrated_strips[n]) for n in STAT_NAMES if n in calibrated_strips]
                        ux0, uy0, _, _ = layout["union_box"]
                        sx_l, sy_l = layout["scale"]
                        if use_spatial_mem:
                            strip_corridors = [
                                self.anchor_memory.get_strip_corridor(n, box, (ux0, uy0), sx_l, sy_l)
                                for n, box in strip_boxes
                            ]
                        else:
                            strip_corridors = [None for _ in strip_boxes]

                        if strip_boxes:
                            roi_boxes = [box for _, box in strip_boxes] + [
                                (y0 - uy0, y1 - uy0, x0 - ux0, x1 - ux0)
                                for x0, y0, x1, y1 in (
                                    *layout["skill_boxes"].values(), *layout["glory_boxes"].values(),
                                    *layout["gray_skill_boxes"],
                                )
                            ]
                            rx0 = min(b[2] for b in roi_boxes)
                            ry0 = min(b[0] for b in roi_boxes)
                            rx1 = max(b[3] for b in roi_boxes)
                            ry1 = max(b[1] for b in roi_boxes)
                            active_grab_box = (ux0 + rx0, uy0 + ry0, ux0 + rx1, uy0 + ry1)
                            roi_offset = (rx0, ry0)
                        else:
                            active_grab_box = layout["union_box"]
                            roi_offset = (0, 0)

                        checker_device = _torch.device("cpu") if use_gpu else device
                        checker = _checker_cls(
                            checker_device, strip_boxes, layout["active_slots"], skill_darkness, baselines,
                            roi_offset=roi_offset, corridors=strip_corridors
                        )
                        checker_stats = tuple(self.stats[n] for n in checker.strip_names)
                        if seed_frame is not None and checker.n_strips > 0:
                            checker.seed_prev_strips_from_cpu_frame(seed_frame)
                        if cuda_stream is not None:
                            checker.build_graph(cuda_stream)
                        if reset_skills:
                            skill_signals.clear()
                        if perf_mon is not None:
                            layout_key = (layout["sig"], tuple(strip_boxes), tuple(skill_darkness))
                            if layout_key != last_logged_layout:
                                last_logged_layout = layout_key
                                perf_mon.record_event(
                                    "capture_layout", "HUD tracking layout",
                                    capture_box=active_grab_box, resource_zones=layout["abs_zones"],
                                    resource_strips=dict(strip_boxes), skill_boxes=layout["skill_boxes"],
                                    unmapped_slots=layout["inactive_slot_ids"], skills_enabled=layout["skills_enabled"],
                                    cooldown_slots=[sid for sid, _, _ in checker.active_slots],
                                    glory_slots=list(layout["glory_boxes"]), calibrated_skill_slots=list(skill_darkness),
                                )

                full_screen_box = (0, 0, int(monitor["width"]), int(monitor["height"]))

                def slice_frame_box(frame, src_box, dst_box):
                    sx0, sy0, sx1, sy1 = src_box
                    dx0, dy0, dx1, dy1 = dst_box
                    if frame is None or dx0 < sx0 or dy0 < sy0 or dx1 > sx1 or dy1 > sy1:
                        return None
                    return frame[dy0 - sy0:dy1 - sy0, dx0 - sx0:dx1 - sx0]

                def grab_union_cpu(region_box, allow_mss=False, *, use_camera=True):
                    ux0, uy0, ux1, uy1 = region_box
                    uw, uh = max(1, ux1 - ux0), max(1, uy1 - uy0)
                    if use_camera and camera is not None:
                        try:
                            frame = camera.grab(region=region_box)
                        except Exception:
                            frame = None
                        if frame is not None and frame.shape == (uh, uw, 4):
                            return frame
                        if not allow_mss:
                            return None
                    try:
                        shot = capture.grab({
                            "left": monitor["left"] + ux0,
                            "top": monitor["top"] + uy0,
                            "width": uw,
                            "height": uh,
                        })
                    except Exception:
                        if camera is None and not live_polling:
                            raise
                        return None
                    return np.asarray(shot)

                def grab_screen_region(box):
                    try:
                        # MSS leaves DXcam's next frame available for the HUD.
                        return grab_union_cpu(box, use_camera=False)
                    except Exception:
                        return None

                def probe_game_screens(*, full_frame=None, upper_frame=None, upper_box=None,
                                       lower_frame=None, lower_box=None, screen_crops=None):
                    nonlocal resume_pending, last_screen_probe
                    now = time.monotonic()
                    if now - last_screen_probe < GAME_SCREEN_POLL_INTERVAL:
                        return game_screens.blocked
                    last_screen_probe = now
                    panels = screen_crops.get("panel") if screen_crops else None
                    if panels is None:
                        panels = slice_frame_box(full_frame, full_screen_box, panel_box)
                    if panels is None and upper_frame is not None and upper_box is not None:
                        panels = slice_frame_box(upper_frame, upper_box, panel_box)
                    if panels is None and lower_frame is not None and lower_box is not None:
                        panels = slice_frame_box(lower_frame, lower_box, panel_box)
                    if panels is None:
                        panels = grab_screen_region(panel_box)
                    pause = screen_crops.get("pause") if screen_crops else None
                    if pause is None:
                        pause = slice_frame_box(full_frame, full_screen_box, pause_box)
                    if pause is None and upper_frame is not None and upper_box is not None:
                        pause = slice_frame_box(upper_frame, upper_box, pause_box)
                    if pause is None and lower_frame is not None and lower_box is not None:
                        pause = slice_frame_box(lower_frame, lower_box, pause_box)
                    if pause is None:
                        pause = grab_screen_region(pause_box)
                    hud = screen_crops.get("gameplay") if screen_crops else None
                    if hud is None:
                        hud = slice_frame_box(full_frame, full_screen_box, gameplay_box)
                    if hud is None and lower_frame is not None and lower_box is not None:
                        hud = slice_frame_box(lower_frame, lower_box, gameplay_box)
                    if hud is None:
                        hud = grab_screen_region(gameplay_box)
                    was_blocked = game_screens.blocked
                    with default_cuda_stream():
                        blocked = game_screens.observe(panels, pause, hud, time.monotonic())
                    if blocked and not was_blocked and ocr_incidents is not None:
                        ocr_incidents.reset(time.monotonic())
                    if perf_mon is not None and blocked != was_blocked:
                        perf_mon.record_event("capture", "Gameplay HUD probe changed", blocked=blocked,
                                              panel_crop=panels is not None, pause_crop=pause is not None,
                                              gameplay_crop=hud is not None)
                    if blocked and not resume_pending:
                        resume_pending = True
                        self.messages.put(("game_screen", (stop_event, True)))
                    return blocked

                def wait_for_next_hud(delay):
                    if time.monotonic() < focus_refresh_until:
                        delay = min(delay, FOREGROUND_POLL_INTERVAL)
                    deadline = time.monotonic() + delay
                    # Only probe mid-sleep when polling slowly; fast poll intervals already
                    # probe game screens from the next zero-copy DXcam frame without MSS BitBlts.
                    mid_probe_threshold = max(GAME_SCREEN_POLL_INTERVAL * 2.0, 0.20)
                    while delay > mid_probe_threshold:
                        if stop_event.wait(GAME_SCREEN_POLL_INTERVAL):
                            return
                        if not is_poe2_in_foreground() or probe_game_screens():
                            return
                        delay = max(0, deadline - time.monotonic())
                    stop_event.wait(delay)

                def wait_for_gameplay():
                    while not stop_event.is_set():
                        if is_poe2_in_foreground() and not probe_game_screens():
                            return True
                        stop_event.wait(GAME_SCREEN_POLL_INTERVAL)
                    return False

                def calibrate_skill_darkness(seed_frame=None):
                    nonlocal skill_darkness
                    boxes = layout["skill_boxes"]
                    skill_darkness = {}
                    swipe_trackers.clear()
                    glory_trackers.clear()
                    if not boxes:
                        return

                    warcry_slots = layout["warcry_cooldown_slots"]
                    key = (monitor["left"], monitor["top"], monitor["width"], monitor["height"],
                           tuple(sorted(boxes.items())), warcry_slots)
                    previous_key, previous = self._skill_calibration
                    if key != previous_key:
                        previous = {}

                    x0, y0, x1, y1 = zip(*boxes.values())
                    bounds = (min(x0), min(y0), max(x1), max(y1))
                    crops = {sid: [] for sid in boxes}

                    def sample(frame, origin):
                        if frame is None:
                            return
                        ox, oy = origin
                        for sid, (left, top, right, bottom) in boxes.items():
                            crops[sid].append(frame[top - oy:bottom - oy, left - ox:right - ox].copy())

                    if seed_frame is not None and not probe_game_screens():
                        sample(seed_frame, layout["union_box"][:2])
                    for attempt in range(1 if seed_frame is not None else 0, 3):
                        if (game_screens.blocked or stop_event.is_set() or (attempt and stop_event.wait(0.10))
                                or not is_poe2_in_foreground()):
                            break
                        frame = grab_union_cpu(bounds, allow_mss=True)
                        if probe_game_screens():
                            break
                        sample(frame, bounds[:2])
                    if stop_event.is_set():
                        return

                    for sid, (left, top, right, bottom) in boxes.items():
                        tracker = _SkillSwipeTracker(right - left, bottom - top, warcry=sid in warcry_slots)
                        profile = tracker.calibrate(crops[sid], previous.get(sid))
                        if profile is not None:
                            skill_darkness[sid] = profile
                        swipe_trackers[sid] = tracker
                    self._skill_calibration = (key, skill_darkness)

                def grab_hud_cpu(lower_box, upper_box, probe_capture, *, fresh=False, want_screen_probe=False):
                    if fresh:
                        # Desktop Duplication can lag the first presented HUD after a focus switch.
                        lower = grab_screen_region(lower_box)
                        if lower is not None or camera is None:
                            upper = grab_screen_region(upper_box) if upper_box is not None else None
                            return lower, upper, "MSS" if upper_box is not None else None, None, None, None
                    if camera is None:
                        lower = grab_union_cpu(lower_box, use_camera=False)
                        upper = grab_union_cpu(upper_box, use_camera=False) if upper_box is not None else None
                        return lower, upper, ("MSS" if upper_box is not None else None), None, None, None

                    # GPU-side multi-ROI D3D11 staging copy: transfers only HUD strips (~25% of screen)
                    # into one persistent staging texture instead of full 8.3 MB / 33 MB VRAM->RAM copies.
                    if multi_roi is not None and multi_roi.enabled:
                        rois = {"lower": lower_box}
                        if upper_box is not None:
                            rois["upper"] = upper_box
                        if want_screen_probe:
                            for pkey, pbox in (("panel", panel_box), ("pause", pause_box), ("gameplay", gameplay_box)):
                                if not (_box_contains(lower_box, pbox) or _box_contains(upper_box, pbox)):
                                    rois[pkey] = pbox
                        handled, roi_frames, present_info = multi_roi.grab_rois(rois)
                        if handled:
                            if roi_frames is not None:
                                lower = roi_frames.get("lower")
                                upper = roi_frames.get("upper") if upper_box is not None else None
                                return (
                                    lower,
                                    upper,
                                    ("DXcam" if upper_box is not None else None),
                                    None,
                                    present_info,
                                    roi_frames,
                                )
                            lower = grab_union_cpu(lower_box, use_camera=False) if probe_capture else None
                            upper = grab_union_cpu(upper_box, use_camera=False) if upper_box is not None else None
                            return lower, upper, ("MSS" if upper_box is not None else None), None, None, None

                    # Fallback: grab a single constant full-monitor DXcam frame so dxcam never reallocates
                    # its D3D11 staging surface between cycles.
                    frame = grab_union_cpu(full_screen_box, allow_mss=False, use_camera=True)
                    if frame is not None:
                        dup = getattr(camera, "_duplicator", None)
                        acc = getattr(dup, "accumulated_frames", 0) if dup is not None else 0
                        ticks = getattr(dup, "latest_frame_ticks", 0) if dup is not None else 0
                        present_info = (
                            (acc, ticks)
                            if isinstance(acc, int) and not isinstance(acc, bool) and acc > 0
                            and isinstance(ticks, int) and not isinstance(ticks, bool)
                            else None
                        )
                        lower = slice_frame_box(frame, full_screen_box, lower_box)
                        upper = slice_frame_box(frame, full_screen_box, upper_box) if upper_box is not None else None
                        return lower, upper, ("DXcam" if upper_box is not None else None), frame, present_info, None

                    lower = grab_union_cpu(lower_box, use_camera=False) if probe_capture else None
                    upper = grab_union_cpu(upper_box, use_camera=False) if upper_box is not None else None
                    return lower, upper, ("MSS" if upper_box is not None else None), None, None, None

                def auto_calibrate_skills():
                    width, height = monitor["width"], monitor["height"]
                    left, top = round(width * 0.52), round(height * 0.71)
                    sx_s, sy_s = width / REFERENCE_SIZE[0], height / REFERENCE_SIZE[1]
                    regions = {}
                    matches = {}
                    empty_confirm = {}
                    last_frame = None
                    no_progress = 0
                    started_at = time.monotonic()
                    identify = self.settings["skills"]["auto_identify"] and bool(self.skill_catalog.bundled)
                    for attempt in range(_SKILL_CAL_MAX_ATTEMPTS):
                        if stop_event.is_set() or not is_poe2_in_foreground():
                            break
                        # Prefer fresh MSS on attempt 0 to avoid stale Desktop Duplication frames
                        # immediately after alt-tabbing back from Start Overlay.
                        frame = grab_union_cpu(
                            (left, top, width, height), allow_mss=True, use_camera=(attempt > 0)
                        )
                        if not is_poe2_in_foreground():
                            return ""
                        if probe_game_screens():
                            break
                        if frame is not None:
                            last_frame = frame
                            fh, fw = frame.shape[:2]
                            prev_region_count = len(regions)
                            found = _auto_skill_regions(frame, (left, top), (width, height))
                            if (width, height) == REFERENCE_SIZE:
                                saved_regions = self.settings["skills"]["detect_regions"]
                                for key, box in found.items():
                                    default = DEFAULT_SKILL_REGIONS[key]
                                    # Keep the measured artwork box when the scan picks a nearby bevel.
                                    if (saved_regions.get(key) == default
                                            and all(abs(a - b) <= 10 for a, b in zip(box, default))):
                                        found[key] = default.copy()
                            new_matches = {}
                            if identify and found:
                                new_matches = self.skill_catalog.recognize_hud(
                                    frame, found, (left, top), (width, height), matches
                                )
                                matches.update(new_matches)
                            if len(found) > len(regions) or (len(found) == len(regions) and new_matches):
                                regions = found

                            unresolved_artwork = 0
                            unconfirmed_empty = 0
                            if identify and regions:
                                for key, bounds in regions.items():
                                    if key in matches:
                                        empty_confirm.pop(key, None)
                                        continue
                                    x0, y0, x1, y1 = scaled_box(bounds, sx_s, sy_s)
                                    cx0, cy0, cx1, cy1 = x0 - left, y0 - top, x1 - left, y1 - top
                                    valid = 0 <= cx0 < cx1 <= fw and 0 <= cy0 < cy1 <= fh
                                    if (key not in found or not valid
                                            or not _is_empty_skill_slot(frame[cy0:cy1, cx0:cx1, :3])):
                                        empty_confirm[key] = 0
                                        unresolved_artwork += 1
                                    else:
                                        empty_confirm[key] = empty_confirm.get(key, 0) + 1
                                        if empty_confirm[key] < _SKILL_CAL_CONFIRM_STABLE:
                                            unconfirmed_empty += 1

                            complete = len(regions) == len(DEFAULT_SKILL_REGIONS)
                            if complete and (not identify or len(matches) == len(regions)):
                                break
                            if complete and identify and unresolved_artwork == 0 and unconfirmed_empty == 0:
                                break

                            made_progress = (len(regions) > prev_region_count) or bool(new_matches)
                            no_progress = 0 if made_progress else (no_progress + 1)
                            if (no_progress >= _SKILL_CAL_CONFIRM_STABLE
                                    and (not regions or (not complete and attempt >= 2)
                                         or (complete and unresolved_artwork == 0))):
                                break
                            if complete and unresolved_artwork > 0 and no_progress >= _SKILL_CAL_UNRESOLVED_STABLE:
                                break
                            if attempt >= 1 and not calibration_only:
                                target = len(regions) or len(DEFAULT_SKILL_REGIONS)
                                self.messages.put(("diagnostic", (f"{len(matches)} skills found so far.",
                                                                  f"Verifying skills ({len(matches)}/{target})…")))
                        else:
                            no_progress += 1
                            if no_progress >= _SKILL_CAL_CONFIRM_STABLE and attempt >= 2:
                                break
                        if (time.monotonic() - started_at) >= _SKILL_CAL_MAX_DURATION:
                            break
                        if attempt < _SKILL_CAL_MAX_ATTEMPTS - 1 and stop_event.wait(_SKILL_CAL_RETRY_DELAY):
                            break
                    if stop_event.is_set():
                        return ""
                    if last_frame is None:
                        if perf_mon is not None:
                            perf_mon.record_event("skill_calibration", "No usable skill bar frame",
                                                  hud_blocked=game_screens.blocked)
                        return "Couldn’t read the skill bar. Kept the saved positions."
                    rechecked = False
                    if identify:
                        saved = {key: box for key, box in self.settings["skills"]["detect_regions"].items()
                                 if key not in regions}
                        if saved:
                            matches.update(self.skill_catalog.recognize_hud(
                                last_frame, saved, (left, top), (width, height), matches
                            ))
                        empty_regions = {key: regions[key] for key, count in empty_confirm.items()
                                         if count >= _SKILL_CAL_CONFIRM_STABLE and key not in matches}
                        if (empty_regions and not stop_event.wait(_SKILL_CAL_RETRY_DELAY)
                                and is_poe2_in_foreground()):
                            # Check confirmed blanks on a fresh frame before reporting them as empty.
                            frame = grab_union_cpu((left, top, width, height), allow_mss=True, use_camera=False)
                            if frame is not None and not probe_game_screens():
                                checked = self.skill_catalog.recognize_hud(
                                    frame, empty_regions, (left, top), (width, height), matches, include_empty=True,
                                )
                                matches.update({key: checked[key] for key in empty_regions if key in checked})
                                rechecked = True
                    if stop_event.is_set() or not is_poe2_in_foreground():
                        return ""
                    if matches and not game_screens.blocked:
                        self.messages.put(("skill_assignments", (stop_event, matches)))
                    keybind_regions = {**self.settings["skills"]["detect_regions"], **regions}
                    with default_cuda_stream():
                        detected_keys = detect_skill_keybinds(
                            last_frame, keybind_regions, (left, top), (width, height), ocr=ocr
                        )
                    if detected_keys:
                        self.messages.put(("skill_keybinds", (stop_event, detected_keys)))
                    if regions:
                        self.settings["skills"]["detect_regions"].update(regions)
                        self.messages.put(("schedule_save", None))
                        note = ("Found all 8 skill slots." if len(regions) == len(DEFAULT_SKILL_REGIONS)
                                else "Found the keyboard skill row. Kept the saved mouse skill positions.")
                    else:
                        note = "Couldn’t find the skill rows. Kept the saved positions."
                    if identify:
                        note += f" Identified {len(matches)} skills." if matches else " Couldn’t identify the skill names."
                    if perf_mon is not None:
                        perf_mon.record_event("skill_calibration", "Scanned skill bar", regions=regions,
                                              auto_identify=identify, matches=matches, startup_rechecked=rechecked)
                    return note

                hint_pitch_map = {"left": None, "right": None}
                last_missing_rescue = {"left": 0.0, "right": 0.0}
                missing_rescue_interval = {"left": 2.0, "right": 2.0}
                right_label_check_interval = RESOURCE_LABEL_CHECK_INTERVAL

                side_labels = {}
                missing_row_probes = {}
                last_right_label_check = -math.inf
                last_right_shift_probe = -math.inf
                last_verified_label_ink = None
                right_side_names = frozenset(SIDE_ORDER["right"])

                def read_right_labels(frame):
                    nonlocal last_right_label_check
                    left, top, right, bottom = layout["rel_zones"]["right"]
                    with default_cuda_stream():
                        result = _read_hud_labels(ocr, frame[top:bottom, left:right, 2::-1])
                    last_right_label_check = time.monotonic()
                    return result

                def missing_row_probe(frame, side):
                    left, top, right, bottom = layout["rel_zones"][side]
                    zone = frame[top:bottom, left:right, :3].copy()
                    # Blank the full horizontal band of every already-calibrated row (both its
                    # label and numeric digits) so steady labels like Mana/Spirit/Rage never look
                    # like uncalibrated rows and trigger periodic CRAFT recalibrations.
                    zh = zone.shape[0]
                    for name in SIDE_ORDER[side]:
                        if name in calibrated_strips:
                            y0, y1, _x0, _x1 = calibrated_strips[name]
                            by0 = max(0, y0 - top)
                            by1 = min(zh, y1 - top)
                            if by1 > by0:
                                zone[by0:by1, :] = 0
                    ink = _resource_glyph_ink(zone)
                    has_pair = (
                        np.count_nonzero(ink == 2) >= 12
                        and _read_native_resource_pair(zone, scale=layout["scale"][1])[0] is not None
                    )
                    return ink, (zone.min(axis=2) >= 145), has_pair

                def right_label_band_ink(frame):
                    """Extract bright glyph ink solely inside calibrated rows' label columns."""
                    left, top, right, bottom = layout["rel_zones"]["right"]
                    zone = frame[top:bottom, left:right, :3]
                    zh, zw = zone.shape[:2]
                    masked = np.zeros_like(zone)
                    for name in SIDE_ORDER["right"]:
                        if name in calibrated_strips:
                            y0, y1, x0, _x1 = calibrated_strips[name]
                            by0 = max(0, y0 - top)
                            by1 = min(zh, y1 - top)
                            bx1 = max(0, min(zw, x0 - left))
                            if by1 > by0 and bx1 > 0:
                                masked[by0:by1, :bx1] = zone[by0:by1, :bx1]
                    return _resource_glyph_ink(masked)

                def missing_row_ink(frame, side):
                    return missing_row_probe(frame, side)[0]

                def run_side_calibration(union_frame, side, keep_on_empty=False, force_reset=False,
                                         force_stats=None, hint_pitch=None, required_labels=(), labels=None):
                    nonlocal last_verified_label_ink
                    ux0, uy0, ux1, uy1 = layout["union_box"]
                    union_size = (max(1, ux1 - ux0), max(1, uy1 - uy0))
                    rx0, ry0, rx1, ry1 = layout["rel_zones"][side]
                    prev_max_map = {n: self.stats[n].max for n in SIDE_ORDER[side] if self.stats[n].max is not None}
                    vis_map = self.settings.get("bar_visibility", {})
                    visible_stats = {n for n in SIDE_ORDER[side] if self._tracks_resource(n, vis_map)}
                    use_prior = use_spatial_mem and not force_reset

                    bgr_np = union_frame[ry0:ry1, rx0:rx1, :3]
                    rgb_np = np.ascontiguousarray(bgr_np[:, :, ::-1])
                    zone = layout["abs_zones"][side]
                    if labels is None:
                        if side == "right":
                            labels = read_right_labels(union_frame)
                        else:
                            with default_cuda_stream():
                                labels = _read_hud_labels(ocr, rgb_np)
                    label_names = {label.name for label in labels}
                    wrong_rows = _conflicting_resource_rows(calibrated_strips, labels, ry0) if side == "right" else set()
                    if required_labels and label_names.isdisjoint(required_labels) and not wrong_rows:
                        probe_ink, probe_mid, has_pair = missing_row_probe(union_frame, side)
                        # Allow Mana recovery even when quest text obscures the "Mana" label if bright digits exist.
                        if not ("mana" in required_labels and (has_pair or np.count_nonzero(probe_ink == 2) >= 12)):
                            missing_row_probes[side] = (time.monotonic(), probe_ink, probe_mid)
                            return False
                    side_labels[side] = label_names
                    if wrong_rows:
                        for name in wrong_rows:
                            self.stats[name].reset()
                            if name in RESOURCE_SOUND_STATS:
                                sound_resource_readings[name] = (None, None)
                            self._bump_stats_version()
                            prev_max_map.pop(name, None)
                        if use_spatial_mem:
                            for name in SIDE_ORDER["right"]:
                                self.anchor_memory.anchors.pop(name, None)
                    if "darkness" not in label_names:
                        visible_stats.discard("darkness")
                    readings, strips, glyph_boxes, halo_scores = {}, {}, {}, {}
                    measured_pitch = hint_pitch
                    if gpu_crnn.enabled:
                        readings, strips, glyph_boxes, halo_scores, measured_pitch = gpu_crnn.calibrate_side_gpu(
                            bgr_np, side, layout["rel_zones"][side], union_size,
                            anchor_memory=(self.anchor_memory if use_prior else None),
                            abs_zone=layout["abs_zones"][side],
                            scale=layout["scale"],
                            prev_max_map=prev_max_map,
                            hint_pitch=hint_pitch,
                            chroma_reject=chroma_reject,
                            halo_weight=halo_weight,
                            use_anchor_prior=use_prior,
                            visible_stats=visible_stats, labels=labels,
                        )
                    column_right = max((box[2] - rx0 for box in glyph_boxes.values()), default=rx1 - rx0)
                    numbered_rows = set()
                    # A detected label and its number provide tighter bounds than the stroke projection.
                    for label in labels:
                        name = label.name
                        if name not in visible_stats:
                            continue
                        candidate = strips.get(name)
                        if candidate is not None and label.number_box is None:
                            continue
                        with default_cuda_stream():
                            pair, strip, glyphs = _read_labeled_resource(
                                ocr, bgr_np, label, labels, column_right, prev_max_map.get(name),
                                scale=layout["scale"][1],
                            )
                        if strip is not None:
                            top, bottom, left, right = strip
                            readings[name] = pair
                            strips[name] = (top + ry0, bottom + ry0, left + rx0, right + rx0)
                            x0, y0, x1, y1 = glyphs
                            glyph_boxes[name] = (x0 + rx0, y0 + ry0, x1 + rx0, y1 + ry0)
                            halo_scores.pop(name, None)
                            numbered_rows.add(name)
                    # CRAFT complements the fast GPU locator when it misses even one visible row.
                    # The old all-or-nothing fallback left partially detected sides permanently incomplete.
                    missing_visible = visible_stats.difference(strips.keys())
                    if missing_visible:
                        with default_cuda_stream():
                            craft_readings, craft_strips, craft_boxes, craft_halos = _calibrate_side_strips(
                                ocr, rgb_np, side, layout["rel_zones"][side], union_size,
                                anchor_memory=(self.anchor_memory if use_prior else None),
                                abs_zone=layout["abs_zones"][side],
                                scale=layout["scale"],
                                prev_max_map=prev_max_map,
                                chroma_reject=chroma_reject,
                                use_anchor_prior=use_prior, labels=labels,
                            )
                        for missing_name in missing_visible:
                            if missing_name in craft_strips:
                                strips[missing_name] = craft_strips[missing_name]
                                if missing_name in craft_readings:
                                    readings[missing_name] = craft_readings[missing_name]
                                if missing_name in craft_boxes:
                                    glyph_boxes[missing_name] = craft_boxes[missing_name]
                                if missing_name in craft_halos:
                                    halo_scores[missing_name] = craft_halos[missing_name]
                    if "mana" in visible_stats and "mana" not in numbered_rows:
                        if (keep_on_empty and "mana" in verified_number_rows
                                and not wrong_rows and not (force_stats and "mana" in force_stats)):
                            # Background text can hide the name during recalibration.
                            # Keep the verified number crop for the live reader.
                            strips.pop("mana", None)
                        else:
                            pair = strip = gbox = None
                            if use_prior:
                                anchor = self.anchor_memory.get_zone_anchor("mana", zone, *layout["scale"])
                                pair, strip = _read_anchored_resource(
                                    ocr, bgr_np, "mana", anchor, labels,
                                    scale=layout["scale"][1], prev_max=prev_max_map.get("mana"),
                                    gpu_reader=gpu_crnn,
                                )
                            if pair is None and side == "right":
                                pair, strip, gbox = _read_extrapolated_mana(
                                    ocr, bgr_np, strips, glyph_boxes, labels, (rx0, ry0),
                                    scale=layout["scale"][1], prev_max=prev_max_map.get("mana"),
                                    hint_pitch=measured_pitch, gpu_reader=gpu_crnn,
                                )
                            if pair is not None and strip is not None:
                                top, bottom, left, right = strip
                                strips["mana"] = (top + ry0, bottom + ry0, left + rx0, right + rx0)
                                readings["mana"] = pair
                                if gbox is not None:
                                    x0, y0, x1, y1 = gbox
                                    glyph_boxes["mana"] = (x0 + rx0, y0 + ry0, x1 + rx0, y1 + ry0)
                                else:
                                    glyph_boxes.pop("mana", None)
                                numbered_rows.add("mana")
                    if measured_pitch is not None:
                        hint_pitch_map[side] = measured_pitch
                    if "darkness" not in visible_stats:
                        strips.pop("darkness", None)
                    if side == "right":
                        for name in _conflicting_resource_rows(strips, labels, ry0):
                            strips.pop(name)
                            glyph_boxes.pop(name, None)
                            numbered_rows.discard(name)
                    for n in SIDE_ORDER[side]:
                        old_strip = calibrated_strips.get(n)
                        contradicted = n in wrong_rows
                        if not contradicted and old_strip is not None and n not in strips:
                            old_y = (old_strip[0] + old_strip[1]) / 2 - ry0
                            contradicted = any(label.name != n and abs(label.y - old_y) <= label.height / 2
                                               for label in labels)
                            if n == "darkness" and force_stats and n in force_stats:
                                contradicted = contradicted or n not in label_names
                            if contradicted:
                                self.stats[n].reset()
                                if n in RESOURCE_SOUND_STATS:
                                    sound_resource_readings[n] = (None, None)
                                self._bump_stats_version()
                        if not keep_on_empty or n in strips or contradicted:
                            calibrated_strips.pop(n, None)
                            verified_number_rows.discard(n)
                            parse_fail_counts.pop(n, None)
                            last_strip_scan.pop(n, None)
                            native_read_cache.pop(n, None)
                    calibrated_strips.update(strips)
                    verified_number_rows.update(numbered_rows)
                    now_cal = time.monotonic()
                    sx_l, sy_l = layout["scale"]
                    for n in strips:
                        last_strip_scan[n] = now_cal
                        pair = readings.get(n)
                        ok = self.stats[n].feed(pair, now_cal) if pair is not None else False
                        if ok and n in RESOURCE_SOUND_STATS:
                            sound_resource_readings[n] = pair
                        if use_spatial_mem and n in glyph_boxes:
                            old = self.anchor_memory.get_zone_anchor(n, zone, sx_l, sy_l)
                            moved = old and any(label.name == n and abs(label.y - old["yc"]) > label.height / 2
                                                for label in labels)
                            if old and n in numbered_rows:
                                x0, _, x1, _ = glyph_boxes[n]
                                overlap = min(x1 - rx0, old["x1"]) - max(x0 - rx0, old["x0"])
                                moved = moved or overlap < (x1 - x0) * 0.5
                            should_force = moved or force_reset or (force_stats is not None and n in force_stats)
                            self.anchor_memory.update_from_strip(
                                n, glyph_boxes[n], (ux0, uy0), sx_l, sy_l,
                                halo_score=halo_scores.get(n, 0.75), stable=ok, force=should_force
                            )
                    if use_spatial_mem and (readings or wrong_rows):
                        self.root.after(0, self._schedule_save)
                    if side == "right" and readings:
                        probe_ink, probe_mid, _ = missing_row_probe(union_frame, side)
                        missing_row_probes[side] = (now_cal, probe_ink, probe_mid)
                    else:
                        missing_row_probes.pop(side, None)
                    if side == "right":
                        calibrated_right = {n for n in SIDE_ORDER["right"] if n in calibrated_strips}
                        if calibrated_right and calibrated_right.issubset(label_names):
                            last_verified_label_ink = right_label_band_ink(union_frame)
                    if perf_mon is not None:
                        perf_mon.record_event("resource_calibration", "Scanned resource zone", side=side,
                                              labels=sorted(label_names), expected=sorted(visible_stats),
                                              rows=list(strips), readings=readings,
                                              conflicting_rows=sorted(wrong_rows), spatial_prior=use_prior)
                    return measured_pitch

                # Initial calibration must see the game HUD, including when launched from Settings.
                if not is_poe2_in_foreground():
                    self.messages.put(("diagnostic", "Return to Path of Exile 2 to set up the overlay."))
                # Left pitch informs right pitch for Mana 0/0 + Spirit + Rage stacks.
                skills_cfg = self.settings["skills"]
                needs_skill_identify = (
                    not calibration_only
                    and bool(skills_cfg.get("enabled", True))
                    and bool(skills_cfg.get("auto_identify", True))
                    and bool(getattr(getattr(self, "skill_catalog", None), "bundled", None))
                )
                while wait_for_gameplay():
                    if calibration_only or needs_skill_identify:
                        calibration_note = auto_calibrate_skills()
                        if game_screens.blocked or not is_poe2_in_foreground():
                            continue
                        needs_skill_identify = False
                        layout = self._compute_scan_layout(monitor)
                    init_frame = grab_union_cpu(layout["union_box"], allow_mss=True, use_camera=False)
                    if probe_game_screens():
                        continue
                    calibrate_skill_darkness(init_frame)
                    if not game_screens.blocked:
                        break
                if stop_event.is_set():
                    return
                if init_frame is not None:
                    left_pitch = run_side_calibration(init_frame, "left")
                    run_side_calibration(init_frame, "right", hint_pitch=left_pitch)
                    if not calibration_only:
                        # Bounded startup reinforcement: confirm all visible resource rows are
                        # captured and reading cleanly (or confirmed absent) before live polling.
                        res_started_at = time.monotonic()
                        res_no_progress = 0
                        vis_map = self.settings.get("bar_visibility", {})
                        cur_frame = init_frame
                        for res_attempt in range(1, _STARTUP_RES_MAX_ATTEMPTS):
                            if stop_event.is_set() or not is_poe2_in_foreground():
                                break
                            incomplete_sides = []
                            any_uncal_pair = False
                            for side in ("left", "right"):
                                working = [
                                    n for n in SIDE_ORDER[side]
                                    if n in calibrated_strips and self.stats[n].cur is not None
                                ]
                                labeled = [
                                    n for n in side_labels.get(side, ())
                                    if self._tracks_resource(n, vis_map)
                                    and (n not in calibrated_strips or self.stats[n].cur is None)
                                ]
                                missing_life = (
                                    side == "left"
                                    and self._tracks_resource("life", vis_map)
                                    and ("life" not in calibrated_strips or self.stats["life"].cur is None)
                                )
                                _, _, has_uncal_pair = missing_row_probe(cur_frame, side)
                                if has_uncal_pair:
                                    any_uncal_pair = True
                                if not working or missing_life or labeled or has_uncal_pair:
                                    incomplete_sides.append(side)
                            if not incomplete_sides:
                                break
                            if (res_no_progress >= _STARTUP_RES_CONFIRM_STABLE and not any_uncal_pair) or (
                                (time.monotonic() - res_started_at) >= _STARTUP_RES_MAX_DURATION
                            ):
                                break
                            self.messages.put(("diagnostic", "Checking life, mana, and other game values…"))
                            if stop_event.wait(_STARTUP_RES_RETRY_DELAY):
                                break
                            if not is_poe2_in_foreground() or probe_game_screens():
                                break
                            next_frame = grab_union_cpu(layout["union_box"], allow_mss=True, use_camera=False)
                            if next_frame is None:
                                res_no_progress += 1
                                continue
                            cur_frame = next_frame
                            init_frame = next_frame
                            prev_cal = set(calibrated_strips)
                            prev_working = {n for n in STAT_NAMES if self.stats[n].cur is not None}
                            for side in incomplete_sides:
                                other_pitch = hint_pitch_map.get("left" if side == "right" else "right")
                                run_side_calibration(
                                    cur_frame, side, keep_on_empty=True, hint_pitch=other_pitch
                                )
                            now_working = {n for n in STAT_NAMES if self.stats[n].cur is not None}
                            if set(calibrated_strips) != prev_cal or now_working != prev_working:
                                res_no_progress = 0
                            else:
                                res_no_progress += 1
                if calibration_only:
                    if skill_darkness:
                        calibration_note += f" Cooldown tracking is ready for {len(skill_darkness)} skills."
                    self.messages.put(("auto_calibration", (stop_event, calibration_note, True)))
                    return
                rebuild_checker(seed_frame=init_frame)

                def request_safe_gc(*, cuda_empty_cache=False, trim=True):
                    if can_collect_here():
                        gc.collect()
                    else:
                        self.messages.put(("gc_collect", (bool(cuda_empty_cache), bool(trim))))

                last_vram_check = time.monotonic()
                last_mem_trim = last_vram_check
                last_periodic_gc = last_vram_check

                def reclaim_memory(*, now_ts=None, force_vram=False, request_gc=False, trim=False, force_trim=False):
                    nonlocal last_vram_check, last_mem_trim, last_periodic_gc
                    ts = time.monotonic() if now_ts is None else now_ts
                    freed_vram = False
                    if use_gpu:
                        last_vram_check = ts
                        freed_vram = _reclaim_cuda_idle_cache(_torch, device, force=force_vram)
                    should_trim = trim and (force_trim or (ts - last_mem_trim) >= _MEM_TRIM_COOLDOWN)
                    if request_gc or should_trim:
                        if should_trim:
                            last_mem_trim = ts
                        if request_gc:
                            last_periodic_gc = ts
                        request_safe_gc(cuda_empty_cache=bool(use_gpu and (force_vram or freed_vram)), trim=should_trim)
                        if should_trim:
                            trim_process_working_set()
                    return freed_vram

                prev_gc_threshold = gc.get_threshold()
                # Reclaim cold startup DLL / .pth loader / cuDNN discovery pages and transient
                # CRAFT calibration VRAM blocks before live polling begins.
                reclaim_memory(force_vram=True, request_gc=True, trim=True, force_trim=True)
                gc.set_threshold(2000, 20, 10)
                dim_cache = {}
                post_effects_trimmed = False

                live_polling = True
                area_log = ClientAreaLog()
                now = time.monotonic()
                in_safe_area = area_log.in_safe_area(now)
                load_revision = area_log.load_revision
                character_menu_revision = area_log.character_menu_revision
                skill_roster = _SkillRosterScan(now)
                roster_art_cache = {}
                last_skill_rescan = None
                catalog_obj = getattr(self, "skill_catalog", None)
                if catalog_obj is not None and hasattr(catalog_obj, "set_device"):
                    catalog_obj.set_device(device if use_gpu else None)
                last_gray_probe = -math.inf
                gray_candidate = gray_skill_bar = False
                refresh_until = now + 2.0
                watchdog = HudWatchdog(now)
                self.messages.put(("safe_area", (stop_event, in_safe_area)))
                self.messages.put(("status", "running"))
                publish_resource_alerts()
                all_stats_tuple = tuple(self.stats[n] for n in STAT_NAMES)
                cached_poll_delay = float(self.settings.get("poll_delay", DEFAULT_POLL_DELAY))
                strip_refresh_interval = 0.50
                last_capture_check = time.monotonic()
                monitor_width, monitor_height = monitor["width"], monitor["height"]
                effect_scans = {}
                for group, detector_type in (("debuffs", DebuffDetector), ("buffs", BuffDetector)):
                    x, y, w, h = detector_type.capture_box(monitor_width, monitor_height)
                    effect_scans[group] = SimpleNamespace(
                        detector_type=detector_type, box=(x, y, x + w, y + h),
                        detector=None, failed=False, visible=False, prefer_mss=False,
                        mss_wins=0, last_scan=-math.inf, last_probe=-math.inf,
                    )
                charm_box = _clamp_box(charm_capture_box(monitor_height), monitor_width, monitor_height)
                charm_detector = CharmDetector(ocr)
                charm_views = ()
                last_charm_scan = -math.inf
                flask_box = _clamp_box(flask_capture_box(monitor_height), monitor_width, monitor_height)
                flask_detector = FlaskDetector()
                flask_views = ()
                last_flask_scan = -math.inf

                def publish_effect_scans(active_scans, upper_frame, upper_source, upper_box,
                                         fallback_groups, fallback, now):
                    if active_scans:
                        def effect_crop(frame, box):
                            if frame is None:
                                return None
                            x0, y0, x1, y1 = box
                            left, top = upper_box[:2]
                            return frame[y0 - top:y1 - top, x0 - left:x1 - left]

                        for group, scan in active_scans.items():
                            scan.last_scan = now
                            frame = effect_crop(upper_frame, scan.box)
                            source = upper_source
                            with default_cuda_stream():
                                observations = scan.detector.detect(frame, monitor_width, monitor_height)
                            if group in fallback_groups:
                                scan.last_probe = now
                                backup = effect_crop(fallback, scan.box)
                                if backup is not None and frame is not None and np.array_equal(backup, frame):
                                    alternate = observations
                                else:
                                    with default_cuda_stream():
                                        alternate = scan.detector.detect(backup, monitor_width, monitor_height)
                                empty = frame is None or not frame[:, :, :3].any()
                                if empty or len(alternate) > len(observations):
                                    scan.mss_wins = scan.mss_wins + 1 if not empty else 2
                                else:
                                    scan.mss_wins = 0
                                scan.prefer_mss = scan.mss_wins >= 2
                                if scan.prefer_mss or (backup is not None and empty):
                                    observations, frame, source = alternate, backup, "MSS"
                                else:
                                    observations = fill_unread_debuff_badges(observations, alternate)
                            else:
                                scan.prefer_mss = source == "MSS" and bool(observations)
                            if frame is None:
                                message = f"{source} did not return a {group[:-1]} capture."
                                observations = None
                            else:
                                names = ", ".join(observation.name for observation in observations)
                                message = f"{source} ? {names or f'No {group} recognized'}"
                            self.messages.put((group, (stop_event, now, observations, message, None)))
                            scan.visible = True

                def reconcile_right_stack_shift(candidates, frame, frame_box, now):
                    """Verify right-side HUD labels before accepting a right-side maximum change."""
                    nonlocal last_verified_label_ink, last_right_shift_probe
                    if not any(
                        name in right_side_names and pair is not None and prev_max is not None and pair[1] != prev_max
                        for name, pair, prev_max, _ in candidates
                    ):
                        return None
                    cal_frame = (frame if frame_box == layout["union_box"]
                                 else grab_union_cpu(layout["union_box"], allow_mss=True, use_camera=False))
                    if cal_frame is None:
                        return None
                    label_ink = right_label_band_ink(cal_frame)
                    if (last_verified_label_ink is not None
                            and label_ink.shape == last_verified_label_ink.shape
                            and _resource_glyphs_match(label_ink, last_verified_label_ink)):
                        return None
                    if now - last_right_shift_probe < 0.20:
                        return None
                    right_labels = read_right_labels(cal_frame)
                    if _conflicting_resource_rows(calibrated_strips, right_labels, layout["rel_zones"]["right"][1]):
                        last_verified_label_ink = None
                        last_right_shift_probe = -math.inf
                        last_recal_attempt["right"] = now
                        last_missing_rescue["right"] = now
                        missing_rescue_interval["right"] = 2.0
                        run_side_calibration(
                            cal_frame, "right",
                            keep_on_empty=True,
                            force_reset=False,
                            hint_pitch=hint_pitch_map.get("left"),
                            labels=right_labels,
                        )
                        return cal_frame
                    last_right_shift_probe = now
                    calibrated_right = {n for n in SIDE_ORDER["right"] if n in calibrated_strips}
                    if calibrated_right and calibrated_right.issubset(lbl.name for lbl in right_labels):
                        last_verified_label_ink = label_ink
                    return None

                def publish_resource_readings(readings, confirmed_changes, scan_images, now):
                    accepted = 0
                    for name, final_pair, prev_max, corroborated in readings:
                        pending_resource_reads.discard(name)
                        if final_pair is not None and self.stats[name].feed(
                            final_pair, now, corroborated=corroborated,
                            confirmed_maximum=name in confirmed_changes,
                        ):
                            outcome = "accepted"
                            if name in RESOURCE_SOUND_STATS:
                                sound_resource_readings[name] = final_pair
                            accepted += 1
                            parse_fail_counts[name] = 0
                            crop, ink = scan_images[name]
                            accepted_strips[name] = (crop.copy(), ink, now)
                            if use_spatial_mem and (prev_max is None or final_pair[1] == prev_max):
                                self.anchor_memory.confirm_stable(name)
                        elif final_pair is not None:
                            outcome = "pending_confirmation"
                            # A pending change has readable digits. Let the next
                            # frame confirm it at the normal polling rate.
                            parse_fail_counts[name] = 0
                            pending_resource_reads.add(name)
                            self.stats[name].touch(now)
                        else:
                            outcome = "no_valid_pair"
                            parse_fail_counts[name] = parse_fail_counts.get(name, 0) + 1
                            self.stats[name].touch(now)
                        if perf_mon is not None:
                            diag = resource_diagnostics.setdefault(name, {})
                            diag[outcome] = diag.get(outcome, 0) + 1
                            diag["last_candidate"] = final_pair
                            diag["corroborated"] = corroborated
                            diag["maximum_confirmed"] = name in confirmed_changes
                    return accepted

                with _torch.inference_mode():
                    while not stop_event.is_set():
                        started = time.monotonic()
                        if perf_mon is not None and started >= next_capture_report:
                            next_capture_report = started + 5.0
                            if ocr_incidents is not None:
                                for name, (failed, total) in ocr_incidents.observe(started, resource_diagnostics).items():
                                    incidents.record("resource_ocr_failed", target=name, failed_reads=failed,
                                                     total_reads=total, active_backend=engine_name,
                                                     capture_backend=backend_name)
                            if hud_frames or no_new_frame or resource_diagnostics:
                                perf_mon.record_event(
                                    "hud_sample", "Capture and resource OCR since last sample",
                                    capture_backend=backend_name, ocr_mode=ocr_mode,
                                    frames=hud_frames, no_new_frame=no_new_frame,
                                    calibrated=list(calibrated_strips), parse_fail_streaks=dict(parse_fail_counts),
                                    pending=sorted(pending_resource_reads), outcomes=resource_diagnostics.copy(),
                                    values={name: (stat.cur, stat.max) for name, stat in self.stats.items()},
                                    last_accepted_age_s={name: round(started - record[2], 2)
                                                         for name, record in accepted_strips.items()},
                                )
                                resource_diagnostics.clear()
                                hud_frames = no_new_frame = 0
                        track_perf = perf_mon is not None and perf_mon.enabled
                        if track_perf:
                            cycle_t0 = time.perf_counter()
                            reset_thread_gpu_ms()
                        sound_resource_readings.clear()

                        if not is_poe2_in_foreground():
                            focus_resume_at = None
                            if not focus_resume_pending:
                                focus_resume_pending = True
                                skill_roster.pause_for_focus(started)
                                if ocr_incidents is not None:
                                    ocr_incidents.reset(started)
                                if perf_mon is not None:
                                    perf_mon.reset_live_fps()
                                last_screen_probe = -math.inf
                                last_sent_skills = None
                                # Keep the overlay hidden until a fresh gameplay frame is accepted.
                                if not resume_pending:
                                    self.messages.put(("game_screen", (stop_event, True)))
                                for group, scan in effect_scans.items():
                                    if scan.visible:
                                        self.messages.put((group, (stop_event, started, (), None, None)))
                                        scan.visible = False
                                if charm_views:
                                    charm_detector.clear()
                                    charm_views = ()
                                    self.messages.put(("charms", (stop_event, charm_views)))
                                if flask_views:
                                    flask_detector.clear()
                                    flask_views = ()
                                    self.messages.put(("flasks", (stop_event, flask_views)))
                                last_diagnostic = "Overlay paused. Return to Path of Exile 2 to resume."
                                self.messages.put(("diagnostic", last_diagnostic))
                                reclaim_memory(now_ts=started, force_vram=False, request_gc=False, trim=False)
                            stop_event.wait(FOREGROUND_POLL_INTERVAL)
                            continue

                        if focus_resume_pending:
                            if focus_resume_at is None:
                                focus_resume_at = started + _FOCUS_SETTLE_SECONDS
                            if started < focus_resume_at:
                                stop_event.wait(min(FOREGROUND_POLL_INTERVAL, focus_resume_at - started))
                                continue

                        if game_screens.blocked and probe_game_screens():
                            watchdog.reset(started)
                            stop_event.wait(GAME_SCREEN_POLL_INTERVAL)
                            continue

                        fresh_hud = focus_resume_pending or started < focus_refresh_until
                        current_area = area_log.in_safe_area(started)
                        area_loaded = load_revision != area_log.load_revision or (
                            in_safe_area is True and current_area is False
                        )
                        load_revision = area_log.load_revision
                        character_relogged = character_menu_revision != area_log.character_menu_revision
                        if character_relogged:
                            if perf_mon is not None:
                                perf_mon.record_event("area", "Character session changed")
                            character_menu_revision = area_log.character_menu_revision
                            dim_cache.clear()
                            count_cache.clear()
                            roster_art_cache.clear()
                            exerted_trackers.clear()
                            exerted_cache.clear()
                            native_read_cache.clear()
                            if gpu_crnn is not None and hasattr(gpu_crnn, "_corridor_cache"):
                                gpu_crnn._corridor_cache.clear()
                            self.messages.put(("character_relogged", stop_event))
                            reclaim_memory(now_ts=started, force_vram=True, request_gc=True, trim=True, force_trim=True)
                        if area_loaded:
                            if ocr_incidents is not None:
                                ocr_incidents.reset(started)
                            if perf_mon is not None:
                                perf_mon.record_event("area", "Refreshing HUD after area load", safe_area=current_area)
                            self.messages.put(("sound_reset", stop_event))
                            refresh_until = started + 2.0
                            watchdog.reset(started)
                            last_native_ocr_retry.clear()
                            accepted_strips.clear()
                            last_scanned_ink.clear()
                            native_slash_hints.clear()
                            pending_resource_reads.clear()
                            verified_maximums.clear()
                            missing_row_probes.clear()
                            last_strip_scan.clear()
                            missing_rescue_interval["left"] = 2.0
                            missing_rescue_interval["right"] = 2.0
                            right_label_check_interval = RESOURCE_LABEL_CHECK_INTERVAL
                        if current_area is not in_safe_area:
                            in_safe_area = current_area
                            self.messages.put(("safe_area", (stop_event, in_safe_area)))

                        skill_tracking_changed = False
                        if self._layout_version != last_layout_ver:
                            last_layout_ver = self._layout_version
                            cached_poll_delay = float(self.settings.get("poll_delay", DEFAULT_POLL_DELAY))
                            new_layout = self._compute_scan_layout(monitor)
                            layout["dim_references"] = new_layout["dim_references"]
                            if new_layout["sig"] != layout["sig"]:
                                skill_tracking_changed = (
                                    new_layout["skill_boxes"] != layout["skill_boxes"]
                                    or new_layout["skill_tracking"] != layout["skill_tracking"]
                                )
                                zones_unchanged = (
                                    new_layout["abs_zones"] == layout["abs_zones"]
                                    and new_layout["scale"] == layout["scale"]
                                )
                                old_ux0, old_uy0, _, _ = layout["union_box"]
                                new_ux0, new_uy0, new_ux1, new_uy1 = new_layout["union_box"]
                                layout = new_layout
                                watchdog.reset(started)
                                if zones_unchanged and calibrated_strips:
                                    dx, dy = old_ux0 - new_ux0, old_uy0 - new_uy0
                                    if dx or dy:
                                        max_w = max(1, new_ux1 - new_ux0)
                                        max_h = max(1, new_uy1 - new_uy0)
                                        calibrated_strips = {
                                            n: (
                                                max(0, min(max_h - 1, sy0 + dy)),
                                                max(1, min(max_h, sy1 + dy)),
                                                max(0, min(max_w - 1, sx0 + dx)),
                                                max(1, min(max_w, sx1 + dx)),
                                            )
                                            for n, (sy0, sy1, sx0, sx1) in calibrated_strips.items()
                                        }
                                else:
                                    calibrated_strips.clear()
                                    parse_fail_counts.clear()
                                    last_strip_scan.clear()
                                    native_read_cache.clear()
                                if skill_tracking_changed:
                                    swipe_trackers.clear()
                                    glory_trackers.clear()
                                    exerted_trackers.clear()
                                    exerted_cache.clear()
                                    dim_cache.clear()
                                    count_cache.clear()
                                    calibrate_skill_darkness()
                                    self.messages.put(("skill_exerted", (stop_event, {})))
                                    last_sent_exerted = None
                                else:
                                    glory_trackers.clear()
                                self.messages.put(("skills", ({}, {}, {})))
                                last_sent_skills = None
                                rebuild_checker(reset_skills=skill_tracking_changed)
                                if skill_tracking_changed:
                                    reclaim_memory(now_ts=started, force_vram=True, request_gc=True, trim=True)
                                if track_perf:
                                    cycle_t0 = time.perf_counter()
                                    reset_thread_gpu_ms()

                        force_recal = self.calibration_requested.is_set()
                        if force_recal:
                            if ocr_incidents is not None:
                                ocr_incidents.reset(started)
                            self.messages.put(("sound_reset", stop_event))
                            self.calibration_requested.clear()
                            calibration_note = auto_calibrate_skills()
                            if game_screens.blocked or not is_poe2_in_foreground():
                                self.calibration_requested.set()
                                continue
                            if stop_event.is_set():
                                break
                            layout = self._compute_scan_layout(monitor)
                            calibrate_skill_darkness()
                            self._reset_resource_readings()
                            self.anchor_memory.anchors["rage"] = copy.deepcopy(DEFAULT_RESOURCE_ANCHORS["rage"])
                            self.root.after(0, self._schedule_save)
                            calibrated_strips.clear()
                            parse_fail_counts.clear()
                            last_strip_scan.clear()
                            native_read_cache.clear()
                            exerted_trackers.clear()
                            exerted_cache.clear()
                            self.messages.put(("skills", ({}, {}, {})))
                            self.messages.put(("skill_exerted", (stop_event, {})))
                            last_sent_skills = None
                            last_sent_exerted = None
                            hint_pitch_map["left"] = None
                            hint_pitch_map["right"] = None
                            rebuild_checker(reset_skills=True)
                            watchdog.reset(time.monotonic())
                            if track_perf:
                                cycle_t0 = time.perf_counter()
                                reset_thread_gpu_ms()

                        now = time.monotonic()
                        recal_sides = []
                        missing_right_rows = set()
                        if force_recal or area_loaded:
                            recal_sides = ["left", "right"]
                        else:
                            vis_map = self.settings.get("bar_visibility", {})
                            for side in ("left", "right"):
                                side_has_any = any(n in calibrated_strips for n in SIDE_ORDER[side])
                                labeled_names = side_labels.get(side, ())
                                fast_retry = now < refresh_until and any(
                                    self._tracks_resource(name, vis_map) and name not in calibrated_strips
                                    and (not side_has_any or name in labeled_names or self.stats[name].max is not None)
                                    for name in SIDE_ORDER[side]
                                )
                                if fast_retry and now - last_recal_attempt[side] >= 0.65:
                                    recal_sides.append(side)
                                elif ((not side_has_any
                                       or (side == "left" and "life" not in calibrated_strips
                                           and self._tracks_resource("life", vis_map)))
                                      and now - last_recal_attempt[side] >= 4.0):
                                    recal_sides.append(side)
                                elif side == "right" and side_has_any and now - last_missing_rescue[side] >= missing_rescue_interval[side]:
                                    missing_right_rows = {
                                        name for name in SIDE_ORDER["right"]
                                        if self._tracks_resource(name, vis_map) and name not in calibrated_strips
                                    }
                                    if missing_right_rows:
                                        recal_sides.append(side)

                        check_right_labels = ("right" not in recal_sides
                                              and now - last_right_label_check >= right_label_check_interval
                                              and any(name in calibrated_strips for name in SIDE_ORDER["right"]))
                        if (recal_sides or check_right_labels) and (not fresh_hud or force_recal or area_loaded):
                            if check_right_labels:
                                last_right_label_check = now
                            # Avoid reallocating DXcam's staging texture / consuming a live DXGI frame
                            # during routine background right-side probes; use camera only on forced/area recals.
                            cal_frame = grab_union_cpu(layout["union_box"], allow_mss=True,
                                                       use_camera=bool(force_recal or area_loaded))
                            if cal_frame is not None and not probe_game_screens():
                                right_labels = None
                                if check_right_labels:
                                    label_ink = right_label_band_ink(cal_frame)
                                    ink_changed = (
                                        last_verified_label_ink is None
                                        or label_ink.shape != last_verified_label_ink.shape
                                        or int(np.count_nonzero(
                                            ((label_ink == 2) & (last_verified_label_ink == 0))
                                            | ((last_verified_label_ink == 2) & (label_ink == 0))
                                        )) > 12
                                    )
                                    if ink_changed:
                                        right_labels = read_right_labels(cal_frame)
                                        missing_visible_labeled = any(
                                            label.name in SIDE_ORDER["right"]
                                            and self._tracks_resource(label.name, vis_map)
                                            and label.name not in calibrated_strips
                                            for label in right_labels
                                        )
                                        if (missing_visible_labeled
                                                or _conflicting_resource_rows(calibrated_strips, right_labels,
                                                                              layout["rel_zones"]["right"][1])):
                                            recal_sides.append("right")
                                            right_label_check_interval = RESOURCE_LABEL_CHECK_INTERVAL
                                        elif {name for name in SIDE_ORDER["right"] if name in calibrated_strips
                                              }.issubset(label.name for label in right_labels):
                                            last_verified_label_ink = label_ink
                                            right_label_check_interval = min(10.0, right_label_check_interval * 1.5)
                                    else:
                                        right_label_check_interval = min(10.0, right_label_check_interval * 1.5)
                                required_right_labels = set()
                                if missing_right_rows:
                                    last_missing_rescue["right"] = now
                                    previous = missing_row_probes.get("right")
                                    current_ink, current_mid, has_uncal_pair = missing_row_probe(cal_frame, "right")
                                    if not has_uncal_pair:
                                        # No uncalibrated cur/max HUD readout exists outside calibrated rows
                                        # (ignoring bright Mana globe rim highlights / flickering brazier VFX).
                                        missing_row_probes["right"] = (now, current_ink, current_mid)
                                        missing_rescue_interval["right"] = min(15.0, missing_rescue_interval["right"] * 1.5)
                                        recal_sides.remove("right")
                                    elif previous:
                                        required_right_labels = missing_right_rows
                                        prev_at, prev_ink, prev_mid = previous
                                        bg_same = (
                                            prev_mid.shape == current_mid.shape
                                            and int(np.count_nonzero(current_mid ^ prev_mid)) <= 24
                                        )
                                        if (now - prev_at < 4.0 and prev_ink.shape == current_ink.shape
                                                and _resource_glyphs_match(current_ink, prev_ink) and bg_same):
                                            recal_sides.remove("right")
                                    else:
                                        required_right_labels = missing_right_rows
                                calibration_changed = False
                                for side in recal_sides:
                                    if side == "right":
                                        last_verified_label_ink = None
                                    last_recal_attempt[side] = now
                                    other_pitch = hint_pitch_map.get("left" if side == "right" else "right")
                                    result = run_side_calibration(
                                        cal_frame, side,
                                        keep_on_empty=not force_recal,
                                        force_reset=force_recal,
                                        hint_pitch=other_pitch,
                                        required_labels=required_right_labels if side == "right" else (),
                                        labels=right_labels if side == "right" else None,
                                    )
                                    done_at = time.monotonic()
                                    last_recal_attempt[side] = done_at
                                    last_missing_rescue[side] = done_at
                                    if side == "right":
                                        if result is False:
                                            missing_rescue_interval["right"] = min(15.0, missing_rescue_interval["right"] * 2.0)
                                        else:
                                            missing_rescue_interval["right"] = 2.0
                                    calibration_changed = calibration_changed or result is not False
                                if calibration_changed:
                                    rebuild_checker(seed_frame=cal_frame)
                                if recal_sides:
                                    # Reclaim CRAFT calibration activation blocks right after side calibration.
                                    reclaim_memory(
                                        now_ts=time.monotonic(),
                                        force_vram=True,
                                        request_gc=bool(force_recal or area_loaded),
                                        trim=bool(force_recal or area_loaded),
                                    )
                        if force_recal:
                            if skill_darkness:
                                calibration_note += f" Cooldown tracking is ready for {len(skill_darkness)} skills."
                            self.messages.put(("status", "running"))
                            self.messages.put(("auto_calibration", (stop_event, calibration_note, False)))

                        now = time.monotonic()
                        if resume_pending:
                            for scan in effect_scans.values():
                                scan.last_scan = -math.inf
                            last_charm_scan = -math.inf
                            last_flask_scan = -math.inf
                        active_scans = {}
                        for group, scan in effect_scans.items():
                            if not self._tracks_effects(group) or scan.failed or now - scan.last_scan < EFFECT_SCAN_INTERVAL:
                                continue
                            if scan.detector is None:
                                try:
                                    scan.detector = scan.detector_type(*EFFECT_CATALOGS[group], ocr)
                                except (OSError, ValueError) as error:
                                    scan.failed = True
                                    if perf_mon is not None:
                                        perf_mon.record_event("error", "Effect catalog could not load", group=group,
                                                              **exception_details(*sys.exc_info()))
                                    self.messages.put((group, (stop_event, now, (),
                                                               f"{group[:-1].title()} catalog could not load: {error}", None)))
                                    continue
                            active_scans[group] = scan
                        upper_box = None
                        if active_scans:
                            x0, y0, x1, y1 = zip(*(scan.box for scan in active_scans.values()))
                            upper_box = min(x0), min(y0), max(x1), max(y1)
                        now = time.monotonic()
                        probe_capture = resume_pending or now - last_capture_check >= strip_refresh_interval
                        lower_box = active_grab_box
                        charms_enabled = self.settings.get("show_charms", True)
                        if not charms_enabled and charm_views:
                            charm_detector.clear()
                            charm_views = ()
                            self.messages.put(("charms", (stop_event, charm_views)))
                        scan_charms = charms_enabled and now - last_charm_scan >= CHARM_SCAN_INTERVAL
                        flask_alerts = self._tracks_sound("flasks")
                        flasks_enabled = self.settings.get("show_flasks", True) or flask_alerts
                        if not flasks_enabled and flask_views:
                            flask_detector.clear()
                            flask_views = ()
                            self.messages.put(("flasks", (stop_event, flask_views)))
                        scan_flasks = flasks_enabled and now - last_flask_scan >= FLASK_SCAN_INTERVAL
                        grab_box = lower_box
                        extra_boxes = []
                        if scan_charms:
                            last_charm_scan = now
                        if scan_flasks:
                            last_flask_scan = now
                        # Keep DXcam's capture region constant while charms/flasks are enabled so
                        # dxcam does not release and rebuild its D3D11 staging surface every 0.2s.
                        if charms_enabled and (scan_charms or camera is not None):
                            extra_boxes.append(charm_box)
                        if flasks_enabled and (scan_flasks or camera is not None):
                            extra_boxes.append(flask_box)
                        if extra_boxes:
                            x0, y0, x1, y1 = zip(lower_box, *extra_boxes)
                            grab_box = min(x0), min(y0), max(x1), max(y1)
                        want_screen_probe = (now - last_screen_probe) >= GAME_SCREEN_POLL_INTERVAL
                        cpu_frame, upper_frame, upper_source, full_frame, present_info, screen_crops = grab_hud_cpu(
                            grab_box, upper_box, probe_capture, fresh=fresh_hud, want_screen_probe=want_screen_probe,
                        )
                        skill_sample_time = time.monotonic()
                        if not is_poe2_in_foreground():
                            skill_roster.pause_for_focus(skill_sample_time)
                            continue
                        if probe_game_screens(
                            full_frame=full_frame,
                            upper_frame=upper_frame,
                            upper_box=upper_box,
                            lower_frame=cpu_frame,
                            lower_box=grab_box,
                            screen_crops=screen_crops,
                        ):
                            if perf_mon is not None:
                                perf_mon.reset_live_fps()
                            watchdog.reset(time.monotonic())
                            stop_event.wait(GAME_SCREEN_POLL_INTERVAL)
                            continue
                        if track_perf and present_info is not None and present_info[0] > 0:
                            perf_mon.record_present_frames(present_info[0], present_info[1])
                        if cpu_frame is None:
                            no_new_frame += 1
                        resuming_hud = focus_resume_pending or resume_pending
                        if resuming_hud:
                            if cpu_frame is None:
                                retry_interval = FOREGROUND_POLL_INTERVAL if focus_resume_pending else GAME_SCREEN_POLL_INTERVAL
                                stop_event.wait(retry_interval)
                                continue
                            checker.reset_skill_state()
                            # Force a read of every calibrated row from the first fresh gameplay frame.
                            last_strip_scan.clear()
                            last_native_ocr_retry.clear()
                            native_read_cache.clear()
                            accepted_strips.clear()
                            last_scanned_ink.clear()
                            native_slash_hints.clear()
                            pending_resource_reads.clear()
                        if focus_resume_pending:
                            skill_roster.pause_for_focus(skill_sample_time)
                            focus_refresh_until = now + _FOCUS_REFRESH_WINDOW
                            refresh_until = now + 2.0
                            missing_row_probes.clear()
                            last_verified_label_ink = None
                            last_right_label_check = now
                            last_missing_rescue["right"] = now
                            missing_rescue_interval["left"] = 2.0
                            missing_rescue_interval["right"] = 2.0
                            right_label_check_interval = RESOURCE_LABEL_CHECK_INTERVAL
                            parse_fail_counts.clear()
                            verified_maximums.clear()
                            for stat in all_stats_tuple:
                                stat.reset_confirmation()
                            for tracker in swipe_trackers.values():
                                tracker.last_sample_change = now
                            watchdog.reset(now)
                        if resume_pending:
                            refresh_until = max(refresh_until, now + 2.0)
                            missing_row_probes.clear()
                            last_verified_label_ink = None
                            last_right_label_check = now
                            last_missing_rescue["right"] = now
                            missing_rescue_interval["left"] = 2.0
                            missing_rescue_interval["right"] = 2.0
                            right_label_check_interval = RESOURCE_LABEL_CHECK_INTERVAL
                            for tracker in swipe_trackers.values():
                                tracker.reset_cooldown()
                            exerted_trackers.clear()
                            exerted_cache.clear()
                            last_sent_skills = None
                            last_sent_exerted = None
                            watchdog.reset(time.monotonic())
                        charm_frame = flask_frame = None
                        if (scan_charms or scan_flasks or grab_box != lower_box) and cpu_frame is not None:
                            gx, gy = grab_box[:2]
                            if scan_charms:
                                x0, y0, x1, y1 = charm_box
                                charm_frame = cpu_frame[y0 - gy:y1 - gy, x0 - gx:x1 - gx]
                            if scan_flasks:
                                x0, y0, x1, y1 = flask_box
                                flask_frame = cpu_frame[y0 - gy:y1 - gy, x0 - gx:x1 - gx]
                            x0, y0, x1, y1 = lower_box
                            cpu_frame = cpu_frame[y0 - gy:y1 - gy, x0 - gx:x1 - gx]
                        recover_stalls = in_safe_area is False
                        sample = _watchdog_sample(cpu_frame, lower_box, layout["skill_boxes"]) if recover_stalls else None
                        if watchdog.should_probe(sample, now, enabled=recover_stalls):
                            no_frames = now - watchdog.last_frame >= STALL_SECONDS
                            # Compare the stalled HUD with a separate capture before taking action.
                            # An idle, healthy screen can legitimately look the same for many seconds.
                            probe_frame = grab_union_cpu(lower_box, use_camera=False) if camera is not None else None
                            if probe_frame is None and no_frames:
                                try:
                                    replacement = _open_mss()
                                except Exception:
                                    pass
                                else:
                                    capture_stack.close()
                                    capture = capture_stack.enter_context(replacement)
                                    probe_frame = grab_union_cpu(lower_box, use_camera=False)
                            probe = _watchdog_sample(probe_frame, lower_box, layout["skill_boxes"])
                            if probe is not None and any(part.strip(b"\0") for part in probe) and (
                                no_frames or _watchdog_capture_changed(watchdog.sample, probe)
                            ):
                                if multi_roi is not None:
                                    with contextlib.suppress(Exception):
                                        multi_roi.release()
                                    multi_roi = None
                                if camera is not None:
                                    with contextlib.suppress(Exception):
                                        camera.release()
                                    camera = None
                                if incidents is not None:
                                    incidents.record("capture_backend_recovery", target=backend_name,
                                                     active_backend="MSS")
                                backend_name = "MSS recovery"
                                cpu_frame = probe_frame
                                skill_sample_time = time.monotonic()
                                if upper_box is not None:
                                    upper_frame = grab_union_cpu(upper_box, use_camera=False)
                                    upper_source = "MSS"
                                rebuild_checker(seed_frame=None)
                                last_strip_scan.clear()
                                native_read_cache.clear()
                                last_sent_skills = None
                                watchdog.reset(now)
                                last_diag_time = now
                                self.messages.put(("diagnostic", ("Reading the game screen again.",
                                                                  "HUD capture stalled. Recovered with MSS.")))
                        if probe_capture or cpu_frame is not None:
                            last_capture_check = now
                        fallback_groups = {
                            group for group, scan in active_scans.items()
                            if upper_source == "DXcam" and (
                                scan.prefer_mss or now - scan.last_probe >= EFFECT_CAPTURE_PROBE_INTERVAL
                            )
                        }
                        fallback = grab_union_cpu(upper_box, use_camera=False) if fallback_groups else None
                        if cpu_frame is None:
                            publish_effect_scans(active_scans, upper_frame, upper_source, upper_box,
                                                 fallback_groups, fallback, now)
                            if (now - last_touch_time) >= 0.45:
                                last_touch_time = now
                                for st in all_stats_tuple:
                                    st.touch(now)
                            if track_perf:
                                wall_ms = (time.perf_counter() - cycle_t0) * 1000.0
                                gpu_ms = take_thread_gpu_ms()
                                perf_mon.record_worker_cycle(max(0.0, wall_ms - gpu_ms), gpu_ms)

                            delay = max(0.0, cached_poll_delay - (time.monotonic() - started))
                            wait_for_next_hud(delay)
                            continue

                        hud_frames += 1

                        if now - last_gray_probe >= 0.15:
                            last_gray_probe = now
                            gray = (in_safe_area is not True and not self.settings["show_overlay_in_hideouts"]
                                    and _skill_row_is_gray(cpu_frame, lower_box, layout["gray_skill_boxes"]))
                            if gray == gray_candidate and gray != gray_skill_bar:
                                gray_skill_bar = gray
                                self.messages.put(("gray_skill_bar", (stop_event, gray)))
                            gray_candidate = gray

                        t_after_cap = time.perf_counter() if track_perf else 0.0
                        strip_changed_flags, visual_cds = checker.check_frame(cpu_frame)
                        t_after_chk = time.perf_counter() if track_perf else 0.0
                        # Publish cooldowns before OCR and catalog scans delay the capture timestamp.
                        if layout["skills_enabled"]:
                            cooldowns = {}
                            glory = {}
                            ready_slots = set()
                            full_glory_slots = set()
                            live_skill_reading = not (resuming_hud or area_loaded or force_recal)
                            skill_alerts = live_skill_reading and self._tracks_sound("skills")
                            glory_alerts = live_skill_reading and self._tracks_sound("glory")
                            previous_cooldowns, _, previous_glory = last_sent_skills or ({}, {}, {})
                            capture_x, capture_y, _, _ = lower_box
                            def cached_skill_dimmed(slot_id, crop_img, ref):
                                bgr_crop = crop_img[:, :, :3]
                                prev = dim_cache.get(slot_id)
                                if (prev is not None and prev[0] == ref
                                        and prev[1].shape == bgr_crop.shape
                                        and np.array_equal(bgr_crop, prev[1])):
                                    return prev[2]
                                val = _skill_glory_dimmed(bgr_crop, ref)
                                dim_cache[slot_id] = (ref, bgr_crop.copy(), val)
                                return val

                            for sid, reference in layout["glory_references"].items():
                                x0, y0, x1, y1 = layout["skill_boxes"][sid]
                                crop = cpu_frame[y0 - capture_y:y1 - capture_y, x0 - capture_x:x1 - capture_x]
                                dimmed = cached_skill_dimmed(sid, crop, reference)
                                gx0, gy0, gx1, gy1 = layout["glory_boxes"][sid]
                                glory_crop = cpu_frame[gy0 - capture_y:gy1 - capture_y, gx0 - capture_x:gx1 - capture_x]
                                gtracker = glory_trackers.get(sid)
                                if gtracker is None:
                                    expected_side = round(monitor["height"] * (41.0 / REFERENCE_SIZE[1]))
                                    gtracker = _SkillGloryTracker(
                                        (x0 - gx0, y0 - gy0, x1 - gx0, y1 - gy0),
                                        expected_side=expected_side,
                                    )
                                    glory_trackers[sid] = gtracker
                                percent = gtracker.observe(glory_crop)
                                if dimmed is None and percent is not None:
                                    dimmed = percent < 100
                                if dimmed is not None or percent is not None:
                                    glory[sid] = (dimmed, percent)
                                    _, previous_percent = previous_glory.get(sid, (None, None))
                                    state = _glory_ready_glow(percent, previous_percent,
                                                              previous_cooldowns.get(sid), now)
                                    if state is not None:
                                        cooldowns[sid] = state
                                    if glory_alerts and _glory_became_full(percent, previous_percent):
                                        full_glory_slots.add(sid)
                                    if perf_mon is not None:
                                        signal = (dimmed, None if percent is None else percent == 100)
                                        if skill_signals.get(sid) != signal:
                                            skill_signals[sid] = signal
                                            perf_mon.record_event("skill_glory", "Glory state changed", slot=sid,
                                                                  dimmed=dimmed, percent=percent)
                            skill_boxes = layout["skill_boxes"]
                            active_warcry_boxes = {}
                            for slot in self.settings["skills"]["slots"]:
                                sid = slot["id"]
                                if sid not in skill_boxes or not slot.get("enabled", True):
                                    continue
                                slot_name = slot.get("name", "")
                                if not is_warcry_skill(slot_name):
                                    continue
                                if exerted_counter_config(self.settings, slot_name)["mode"] != "Off":
                                    active_warcry_boxes[sid] = skill_boxes[sid]
                            for idx, (sid, _, configured_cd) in enumerate(checker.active_slots):
                                x0, y0, x1, y1 = skill_boxes[sid]
                                tracker = swipe_trackers.get(sid)
                                if tracker is None:
                                    tracker = _SkillSwipeTracker(
                                        x1 - x0, y1 - y0, skill_darkness.get(sid),
                                        warcry=sid in layout["warcry_cooldown_slots"],
                                    )
                                    swipe_trackers[sid] = tracker
                                was_on_cooldown = tracker.swipe_end is not None
                                state = tracker.observe(
                                    cpu_frame, x0 - capture_x, y0 - capture_y,
                                    bool(visual_cds[idx]), configured_cd, skill_sample_time,
                                    recover_stalls=recover_stalls,
                                    dynamic_cd=sid in layout["dynamic_cooldown_slots"],
                                    defer_ready_glow=layout["defer_skill_ready_glow"],
                                )
                                if state is not None:
                                    cooldowns[sid] = state
                                if perf_mon is not None:
                                    active = tracker.swipe_end is not None
                                    visual_dark = bool(visual_cds[idx])
                                    display_signal = state is not None and (
                                        state.fraction > 0 or state.timer_end > skill_sample_time
                                        or state.dynamic_timer is not None
                                    )
                                    observed = tracker.last_observed_swipe
                                    swipe_shape = ("unmatched" if observed is None else "clear" if observed == 0
                                                   else "full" if observed == 1 else "partial")
                                    signal = (visual_dark, swipe_shape, active, display_signal)
                                    if skill_signals.get(sid) != signal:
                                        skill_signals[sid] = signal
                                        timer_s = None
                                        if state is not None:
                                            timer_s = (state.dynamic_timer.remaining_at(skill_sample_time)
                                                       if state.dynamic_timer is not None
                                                       else max(0.0, state.timer_end - skill_sample_time))
                                        perf_mon.record_event(
                                            "skill_cooldown", "Cooldown evidence changed", slot=sid,
                                            visual_dark=visual_dark, tracker_active=active, display_signal=display_signal,
                                            native_swipe=swipe_shape,
                                            calibrated=sid in skill_darkness, ready_art=tracker.ready_time is not None,
                                            configured_s=configured_cd, dynamic=sid in layout["dynamic_cooldown_slots"],
                                            warcry=sid in layout["warcry_cooldown_slots"],
                                            swipe_fraction=round(state.fraction, 3) if state else None,
                                            timer_s=round(timer_s, 3) if timer_s is not None else None,
                                        )
                                if skill_alerts and was_on_cooldown and tracker.swipe_end is None:
                                    ready_slots.add(sid)
                            for sid, reference in layout["dim_references"].items():
                                cd_state = cooldowns.get(sid)
                                has_active_swipe = (
                                    cd_state is not None and (cd_state.fraction > 0 or cd_state.swipe_duration > 0)
                                    and skill_sample_time < cd_state.swipe_until
                                )
                                if not has_active_swipe:
                                    x0, y0, x1, y1 = skill_boxes[sid]
                                    crop = cpu_frame[y0 - capture_y:y1 - capture_y, x0 - capture_x:x1 - capture_x]
                                    if cached_skill_dimmed(sid, crop, reference) is True:
                                        glory[sid] = (True, None)
                            for group, slots in (("skills", ready_slots), ("glory", full_glory_slots)):
                                if slots:
                                    names = {_skill_name_key(slot["name"]) for slot in self.settings["skills"]["slots"]
                                             if slot["id"] in slots}
                                    self.messages.put(("sound_skill_ready", (stop_event, group, sorted(names - {""}))))
                            counts = _skill_counts_in_frame(cpu_frame, skill_boxes, (capture_x, capture_y),
                                                           count_cache)
                            skill_state = (cooldowns, counts, glory)
                            if skill_state != last_sent_skills:
                                self.messages.put(("skills", skill_state))
                                last_sent_skills = skill_state
                            if active_warcry_boxes:
                                exerted = _skill_exerted_in_frame(
                                    cpu_frame, active_warcry_boxes, (capture_x, capture_y),
                                    trackers=exerted_trackers, cache=exerted_cache,
                                )
                            else:
                                exerted_trackers.clear()
                                exerted_cache.clear()
                                exerted = {}
                            if exerted != last_sent_exerted:
                                self.messages.put(("skill_exerted", (stop_event, exerted)))
                                last_sent_exerted = exerted
                        elif last_sent_exerted:
                            exerted_trackers.clear()
                            exerted_cache.clear()
                            last_sent_exerted = {}
                            self.messages.put(("skill_exerted", (stop_event, {})))
                        t_after_skills = time.perf_counter() if track_perf else 0.0

                        active_cooldown_sids = {
                            sid for sid, tr in swipe_trackers.items()
                            if tr.swipe_end is not None or skill_sample_time < tr.timer_end
                        }
                        has_active_cooldown = bool(active_cooldown_sids)
                        # A tracker can retain its swipe evidence after the displayed countdown expires.
                        shown_cooldowns = last_sent_skills[0] if last_sent_skills else {}
                        countdown_active = any(
                            state.timer_end > skill_sample_time
                            or (state.fraction > 0 and state.swipe_until > skill_sample_time)
                            or (state.dynamic_timer is not None
                                and state.dynamic_timer.remaining_at(skill_sample_time) > 0)
                            for state in shown_cooldowns.values()
                        )

                        skill_regions = layout["skill_scan_regions"]
                        rescan = getattr(self, "_skill_rescan_request", None)
                        if rescan is last_skill_rescan or (rescan is not None and rescan[0] is not stop_event):
                            rescan = None
                        new_skill_hud = resuming_hud or area_loaded or skill_tracking_changed or character_relogged
                        if (self.settings["skills"]["auto_identify"]
                                and (skill_regions or rescan is not None)
                                and skill_roster.due(
                                    skill_sample_time, new_hud=new_skill_hud, request=rescan,
                                    cooldown_active=countdown_active,
                                )):
                            catalog = getattr(self, "skill_catalog", None)
                            if new_skill_hud or rescan is not None:
                                roster_art_cache.clear()
                            protected_detect_ids = set()
                            slot_grids = {}
                            if skill_regions and getattr(catalog, "bundled", None):
                                sx_r = monitor_width / REFERENCE_SIZE[0]
                                sy_r = monitor_height / REFERENCE_SIZE[1]
                                ox_r, oy_r = lower_box[:2]
                                fh_r, fw_r = cpu_frame.shape[:2]
                                # Skip slots whose artwork hasn't changed since last confirmed scan,
                                # and preserve slots currently covered by an active exerted badge or cooldown swipe.
                                protected_slot_names = {}
                                if rescan is None and (last_sent_exerted or active_cooldown_sids):
                                    protected_sids = set(active_cooldown_sids)
                                    if last_sent_exerted:
                                        protected_sids.update(last_sent_exerted)
                                    for slot_cfg in self.settings["skills"]["slots"]:
                                        if slot_cfg["id"] in protected_sids:
                                            did = slot_cfg.get("detect_id") or slot_cfg.get("key", "")
                                            if did:
                                                protected_detect_ids.add(did)
                                                sname = slot_cfg.get("name", "")
                                                if sname:
                                                    protected_slot_names[did] = sname
                                known_slots = {}
                                for rkey, rbounds in skill_regions.items():
                                    rx0, ry0, rx1, ry1 = scaled_box(rbounds, sx_r, sy_r)
                                    bx0, by0, bx1, by1 = rx0 - ox_r, ry0 - oy_r, rx1 - ox_r, ry1 - oy_r
                                    if 0 <= bx0 < bx1 <= fw_r and 0 <= by0 < by1 <= fh_r and min(bx1 - bx0, by1 - by0) >= 15:
                                        grid = cv2.resize(
                                            cpu_frame[by0:by1, bx0:bx1, :3], (15, 15), interpolation=cv2.INTER_AREA
                                        ).astype(np.int16)
                                        slot_grids[rkey] = grid
                                        cached_entry = roster_art_cache.get(rkey)
                                        if cached_entry is not None:
                                            prev_grid, prev_name = cached_entry
                                            if rkey in protected_detect_ids or float(np.abs(grid - prev_grid).mean()) <= 3.0:
                                                known_slots[rkey] = prev_name
                                        elif rkey in protected_slot_names:
                                            known_slots[rkey] = protected_slot_names[rkey]
                                    elif rkey in protected_detect_ids:
                                        if rkey in roster_art_cache:
                                            known_slots[rkey] = roster_art_cache[rkey][1]
                                        elif rkey in protected_slot_names:
                                            known_slots[rkey] = protected_slot_names[rkey]
                                ran_catalog_scan = False
                                if len(known_slots) == len(skill_regions):
                                    detected = dict(known_slots)
                                else:
                                    ran_catalog_scan = True
                                    with default_cuda_stream():
                                        fresh_matches = catalog.recognize_hud(
                                            cpu_frame, skill_regions, lower_box[:2],
                                            (monitor_width, monitor_height), known_slots, include_empty=True,
                                        )
                                    detected = {**known_slots, **fresh_matches}
                            else:
                                ran_catalog_scan = False
                                detected = {}
                            if not is_poe2_in_foreground():
                                skill_roster.pause_for_focus(time.monotonic())
                                continue
                            matches = skill_roster.observe(detected, time.monotonic())
                            if matches is not None:
                                empty = {key: skill_regions[key] for key, name in matches.items() if not name}
                                if empty:
                                    # Desktop Duplication can keep returning the same blank HUD during a focus switch.
                                    x0, y0, x1, y1 = lower_box
                                    pad = max(4, round(8 * monitor_height / REFERENCE_SIZE[1]))
                                    verify_box = _clamp_box((x0 - pad, y0 - pad, x1 + pad, y1 + pad),
                                                            monitor_width, monitor_height)
                                    frame = grab_screen_region(verify_box)
                                    checked = {}
                                    if frame is not None:
                                        with default_cuda_stream():
                                            checked = catalog.recognize_hud(
                                                frame, empty, verify_box[:2], (monitor_width, monitor_height), {},
                                                include_empty=True,
                                            )
                                    if not is_poe2_in_foreground():
                                        skill_roster.pause_for_focus(time.monotonic())
                                        continue
                                    matches = {key: name for key, name in matches.items()
                                               if name or checked.get(key) == ""}
                                for rkey, rname in matches.items():
                                    if not rname:
                                        roster_art_cache.pop(rkey, None)
                                    elif rkey in slot_grids and rkey not in protected_detect_ids:
                                        roster_art_cache[rkey] = (slot_grids[rkey], rname)
                                if rescan is not None:
                                    last_skill_rescan = rescan
                                    self.messages.put(("skill_rescan", (rescan, matches)))
                                elif matches:
                                    self.messages.put(("skill_assignments", (stop_event, matches)))
                            if ran_catalog_scan or (rescan is not None and matches is not None):
                                is_rescan_done = rescan is not None and matches is not None
                                is_transition = rescan is not None or new_skill_hud
                                if is_transition:
                                    reclaim_memory(
                                        now_ts=now,
                                        force_vram=True,
                                        request_gc=True,
                                        trim=True,
                                        force_trim=is_rescan_done,
                                    )
                                elif not has_active_cooldown:
                                    # Limit routine cleanup to the idle CUDA cache during gameplay.
                                    reclaim_memory(now_ts=now, force_vram=False, request_gc=False, trim=False)
                        # Small glyph changes can fall below the pixel-difference threshold.
                        scan_images = {}
                        for i, name in enumerate(checker.strip_names):
                            failures = parse_fail_counts.get(name, 0)
                            interval = 0.15 if 0 < failures <= 2 else strip_refresh_interval
                            verified = verified_maximums.get(name)
                            if verified and 0 < now - verified[1] <= RESOURCE_MAX_CONFIRM_WINDOW:
                                interval = min(interval, RESOURCE_MAX_RECHECK_INTERVAL)
                            since_scan = now - last_strip_scan.get(name, 0.0)
                            scan_due = resuming_hud or since_scan >= interval
                            crop = checker.resource_crop(i)
                            ink, reused = _resource_scan_ink(
                                crop, accepted_strips.get(name), last_scanned_ink.get(name), now,
                                changed=strip_changed_flags[i], due=scan_due, failed=bool(failures),
                                pending=name in pending_resource_reads,
                            )
                            strip_changed_flags[i] = ink is not None
                            if ink is not None:
                                scan_images[name] = (crop, ink)
                                last_scanned_ink[name] = ink
                                last_strip_scan[name] = now
                            elif reused:
                                parse_fail_counts[name] = 0
                                pending_resource_reads.discard(name)
                                if ocr_incidents is not None and name in resource_diagnostics:
                                    diag = resource_diagnostics[name]
                                    diag["reused"] = diag.get("reused", 0) + 1

                        # 4. Read changed strips and strips due for a refresh.
                        accepted_count = 0
                        ocr_ran = False
                        changed_indices = None
                        if any(strip_changed_flags):
                            ocr_ran = True
                            strip_names = checker.strip_names
                            changed_indices = []
                            for i, ch in enumerate(strip_changed_flags):
                                if ch:
                                    changed_indices.append(i)
                                else:
                                    checker_stats[i].touch(now)

                            # Try native glyph matching before invoking OCR.
                            hud_scale = layout["scale"][1]
                            native_updates = {}
                            native_corroborated = set()
                            confirmed_changes = set()
                            for i in changed_indices:
                                name = strip_names[i]
                                crop, ink = scan_images[name]
                                if not np.any(ink == 2):
                                    continue
                                prev_max = self.stats[name].max
                                npair, navg, nmin, nmrg, _gbox, nhint = _read_native_resource_pair(
                                    crop, scale=hud_scale, prev_max=prev_max,
                                    hint=native_slash_hints.get(name),
                                )
                                if npair is None:
                                    continue
                                if nhint is not None:
                                    native_slash_hints[name] = nhint
                                maximum = npair[1]
                                if prev_max is None or maximum == prev_max:
                                    verified_maximums.pop(name, None)
                                    native_updates[name] = npair
                                    if (navg >= 0.72 and nmin >= 0.60 and nmrg >= 0.05
                                            and not self.stats[name].needs_digit_confirmation(npair)):
                                        native_corroborated.add(name)
                                    continue
                                verified = verified_maximums.get(name)
                                if (verified and maximum == verified[0]
                                        and 0 < now - verified[1] <= RESOURCE_MAX_CONFIRM_WINDOW):
                                    native_updates[name] = npair
                                    confirmed_changes.add(name)
                                    verified_maximums.pop(name, None)
                                elif navg >= 0.80 and nmin >= 0.70 and nmrg >= 0.07:
                                    # Confirm immediately when restoring a recently seen small maximum
                                    # (e.g. buff/item toggling max Life 2,520 <-> 2,524), otherwise hold
                                    # for Stat.feed's 2-frame confirmation without invoking CRAFT.
                                    native_updates[name] = npair
                                    if (maximum == self.stats[name].previous_max
                                            and _small_resource_max_change(npair, prev_max)):
                                        confirmed_changes.add(name)
                                elif (navg >= 0.76 and nmin >= 0.66 and nmrg >= 0.055
                                      and _small_resource_max_change(npair, prev_max)):
                                    native_updates[name] = npair

                            native_batch = [
                                (name, pair, self.stats[name].max, name in native_corroborated)
                                for name, pair in native_updates.items()
                            ]
                            right_recal_frame = reconcile_right_stack_shift(native_batch, cpu_frame, lower_box, now)
                            if right_recal_frame is not None:
                                native_batch = [item for item in native_batch if item[0] not in right_side_names]
                            accepted_count = publish_resource_readings(
                                native_batch, confirmed_changes, scan_images, now,
                            )

                            number_crops = {
                                name: crop
                                for name, (crop, ink) in scan_images.items()
                                if (name not in native_updates and name in verified_number_rows
                                    and (right_recal_frame is None or name not in right_side_names)
                                    and self.stats[name].max is not None and np.any(ink == 2))
                            }
                            geometry_cache = {}
                            with (contextlib.nullcontext() if gpu_crnn.enabled else default_cuda_stream()):
                                isolated = _recognize_isolated_resources(
                                    ocr, number_crops, gpu_reader=gpu_crnn, geometry_cache=geometry_cache
                                ) if number_crops else {}
                            # Read the same bounded digits in luminance when isolation misses
                            # strokes or a cast needs confirmation on this frame.
                            lum_targets = {
                                name: crop for name, crop in number_crops.items()
                                if name not in isolated or (
                                    isolated[name] == (0, 0) and self.stats[name].max != 0
                                ) or (
                                    isolated[name][1] == self.stats[name].max
                                    and self.stats[name].needs_current_confirmation(isolated[name])
                                )
                            }
                            with (contextlib.nullcontext() if gpu_crnn.enabled else default_cuda_stream()):
                                luminance_reads = _recognize_isolated_resources(
                                    ocr, lum_targets, projection="luminance",
                                    gpu_reader=gpu_crnn, geometry_cache=geometry_cache,
                                ) if lum_targets else {}
                            matching_views = {name for name, pair in luminance_reads.items()
                                              if pair == isolated.get(name)}
                            for name, pair in luminance_reads.items():
                                isolated.setdefault(name, pair)
                            isolated_updates = {}
                            iso_confirmed = set()
                            for name, pair in isolated.items():
                                maximum = pair[1]
                                if maximum == self.stats[name].max:
                                    verified_maximums.pop(name, None)
                                    if name in matching_views or not self.stats[name].needs_current_confirmation(pair):
                                        isolated_updates[name] = pair
                                    continue
                                if pair == (0, 0) and name in matching_views:
                                    isolated_updates[name] = pair
                                    continue
                                verified = verified_maximums.get(name)
                                if (verified and maximum == verified[0]
                                        and 0 < now - verified[1] <= RESOURCE_MAX_CONFIRM_WINDOW):
                                    # CRAFT verified the maximum on the preceding read.
                                    # Confirm it on this frame even if Life has regenerated.
                                    isolated_updates[name] = pair
                                    iso_confirmed.add(name)
                                    verified_maximums.pop(name, None)
                            bright_targets = {
                                name: crop for name, crop in number_crops.items()
                                if name not in isolated_updates
                            }
                            if bright_targets:
                                with (contextlib.nullcontext() if gpu_crnn.enabled else default_cuda_stream()):
                                    bright_reads = _recognize_isolated_resources(
                                        ocr, bright_targets, projection="bright", gpu_reader=gpu_crnn
                                    )
                                for name, bright in bright_reads.items():
                                    if bright[1] == self.stats[name].max:
                                        # A filtered read with the known maximum can go through the
                                        # usual current-value confirmation without retrying the noisy crop.
                                        isolated_updates[name] = bright
                                        isolated[name] = bright
                            # Publish validated rows before expensive fallback for other resources.
                            iso_batch = [
                                (name, pair, self.stats[name].max, name in matching_views)
                                for name, pair in isolated_updates.items()
                                if right_recal_frame is None or name not in right_side_names
                            ]
                            if right_recal_frame is None:
                                right_recal_frame = reconcile_right_stack_shift(iso_batch, cpu_frame, lower_box, now)
                                if right_recal_frame is not None:
                                    iso_batch = [item for item in iso_batch if item[0] not in right_side_names]
                            accepted_count += publish_resource_readings(
                                iso_batch, iso_confirmed, scan_images, now,
                            )
                            confirmed_changes.clear()
                            readings = []
                            remaining = []
                            for i in changed_indices:
                                name = strip_names[i]
                                if (name in native_updates or name in isolated_updates
                                        or (right_recal_frame is not None and name in right_side_names)):
                                    continue
                                if np.any(scan_images[name][1] == 2):
                                    remaining.append(i)
                                else:
                                    # Retain the failed-read accounting without decoding a blank strip.
                                    readings.append((name, None, self.stats[name].max, False))
                            if gpu_crnn.enabled:
                                fallback_inputs = {}
                                ov_stage1, lum_stage1 = gpu_crnn.recognize_packed(
                                    checker.gpu_strips, remaining, checker.strip_dims,
                                    corridors=strip_corridors, chroma_reject=chroma_reject,
                                    corridor_margin=corridor_margin, halo_weight=halo_weight,
                                    fallback_inputs=fallback_inputs,
                                )
                                pending_results = []
                                fallback_pos = []
                                fallback_orig = []
                                for pos, orig_i in enumerate(remaining):
                                    name = strip_names[orig_i]
                                    prev_max = self.stats[name].max
                                    ov_text, ov_conf = ov_stage1[pos]
                                    lum_text, lum_conf = lum_stage1[pos]

                                    ov_pair = _parse_number_pair(ov_text, prev_max=prev_max)
                                    lum_pair = _parse_number_pair(lum_text, prev_max=prev_max)

                                    if ov_pair is not None and lum_pair is not None and ov_pair == lum_pair:
                                        pair1 = ov_pair
                                        conf1 = max(ov_conf, lum_conf, 0.5 * (ov_conf + lum_conf) + 0.15)
                                    elif ov_pair is not None and ov_conf >= 0.45:
                                        pair1 = ov_pair
                                        conf1 = ov_conf
                                    elif lum_pair is not None:
                                        pair1 = lum_pair
                                        conf1 = lum_conf * 0.85
                                    else:
                                        pair1 = ov_pair
                                        conf1 = ov_conf

                                    explicit_overlay = _explicit_resource_pair(ov_text) if ov_conf >= 0.80 else None
                                    explicit_luminance = _explicit_resource_pair(lum_text) if lum_conf >= 0.80 else None
                                    explicit_pairs = (explicit_overlay, explicit_luminance)
                                    isolated_pair = isolated.get(name)
                                    if isolated_pair is not None and isolated_pair in explicit_pairs:
                                        if (isolated_pair[1] == prev_max
                                                or _small_resource_max_change(isolated_pair, prev_max)):
                                            if isolated_pair[1] != prev_max:
                                                confirmed_changes.add(name)
                                                verified_maximums.pop(name, None)
                                            readings.append((name, isolated_pair, prev_max, True))
                                            continue
                                    if explicit_overlay == explicit_luminance == (0, 0):
                                        readings.append((name, (0, 0), prev_max, True))
                                        continue
                                    need_fb = (
                                        pair1 is None
                                        or name in isolated
                                        or self.stats[name].needs_digit_confirmation(pair1)
                                        or conf1 < 0.75
                                        or (prev_max is not None and pair1[1] != prev_max)
                                        or (ov_pair is not None and lum_pair is not None and ov_pair != lum_pair)
                                        # A single parseable image view is not enough when
                                        # coloured effects can imitate bright HUD strokes.
                                        or ((ov_pair is None) != (lum_pair is None))
                                    )
                                    corroborated = (
                                        pair1 is not None and pair1 == ov_pair == lum_pair
                                        and min(ov_conf, lum_conf) >= 0.80 and pair1 in explicit_pairs
                                        and not self.stats[name].needs_digit_confirmation(pair1)
                                    )
                                    verified = verified_maximums.get(name)
                                    if (verified and pair1 is not None and pair1[1] == verified[0]
                                            and 0 < now - verified[1] <= RESOURCE_MAX_CONFIRM_WINDOW
                                            and pair1 in explicit_pairs):
                                        confirmed_changes.add(name)
                                        verified_maximums.pop(name, None)
                                        need_fb = False
                                    elif (name in verified_number_rows and explicit_overlay == explicit_luminance == pair1
                                          and _small_resource_max_change(pair1, prev_max)):
                                        # Skills can toggle a real maximum and spend the resource on the same frame.
                                        # Agreeing reads can restore a recently seen maximum immediately.
                                        if pair1[1] == self.stats[name].previous_max:
                                            confirmed_changes.add(name)
                                        need_fb = False
                                    pending_results.append([name, orig_i, pair1, prev_max, ov_pair, ov_conf,
                                                            lum_pair, lum_conf, corroborated])
                                    if need_fb:
                                        fallback_pos.append(len(pending_results) - 1)
                                        fallback_orig.append(orig_i)

                                if fallback_orig:
                                    fb_all = gpu_crnn.recognize_bright_fallback_batch(
                                        checker.gpu_strips, fallback_orig, checker.strip_dims,
                                        corridors=strip_corridors, chroma_reject=chroma_reject,
                                        corridor_margin=corridor_margin, fallback_inputs=fallback_inputs,
                                    )
                                    for fb_idx, res_pos in enumerate(fallback_pos):
                                        item = pending_results[res_pos]
                                        name, strip_index, primary_pair, prev_max, ov_pair, ov_conf, lum_pair, lum_conf, _ = item
                                        check_digits = self.stats[name].needs_digit_confirmation(primary_pair)
                                        isolated_pair = isolated.get(name)
                                        votes = {}
                                        vote_sources = {}

                                        def add_vote(pair, weight, source):
                                            votes[pair] = votes.get(pair, 0.0) + float(weight)
                                            vote_sources.setdefault(pair, set()).add(source)

                                        if ov_pair is not None and ov_conf >= 0.25:
                                            add_vote(ov_pair, ov_conf * 1.10, "overlay")
                                        if lum_pair is not None and lum_conf >= 0.25:
                                            add_vote(lum_pair, lum_conf * 1.15, "luminance")
                                        base = fb_idx * 6
                                        for proj_k, (ctext, cconf) in enumerate(fb_all[base : base + 6]):
                                            cpair = _parse_number_pair(ctext, prev_max=prev_max)
                                            if cpair is not None and cconf >= 0.20:
                                                w_proj = 1.10 if proj_k <= 3 else 1.05
                                                add_vote(cpair, cconf * w_proj, f"fallback:{proj_k}")

                                        # CRAFT keeps the captured RGB color near bright strokes, which can
                                        # recover text distorted by the other HUD-isolation projections.
                                        native_pair = None
                                        native_conf = 0.0
                                        native_last = last_native_ocr_retry.get(name, 0.0)
                                        small_max_change = _small_resource_max_change(primary_pair, prev_max)
                                        urgent_native = check_digits or small_max_change
                                        native_interval = (0.15 if urgent_native
                                                           else 0.45 if isolated_pair else 0.60)
                                        if now - native_last >= native_interval:
                                            raw_strip = checker.resource_crop(strip_index)
                                            read_key = (raw_strip.shape, prev_max, raw_strip.tobytes())
                                            cached = native_read_cache.get(name)
                                            if cached is not None and cached[0] == read_key:
                                                last_native_ocr_retry[name] = now
                                                native_pair, native_conf = cached[1]
                                            elif time.monotonic() - last_native_decode >= (
                                                RESOURCE_CRAFT_INTERVAL / 2 if urgent_native else RESOURCE_CRAFT_INTERVAL
                                            ):
                                                last_native_ocr_retry[name] = now
                                                last_native_decode = time.monotonic()
                                                with default_cuda_stream():
                                                    native_pair, native_conf = _easyocr_resource_pair(ocr, raw_strip, prev_max=prev_max)
                                                if native_pair is not None and native_conf >= 0.48:
                                                    native_read_cache[name] = (read_key, (native_pair, native_conf))
                                            if native_conf >= 0.80 and _small_resource_max_change(native_pair, prev_max):
                                                # Keep only evidence for the maximum. The next
                                                # projection supplies the current value.
                                                verified_maximums[name] = (native_pair[1], now)
                                            if isolated_pair and native_pair == isolated_pair and native_conf >= 0.62:
                                                if _small_resource_max_change(native_pair, prev_max):
                                                    confirmed_changes.add(name)
                                                    verified_maximums.pop(name, None)
                                                item[2], item[-1] = native_pair, True
                                                continue
                                            if (check_digits and native_pair is not None and native_conf >= 0.80
                                                    and native_pair[1] == prev_max):
                                                item[2] = native_pair
                                                item[-1] = ((native_pair == ov_pair and ov_conf >= 0.80)
                                                            or (native_pair == lum_pair and lum_conf >= 0.80))
                                                continue
                                            if native_pair is not None and native_conf >= 0.25:
                                                add_vote(native_pair, native_conf * 1.55, "easyocr-craft")

                                        if votes:
                                            ranked = sorted(
                                                votes.items(),
                                                key=lambda kv: kv[1] * (
                                                    1.22 if (prev_max is not None and kv[0][1] == prev_max) else 1.0
                                                ),
                                                reverse=True,
                                            )
                                            best_pair, best_raw = ranked[0]
                                            best_rank = best_raw * (
                                                1.22 if (prev_max is not None and best_pair[1] == prev_max) else 1.0
                                            )
                                            second_rank = 0.0
                                            if len(ranked) > 1:
                                                second_pair, second_raw = ranked[1]
                                                second_rank = second_raw * (
                                                    1.22 if (prev_max is not None and second_pair[1] == prev_max) else 1.0
                                                )
                                            support = len(vote_sources.get(best_pair, ()))
                                            margin = best_rank - second_rank
                                            # Reject a plausible-looking but projection-specific OCR guess.
                                            # It will be retried on a fresh frame by the existing retry path.
                                            craft_veto = (
                                                native_pair is not None
                                                and native_conf >= 0.62
                                                and native_pair != best_pair
                                            )
                                            craft_repair = (
                                                native_pair == best_pair
                                                and native_conf >= 0.48
                                                and (prev_max is None or native_pair[1] == prev_max)
                                            )
                                            needs_native = self.stats[name].needs_digit_confirmation(best_pair) or (
                                                prev_max is not None and best_pair[1] != prev_max
                                            )
                                            native_confirms = native_pair == best_pair and native_conf >= 0.62
                                            if not craft_veto and (not needs_native or native_confirms) and (
                                                (support >= 2 and best_raw >= 0.50 and margin >= 0.08)
                                                or craft_repair
                                            ):
                                                item[2] = best_pair
                                                if native_confirms and _small_resource_max_change(best_pair, prev_max):
                                                    confirmed_changes.add(name)
                                                    verified_maximums.pop(name, None)
                                                item[-1] = (
                                                    item[-1] and best_pair == primary_pair
                                                    or best_pair == native_pair and native_conf >= 0.62 and support >= 2
                                                )
                                            else:
                                                item[2] = None
                                        else:
                                            item[2] = None
                                        if (item[2] is None and isolated_pair is not None and isolated_pair[1] == prev_max
                                                and (native_conf < 0.62 or native_pair == isolated_pair)):
                                            # Keep a readable isolated value eligible for confirmation on the next frame.
                                            item[2], item[-1] = isolated_pair, False

                                readings.extend((item[0], item[2], item[3], item[-1]) for item in pending_results)
                            else:
                                for orig_i in remaining:
                                    name = strip_names[orig_i]
                                    prev_max = self.stats[name].max
                                    with default_cuda_stream():
                                        pair, confidence = _easyocr_resource_pair(ocr, scan_images[name][0], prev_max)
                                    isolated_pair = isolated.get(name)
                                    corroborated = confidence >= 0.62 and pair is not None and pair == isolated_pair
                                    if corroborated and _small_resource_max_change(pair, prev_max):
                                        confirmed_changes.add(name)
                                    if confidence < 0.48:
                                        pair = isolated_pair if isolated_pair and isolated_pair[1] == prev_max else None
                                    readings.append((name, pair, prev_max, corroborated))

                            if right_recal_frame is None:
                                right_recal_frame = reconcile_right_stack_shift(readings, cpu_frame, lower_box, now)
                            if right_recal_frame is not None:
                                readings = [item for item in readings if item[0] not in right_side_names]
                            accepted_count += publish_resource_readings(
                                readings, confirmed_changes, scan_images, now
                            )
                            if right_recal_frame is not None:
                                rebuild_checker(seed_frame=right_recal_frame)

                            recover_sides = []
                            failing_stats = set()
                            for side in ("left", "right"):
                                if side == "right" and right_recal_frame is not None:
                                    continue
                                side_names = [n for n in SIDE_ORDER[side] if n in calibrated_strips]
                                bad_names = [n for n in side_names if parse_fail_counts.get(n, 0) >= 6]
                                if bad_names and (now - last_recal_attempt[side]) >= 4.0:
                                    recover_sides.append(side)
                                    failing_stats.update(bad_names)
                            if recover_sides:
                                cal_frame = grab_union_cpu(layout["union_box"], allow_mss=True)
                                if cal_frame is not None:
                                    for side in recover_sides:
                                        last_recal_attempt[side] = now
                                        other_pitch = hint_pitch_map.get("left" if side == "right" else "right")
                                        run_side_calibration(
                                            cal_frame, side,
                                            keep_on_empty=True,
                                            force_stats=failing_stats,
                                            hint_pitch=other_pitch,
                                        )
                                    rebuild_checker(seed_frame=cal_frame)
                                    reclaim_memory(now_ts=time.monotonic(), force_vram=True, request_gc=False, trim=False)
                        elif (now - last_touch_time) >= 0.45:
                            last_touch_time = now
                            for st in checker_stats:
                                st.touch(now)

                        if resuming_hud:
                            if not layout["skills_enabled"]:
                                self.messages.put(("skills", ({}, {}, {})))
                                self.messages.put(("skill_exerted", (stop_event, {})))
                                last_sent_exerted = {}
                            self.messages.put(("game_screen", (stop_event, False)))
                            resume_pending = focus_resume_pending = False

                        publish_resource_alerts()
                        t_after_res = time.perf_counter() if track_perf else 0.0
                        publish_effect_scans(active_scans, upper_frame, upper_source, upper_box,
                                             fallback_groups, fallback, now)
                        if charm_frame is not None:
                            with default_cuda_stream():
                                views = charm_detector.detect(charm_frame)
                            if views != charm_views:
                                charm_views = views
                                self.messages.put(("charms", (stop_event, charm_views)))
                        if flask_frame is not None:
                            views = flask_detector.detect(flask_frame)
                            if views != flask_views or flask_alerts:
                                flask_views = views
                                self.messages.put(("flasks", (stop_event, flask_views)))

                        if not post_effects_trimmed and not has_active_cooldown and (active_scans or not any(
                            self._tracks_effects(g) for g in effect_scans
                        )):
                            post_effects_trimmed = True
                            reclaim_memory(now_ts=now, force_vram=True, request_gc=True, trim=True, force_trim=True)

                        if track_perf:
                            t_end = time.perf_counter()
                            wall_ms = (t_end - cycle_t0) * 1000.0
                            gpu_ms = take_thread_gpu_ms()
                            perf_mon.record_worker_cycle(
                                max(0.0, wall_ms - gpu_ms),
                                gpu_ms,
                                stages={
                                    "capture_ms": (t_after_cap - cycle_t0) * 1000.0,
                                    "checker_ms": (t_after_chk - t_after_cap) * 1000.0,
                                    "skills_ms": (t_after_skills - t_after_chk) * 1000.0,
                                    "resources_ms": (t_after_res - t_after_skills) * 1000.0,
                                    "effects_ms": (t_end - t_after_res) * 1000.0,
                                },
                            )

                        if (now - last_diag_time) >= 0.45:
                            last_diag_time = now
                            if checker.graph is not None:
                                graph_tag = "HIP-Graph" if use_rocm else "CUDA-Graph"
                            elif use_rocm:
                                graph_tag = "ROCm"
                            elif use_gpu:
                                graph_tag = "CUDA"
                            elif dml_active:
                                graph_tag = "DirectML"
                            else:
                                graph_tag = "CPU"
                            if ocr_ran and changed_indices is not None:
                                diagnostic = f"{backend_name} · {graph_tag} + {ocr_mode}: {accepted_count}/{len(changed_indices)} updated"
                            else:
                                diagnostic = f"{backend_name} · {graph_tag} idle (0 ms OCR)"
                            if diagnostic != last_diagnostic:
                                self.messages.put(("diagnostic", ("Reading the game screen.", diagnostic)))
                                last_diagnostic = diagnostic

                        if not ocr_ran and not has_active_cooldown:
                            if use_gpu and (now - last_vram_check) >= _VRAM_CHECK_INTERVAL:
                                reclaim_memory(now_ts=now, force_vram=False, request_gc=False, trim=False)
                            if (now - last_periodic_gc) >= _PERIODIC_GC_INTERVAL:
                                # Periodic live-gameplay GC collects cycles without evicting hot
                                # Tkinter/Python working-set pages (trimming is reserved for transitions).
                                reclaim_memory(now_ts=now, force_vram=False, request_gc=True, trim=False)

                        delay = max(0.0, cached_poll_delay - (time.monotonic() - started))
                        wait_for_next_hud(delay)
        except Exception as error:
            if incidents is not None:
                incidents.record("capture_backend_failed", exception=type(error).__name__)
            if perf_mon is not None:
                perf_mon.record_event("error", "Capture worker failed", **exception_details(*sys.exc_info()))
            self.messages.put(("status", "error"))
            hint = ""
            text = "Couldn’t read the game screen. Overlay stopped."
            if sys.platform != "win32" and os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland":
                hint = " (Wayland restricts global capture; run under an X11 session or XWayland.)"
                text = "Couldn’t read the game screen in this desktop session."
            self.messages.put(("log", (text, f"Capture error: {error}{hint}")))
        finally:
            if perf_mon is not None:
                perf_mon.reset_live_fps()
                perf_mon.set_active_backend("Idle", cuda_index=None, dml_index=None)
            if prev_gc_threshold is not None:
                try:
                    gc.set_threshold(*prev_gc_threshold)
                except Exception:
                    pass
            if checker is not None:
                checker.release(cuda_stream)
                checker = None
            if gpu_crnn is not None:
                gpu_crnn.release(cuda_stream)
                gpu_crnn = None
            if dml_backend is not None:
                dml_backend.release()
                dml_backend = None
            catalog_obj = getattr(self, "skill_catalog", None)
            if catalog_obj is not None and hasattr(catalog_obj, "release_gpu"):
                catalog_obj.release_gpu()
            effect_scans.clear()
            charm_detector = None
            flask_detector = None
            game_screens = None
            cpu_frame = upper_frame = full_frame = init_frame = fallback = None
            ocr = None
            if prev_stream is not None:
                try:
                    _torch.cuda.set_stream(prev_stream)
                except Exception:
                    pass
            cuda_stream = None
            prev_stream = None
            if multi_roi is not None:
                try:
                    multi_roi.release()
                except Exception:
                    pass
                multi_roi = None
            if camera is not None:
                try:
                    del camera
                except Exception:
                    pass
                camera = None
            if can_collect_here():
                gc.collect()
            else:
                self.messages.put(("gc_collect", (bool(use_gpu), True)))
            if use_gpu:
                try:
                    _torch.cuda.synchronize(device)
                    _torch.cuda.empty_cache()
                except Exception:
                    pass
            trim_process_working_set()
