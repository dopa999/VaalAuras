"""CUDA and ROCm/HIP-accelerated EasyOCR recognition and resource strip calibration."""

import copy
import math
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from va_config import SIDE_ORDER
from va_perf_monitor import add_thread_gpu_ms, is_perf_tracking_active
from va_resources import RESOURCE_WHITE_LEVEL, RESOURCE_WHITE_RADIUS, _bind_hud_labels, _parse_number_pair

class _GraphSafeBiLstm(torch.nn.Module):
    """Wraps EasyOCR's BidirectionalLSTM without calling flatten_parameters() inside CUDA Graph capture."""

    def __init__(self, bilstm):
        super().__init__()
        self.rnn = bilstm.rnn
        self.linear = bilstm.linear
        with torch.inference_mode(False):
            self.rnn.flatten_parameters()

    def forward(self, x):
        recurrent, _ = self.rnn(x)
        return self.linear(recurrent)


def _replace_bilstm_for_cuda_graph(module):
    """Recursively replaces EasyOCR BidirectionalLSTM layers with CUDA-Graph-safe wrappers."""
    for name, child in list(module.named_children()):
        if hasattr(child, "rnn") and hasattr(child, "linear") and isinstance(child.rnn, torch.nn.LSTM):
            setattr(module, name, _GraphSafeBiLstm(child))
        else:
            _replace_bilstm_for_cuda_graph(child)


class _EagerFp16CrnnWrapper(torch.nn.Module):
    """Run the ROCm CRNN in FP16 and return FP32 logits."""

    def __init__(self, fp16_model):
        super().__init__()
        self.model = fp16_model

    def forward(self, x, text=None):
        return self.model(x.to(dtype=torch.float16), text).float()


class _CudaGraphCrnnModule(torch.nn.Module):
    """Dispatches CUDA CRNN batches to static CUDA Graph buckets with transparent fallback for wide inputs."""

    def __init__(
        self,
        fallback_model,
        graph_model,
        buckets,
        pool,
        *,
        img_h=64,
        max_bucket_w=256,
        graph_dtype=torch.float16,
    ):
        super().__init__()
        self.fallback_model = fallback_model
        self.graph_model = graph_model
        self._buckets = dict(buckets)
        self._pool = pool
        self.img_h = int(img_h)
        self.max_bucket_w = int(max_bucket_w)
        self.graph_dtype = graph_dtype
        self._width_buckets = sorted({wk for _bk, wk in self._buckets})
        self._batch_buckets_by_w = {
            wk: sorted(bk for bk, w_val in self._buckets if w_val == wk)
            for wk in self._width_buckets
        }
        self._max_batch_by_w = {wk: bks[-1] for wk, bks in self._batch_buckets_by_w.items()}

    def _select_width_bucket(self, width):
        for wk in self._width_buckets:
            if width <= wk:
                return wk
        return None

    def _select_batch_bucket(self, width_bucket, batch_size):
        for bk in self._batch_buckets_by_w[width_bucket]:
            if batch_size <= bk:
                return bk
        return self._max_batch_by_w[width_bucket]

    def _replay_chunk(self, chunk, wk, steps):
        take = int(chunk.shape[0])
        w = int(chunk.shape[3])
        bk = self._select_batch_bucket(wk, take)
        graph, sx, _st, so = self._buckets[(bk, wk)]
        sx[:take, :, :, :w].copy_(chunk)
        if w < wk:
            sx[:take, :, :, w:wk].copy_(chunk[:, :, :, w - 1 : w])
        if take < bk:
            sx[take:bk].zero_()
        graph.replay()
        return so[:take, :steps]

    def forward(self, x, text=None):
        if not self._buckets or x.ndim != 4:
            return self.fallback_model(x, text)
        b, c, h, w = int(x.shape[0]), int(x.shape[1]), int(x.shape[2]), int(x.shape[3])
        if b <= 0 or c != 1 or h != self.img_h or w < 8 or w > self.max_bucket_w:
            return self.fallback_model(x, text)
        wk = self._select_width_bucket(w)
        if wk is None:
            return self.fallback_model(x, text)
        steps = max(1, (w // 4) - 1)
        max_bk = self._max_batch_by_w[wk]
        with torch.no_grad():
            if b <= max_bk:
                return self._replay_chunk(x, wk, steps)
            chunks = []
            for start in range(0, b, max_bk):
                part = self._replay_chunk(x[start : start + max_bk], wk, steps)
                chunks.append(part.clone())
            return torch.cat(chunks, dim=0)

    def release(self):
        for entry in self._buckets.values():
            graph = entry[0]
            reset = getattr(graph, "reset", None)
            if callable(reset):
                try:
                    reset()
                except Exception:
                    pass
        self._buckets.clear()
        self._pool = None
        self.graph_model = None


class _GpuCrnnReader:
    """Runs EasyOCR's CRNN on CUDA or ROCm/HIP GPU with static graphs, blocking sync, and batched VFX recovery."""

    def __init__(self, ocr, device, allowlist="0123456789,./|\\ "):
        self.device = device
        self.use_cuda = device.type == "cuda"
        self.use_rocm = self.use_cuda and bool(getattr(getattr(torch, "version", None), "hip", None))
        self.use_directml = False
        self.use_cuda_graphs = False
        self.enabled = False
        self.infer_dtype = torch.float32
        self._use_antialias = True
        self._sync_event = None
        self._graph_source_model = None
        self._cuda_graph_module = None
        try:
            model = getattr(ocr, "recognizer", None)
            converter = getattr(ocr, "converter", None)
            if model is None or converter is None:
                return
            if hasattr(model, "module"):
                model = model.module
            model.eval()
            self.model = model
            self.use_directml = bool(getattr(model, "is_directml", False))
            chars = list(converter.character)
            allow_set = set(allowlist)
            valid_indices = [0] + [i for i in range(1, len(chars)) if chars[i] in allow_set]
            self.allow_indices = torch.tensor(valid_indices, dtype=torch.long, device=device)
            self.allow_chars = [chars[i] for i in valid_indices]
            detected_h = int(getattr(ocr, "imgH", 64))
            self.img_h = detected_h
            if not self.use_directml:
                for candidate_h in (detected_h, 64, 32):
                    try:
                        with torch.inference_mode():
                            dummy_img = torch.zeros((1, 1, candidate_h, 128), dtype=torch.float32, device=device)
                            dummy_txt = torch.zeros((1, 26), dtype=torch.long, device=device)
                            _ = self.model(dummy_img, dummy_txt)
                        self.img_h = candidate_h
                        break
                    except Exception:
                        continue

            try:
                with torch.inference_mode():
                    probe = torch.zeros((1, 1, 16, 32), dtype=torch.float32, device=device)
                    _ = F.interpolate(probe, size=(self.img_h, 64), mode="bicubic", align_corners=False, antialias=True)
                self._use_antialias = True
            except Exception:
                self._use_antialias = False

            if self.use_cuda:
                # Avoid torch.cuda.Event destructors (~CUDAEvent) on Windows CUDA/WDDM;
                # synchronous .cpu() reads in _read_output drain the stream safely.
                self._sync_event = None
                try:
                    with torch.inference_mode(False):
                        for m in model.modules():
                            if isinstance(m, torch.nn.LSTM):
                                m.flatten_parameters()
                        fp32_model = copy.deepcopy(model).eval()
                        self._try_fuse_conv_bn(fp32_model)
                        for m in fp32_model.modules():
                            if isinstance(m, torch.nn.LSTM):
                                m.flatten_parameters()
                    tf32_active = (not self.use_rocm) and bool(
                        getattr(torch.backends.cudnn, "allow_tf32", False)
                        or getattr(torch.backends.cuda.matmul, "allow_tf32", False)
                    )
                    max_tol = 5e-2 if tf32_active else 1e-4
                    mean_tol = 5e-3 if tf32_active else 1e-4
                    with torch.inference_mode():
                        ok = True
                        for b, w in ((1, 128), (2, 96), (3, 192)):
                            d_img = torch.randn((b, 1, self.img_h, w), dtype=torch.float32, device=device)
                            d_txt = torch.zeros((b, 26), dtype=torch.long, device=device)
                            ref = model(d_img, d_txt)
                            got = fp32_model(d_img, d_txt)
                            diff = (got - ref).abs()
                            if (
                                got.shape != ref.shape
                                or not torch.isfinite(got).all()
                                or diff.max().item() >= max_tol
                                or diff.mean().item() >= mean_tol
                            ):
                                ok = False
                                break
                        if not ok:
                            raise ValueError("FP32 fusion parity mismatch")
                    self._graph_source_model = None
                    fp32_model = self._try_optimize_crnn(fp32_model, device)
                    active_model = fp32_model
                    # On AMD ROCm (RDNA / CDNA / Vega, gfx9xx+), try parity-verified eager FP16 CRNN
                    # for faster memory-bound inference without fragile HIP Graph capture overhead.
                    if self.use_rocm:
                        active_model = self._try_rocm_eager_fp16(fp32_model, device)
                    self.model = active_model
                    # Share the verified CRNN with EasyOCR so GPU does not hold two
                    # separate copies of the recognizer weights in VRAM and host memory.
                    try:
                        orig_rec = getattr(ocr, "recognizer", None)
                        if orig_rec is not None:
                            if hasattr(orig_rec, "module"):
                                orig_rec.module = active_model
                            else:
                                ocr.recognizer = active_model
                    except Exception:
                        pass
                except Exception:
                    self._graph_source_model = None
                    self.model = model

            self.bgr_weights_f32 = torch.tensor([0.114, 0.587, 0.299], dtype=torch.float32, device=device)
            self.bgr_norm_weights = torch.tensor(
                [[0.114 / 127.5], [0.587 / 127.5], [0.299 / 127.5]],
                dtype=torch.float32,
                device=device,
            )
            self.max_batch = 48
            self.max_w = 512
            self._flat_buf = torch.empty(
                self.max_batch * self.img_h * self.max_w, dtype=torch.float32, device=device
            )
            self._idx_cpu_buf = torch.zeros(self.max_batch, dtype=torch.long)
            self._idx_buf = torch.zeros(self.max_batch, dtype=torch.long, device=device)
            self._num_cpu_buf = None
            self._dim_cache = {}
            self._corridor_cache = {}
            self.text_for_pred = torch.zeros((self.max_batch, 26), dtype=torch.long, device=device)
            self.enabled = True
        except Exception:
            self.enabled = False

    @staticmethod
    def _try_fuse_conv_bn(module):
        """Fuses Conv2d + BatchNorm2d pairs in eval mode to halve feature-extractor kernel dispatches."""
        try:
            fuse_fn = torch.nn.utils.fusion.fuse_conv_bn_eval
        except AttributeError:
            return
        for mod in module.modules():
            if isinstance(mod, torch.nn.Sequential):
                items = list(mod._modules.items())
                for k in range(len(items) - 1):
                    n1, m1 = items[k]
                    n2, m2 = items[k + 1]
                    if isinstance(m1, torch.nn.Conv2d) and isinstance(m2, torch.nn.BatchNorm2d):
                        try:
                            mod._modules[n1] = fuse_fn(m1, m2)
                            mod._modules[n2] = torch.nn.Identity()
                        except Exception:
                            pass
            for c_name, b_name in (("conv1", "bn1"), ("conv2", "bn2"), ("conv0_1", "bn0_1"), ("conv0_2", "bn0_2")):
                c_mod = getattr(mod, c_name, None)
                b_mod = getattr(mod, b_name, None)
                if isinstance(c_mod, torch.nn.Conv2d) and isinstance(b_mod, torch.nn.BatchNorm2d):
                    try:
                        setattr(mod, c_name, fuse_fn(c_mod, b_mod))
                        setattr(mod, b_name, torch.nn.Identity())
                    except Exception:
                        pass

    def _try_optimize_crnn(self, fp32_model, device):
        """Ensure eager FP32 CRNN LSTM weights stay contiguous (avoiding frozen JIT RNN compaction)."""
        # Freezing a traced CRNN splits cuDNN/MIOpen LSTM weights out of a single contiguous buffer,
        # triggering per-call weight compaction warnings and instability across dynamic widths.
        with torch.inference_mode(False):
            for m in fp32_model.modules():
                if isinstance(m, torch.nn.LSTM):
                    try:
                        m.flatten_parameters()
                    except Exception:
                        pass
        return fp32_model

    def _try_rocm_eager_fp16(self, fp32_model, device):
        """Promote a fused ROCm CRNN to eager FP16 on gfx9xx+ when output parity matches FP32."""
        try:
            major, _minor = torch.cuda.get_device_capability(device)
        except Exception:
            major = 0
        if major < 9:
            return fp32_model
        try:
            with torch.inference_mode(False):
                fp16_model = copy.deepcopy(fp32_model).to(device=device, dtype=torch.float16).eval()
                for m in fp16_model.modules():
                    if isinstance(m, torch.nn.LSTM):
                        try:
                            m.flatten_parameters()
                        except Exception:
                            pass
            wrapper = _EagerFp16CrnnWrapper(fp16_model).eval()
            with torch.inference_mode():
                for b, w in ((1, 128), (2, 96), (3, 192)):
                    d_img = torch.randn((b, 1, self.img_h, w), dtype=torch.float32, device=device).clamp_(-1.0, 1.0)
                    d_txt = torch.zeros((b, 26), dtype=torch.long, device=device)
                    ref = fp32_model(d_img, d_txt).float()
                    got = wrapper(d_img, d_txt)
                    diff = (got - ref).abs()
                    if (
                        got.shape != ref.shape
                        or not torch.isfinite(got).all()
                        or diff.mean().item() >= 0.05
                    ):
                        return fp32_model
            self.infer_dtype = torch.float16
            return wrapper
        except Exception:
            return fp32_model

    def _get_target_w(self, sh, sw):
        key = (sh, sw)
        cached = self._dim_cache.get(key)
        if cached is not None:
            return cached
        tw = max(16, min(768, int(math.ceil(sw * (self.img_h / max(1, sh))))))
        if len(self._dim_cache) >= 256:
            self._dim_cache.clear()
        self._dim_cache[key] = tw
        return tw

    def _get_batch_buf(self, batch_size, target_w):
        need_grow = batch_size > self.max_batch or target_w > self.max_w
        if need_grow:
            with torch.inference_mode(False):
                if batch_size > self.max_batch:
                    self.max_batch = batch_size
                    self._idx_cpu_buf = torch.zeros(self.max_batch, dtype=torch.long)
                    self._idx_buf = torch.zeros(self.max_batch, dtype=torch.long, device=self.device)
                    self.text_for_pred = torch.zeros((self.max_batch, 26), dtype=torch.long, device=self.device)
                if target_w > self.max_w:
                    self.max_w = target_w
                self._flat_buf = torch.empty(
                    self.max_batch * self.img_h * self.max_w, dtype=torch.float32, device=self.device
                )
        return self._flat_buf[: batch_size * self.img_h * target_w].view(batch_size, 1, self.img_h, target_w)

    def _resize_bicubic(self, tensor_4d, tw):
        if not self.use_cuda:
            arr = tensor_4d.numpy()
            b, _c, sh, sw = arr.shape
            interp = cv2.INTER_AREA if (self.img_h < sh and tw < sw) else cv2.INTER_CUBIC
            out = np.empty((b, 1, self.img_h, tw), dtype=np.float32)
            for idx in range(b):
                out[idx, 0] = cv2.resize(arr[idx, 0], (tw, self.img_h), interpolation=interp)
            np.clip(out, -1.0, 1.0, out=out)
            return torch.from_numpy(out)
        if self._use_antialias:
            return F.interpolate(
                tensor_4d, size=(self.img_h, tw), mode="bicubic", align_corners=False, antialias=True
            ).clamp_(-1.0, 1.0)
        return F.interpolate(
            tensor_4d, size=(self.img_h, tw), mode="bicubic", align_corners=False
        ).clamp_(-1.0, 1.0)

    def _decode_packed_sequences(self, packed_seqs):
        results = []
        allow_chars = self.allow_chars
        for seq_idx, seq_probs in packed_seqs:
            out = []
            sum_p = 0.0
            min_p = 1.0
            cnt = 0
            prev = 0
            for t, idx in enumerate(seq_idx):
                if idx != 0 and idx != prev:
                    out.append(allow_chars[idx])
                    p = seq_probs[t] * 0.001
                    sum_p += p
                    if p < min_p:
                        min_p = p
                    cnt += 1
                prev = idx
            if cnt == 0:
                results.append(("", 0.0))
            else:
                conf = 0.5 * min_p + 0.5 * (sum_p / cnt)
                results.append(("".join(out), conf))
        return results

    def _run_and_decode(self, buf, batch_size):
        track = self.use_cuda and is_perf_tracking_active()
        t0 = time.perf_counter() if track else 0.0
        preds = self.model(buf, self.text_for_pred[:batch_size])
        probs_sub = F.softmax(preds, dim=2).index_select(2, self.allow_indices)
        max_p, max_i = probs_sub.max(dim=2)
        packed = torch.stack((max_i, (max_p * 1000.0).to(torch.int64)), dim=1)
        out = self._read_output(packed)
        if track:
            add_thread_gpu_ms((time.perf_counter() - t0) * 1000.0)
        return self._decode_packed_sequences(out.tolist())

    def _read_output(self, tensor):
        # A blocking event lets the worker sleep while GPU work drains.
        if self._sync_event is not None:
            self._sync_event.record()
            self._sync_event.synchronize()
        return tensor.cpu()

    def recognize_number_images(self, images):
        """Read pre-isolated grayscale rows in one CUDA batch with EasyOCR confidence."""
        ratios = [image.shape[1] / image.shape[0] for image in images]
        max_resized = max(self.img_h, *(int(self.img_h * ratio) for ratio in ratios))
        width = ((max_resized + 15) // 16) * 16
        n_imgs = len(images)
        if self.use_cuda:
            if (self._num_cpu_buf is None or self._num_cpu_buf.shape[0] < n_imgs
                    or self._num_cpu_buf.shape[3] < width):
                with torch.inference_mode(False):
                    # Use pageable CPU staging (no pin_memory=True) to prevent
                    # CachingHostAllocator free() crashes on CUDA teardown/reallocation.
                    self._num_cpu_buf = torch.empty(
                        (max(8, n_imgs), 1, self.img_h, max(256, width)),
                        dtype=torch.uint8,
                    )
            host_view = self._num_cpu_buf[:n_imgs, :, :, :width]
            packed = host_view.numpy()
        else:
            packed = np.empty((n_imgs, 1, self.img_h, width), dtype=np.uint8)
            host_view = torch.from_numpy(packed)
        for row, (image, ratio) in enumerate(zip(images, ratios)):
            resized_width = max(1, int(self.img_h * ratio))
            resized = cv2.resize(image, (resized_width, self.img_h), interpolation=cv2.INTER_LINEAR)
            packed[row, 0, :, :resized_width] = resized
            if resized_width < width:
                packed[row, 0, :, resized_width:] = resized[:, -1:]

        buffer = self._get_batch_buf(n_imgs, width)
        track = self.use_cuda and is_perf_tracking_active()
        t0 = time.perf_counter() if track else 0.0
        buffer.copy_(host_view, non_blocking=False)
        buffer.div_(255.0).sub_(0.5).div_(0.5)
        logits = self.model(buffer, self.text_for_pred[:n_imgs])
        probabilities, tokens = logits.index_select(2, self.allow_indices).softmax(dim=2).max(dim=2)
        nonblank = tokens.ne(0)
        lengths = nonblank.sum(dim=1)
        log_probabilities = probabilities.clamp_min(1e-30).log().masked_fill(~nonblank, 0)
        confidence = (log_probabilities.sum(dim=1) * (2 / lengths.clamp_min(1).sqrt())).exp()
        confidence.masked_fill_(lengths == 0, 0)

        # Bring back tokens and one score per row, without moving the full logits to the CPU.
        decoded = torch.cat((tokens.to(confidence.dtype), confidence[:, None]), dim=1)
        rows = self._read_output(decoded).tolist()
        if track:
            add_thread_gpu_ms((time.perf_counter() - t0) * 1000.0)
        return [
            ("".join(self.allow_chars[int(token)] for index, token in enumerate(row[:-1])
                     if token and (index == 0 or token != row[index - 1])), row[-1])
            for row in rows
        ]

    def _get_corridor_mask(self, sh, sw, corridor, corridor_margin=0.52):
        """Builds a cached soft spatial mask around the remembered glyph corridor to suppress numbers beneath."""
        if corridor is None:
            return None
        yc, glyph_h, x0, x1, locked = corridor
        key = (sh, sw, round(yc, 1), round(glyph_h, 1), round(x0, 1), round(x1, 1), bool(locked), round(corridor_margin, 2))
        cached = self._corridor_cache.get(key)
        if cached is not None:
            return cached

        ys = torch.arange(sh, dtype=torch.float32, device=self.device).unsqueeze(1)
        xs = torch.arange(sw, dtype=torch.float32, device=self.device).unsqueeze(0)

        half_h = max(5.0, glyph_h * (corridor_margin if locked else max(0.70, corridor_margin + 0.16)))
        fade_y = max(1.2, glyph_h * (0.12 if locked else 0.22))
        dy = (ys - yc).abs()
        mask_y = torch.clamp(1.0 - (dy - half_h) / fade_y, 0.0, 1.0)

        pad_x_left = max(12.0, glyph_h * (1.35 if locked else 1.65))
        pad_x_right = max(5.0, glyph_h * (0.55 if locked else 0.85))
        fade_x = max(3.0, glyph_h * 0.30)
        dx_left = torch.clamp((x0 - pad_x_left) - xs, min=0.0)
        dx_right = torch.clamp(xs - (x1 + pad_x_right), min=0.0)
        dx = torch.maximum(dx_left, dx_right)
        mask_x = torch.clamp(1.0 - dx / fade_x, 0.0, 1.0)

        mask = (mask_y * mask_x).contiguous()
        if len(self._corridor_cache) > 128:
            self._corridor_cache.clear()
        self._corridor_cache[key] = mask
        return mask

    @staticmethod
    def _active_x_bounds_from_col_sig(col_sig, sh, sw):
        """Computes tight active horizontal digit span [tx0, tx1] from a 1D column max projection."""
        if sw <= 20:
            return 0, sw
        cmax = float(col_sig.max())
        if cmax <= 18.0:
            return 0, sw
        thr = max(18.0, cmax * 0.24)
        idx = np.flatnonzero(col_sig > col_sig.dtype.type(thr))
        if idx.size == 0:
            return 0, sw
        tx0 = int(idx[0])
        tx1 = int(idx[-1]) + 1
        pad = max(3, int(round(sh * 0.25)))
        tx0 = max(0, tx0 - pad)
        tx1 = min(sw, tx1 + pad)
        min_w = min(sw, max(16, int(round(sh * 1.35))))
        if (tx1 - tx0) < min_w:
            tx0 = max(0, tx1 - min_w)
            if (tx1 - tx0) < min_w:
                tx1 = min(sw, tx0 + min_w)
        if (tx1 - tx0) >= sw - 2:
            return 0, sw
        return tx0, tx1

    def _gpu_active_x_bounds_batch(self, sig_list, dims_list):
        """Computes tight horizontal bounds for multiple strips with ONE single GPU->CPU sync."""
        n = len(sig_list)
        if n == 0:
            return []
        max_sw = max((sw for _, sw in dims_list), default=0)
        if max_sw <= 20:
            return [(0, sw) for _, sw in dims_list]
        packed = torch.zeros((n, max_sw), dtype=torch.float32, device=self.device)
        for j, (sig_2d, (sh, sw)) in enumerate(zip(sig_list, dims_list)):
            if sig_2d is not None and sh > 0 and sw > 20:
                packed[j, :sw] = sig_2d.amax(dim=0)
        col_sigs = self._read_output(packed).numpy()
        return [
            self._active_x_bounds_from_col_sig(col_sigs[j, :sw], sh, sw) if (sh > 0 and sw > 0) else (0, sw)
            for j, (sh, sw) in enumerate(dims_list)
        ]

    def _gpu_active_x_bounds(self, sig_2d, sh, sw):
        """Computes tight active horizontal digit span [tx0, tx1] on GPU before CRNN resizing."""
        if sw <= 20:
            return 0, sw
        col_sig = self._read_output(sig_2d.amax(dim=0)).numpy()
        return self._active_x_bounds_from_col_sig(col_sig, sh, sw)

    @staticmethod
    def _enclosed_outline_mask_gpu(dark_bin_4d, radius=6):
        """Pure-GPU directional enclosure check (zero CPU sync): keeps white strokes bounded by dark outlines."""
        r = max(2, int(radius))
        h = int(dark_bin_4d.shape[2])
        w = int(dark_bin_4d.shape[3])
        pad_h = F.pad(dark_bin_4d, (r, r, 0, 0), value=0.0)
        dil_h = F.max_pool2d(pad_h, kernel_size=(1, r + 1), stride=1)
        has_left = dil_h[:, :, :, :w]
        has_right = dil_h[:, :, :, r : r + w]
        pad_v = F.pad(dark_bin_4d, (0, 0, r, r), value=0.0)
        dil_v = F.max_pool2d(pad_v, kernel_size=(r + 1, 1), stride=1)
        has_up = dil_v[:, :, :h, :]
        has_down = dil_v[:, :, r : r + h, :]
        return ((has_left * has_right) + (has_up * has_down)).clamp_(0.0, 1.0)[0, 0]

    def _compute_stroke_and_lum(self, bgr_f32, chroma_reject=1.15, halo_weight=0.45):
        """Extract white HUD strokes with a local dark outline."""
        lum = bgr_f32 @ self.bgr_weights_f32
        min_c = bgr_f32.amin(dim=-1)
        max_c = bgr_f32.amax(dim=-1)
        chroma = max_c - min_c

        # Reject colored portals/skills/ground effects before any spatial filtering
        white_core = (min_c - chroma_reject * chroma).clamp_(0.0, 255.0)

        # Test luminance separately so saturated effects cannot pass as dark outlines.
        dark_val = 0.55 * max_c + 0.45 * lum
        local_min_w = -F.max_pool2d(
            (-white_core).unsqueeze(0).unsqueeze(0), kernel_size=5, stride=1, padding=2
        ).squeeze(0).squeeze(0)
        local_min_dark = -F.max_pool2d(
            (-dark_val).unsqueeze(0).unsqueeze(0), kernel_size=5, stride=1, padding=2
        ).squeeze(0).squeeze(0)
        effective_min = torch.maximum(local_min_w, local_min_dark * 0.72)
        local_max_w = F.max_pool2d(
            white_core.unsqueeze(0).unsqueeze(0), kernel_size=5, stride=1, padding=2
        ).squeeze(0).squeeze(0)

        bg_wt = (~((dark_val < 95.0) & (local_max_w > 110.0)) & ~((white_core > 155.0) & (effective_min < 65.0))).to(torch.float32)
        wt_mean = F.avg_pool2d(
            bg_wt.unsqueeze(0).unsqueeze(0), kernel_size=(13, 27), stride=1, padding=(6, 13), count_include_pad=False
        ).squeeze(0).squeeze(0)
        val_mean = F.avg_pool2d(
            (white_core * bg_wt).unsqueeze(0).unsqueeze(0), kernel_size=(13, 27), stride=1, padding=(6, 13), count_include_pad=False
        ).squeeze(0).squeeze(0)
        w_bg = torch.where(wt_mean > 0.02, val_mean / wt_mean.clamp(min=0.02), white_core)

        # Local RGB decontamination: white overlay strokes brighten B/G/R by
        # a common alpha even when the underlying effect is strongly coloured.
        rgb_masked = (bgr_f32 * bg_wt.unsqueeze(-1)).permute(2, 0, 1).unsqueeze(0)
        rgb_mean = F.avg_pool2d(
            rgb_masked, kernel_size=(13, 27), stride=1, padding=(6, 13), count_include_pad=False
        ).squeeze(0).permute(1, 2, 0)
        rgb_bg = rgb_mean / wt_mean.unsqueeze(-1).clamp(min=0.02)
        headroom = 255.0 - rgb_bg
        valid_channels = headroom > 24.0
        alpha_channels = ((bgr_f32 - rgb_bg) / headroom.clamp(min=12.0)).clamp(0.0, 1.0)
        valid_count = valid_channels.sum(dim=-1)
        alpha_mean = (alpha_channels * valid_channels.to(alpha_channels.dtype)).sum(dim=-1) / valid_count.clamp(min=1)
        alpha_low = torch.where(valid_channels, alpha_channels, 1.0).amin(dim=-1)
        alpha_high = torch.where(valid_channels, alpha_channels, 0.0).amax(dim=-1)
        alpha_spread = torch.where(valid_count >= 2, alpha_high - alpha_low, 0.0)
        alpha_agreement = torch.where(
            valid_count >= 2,
            (1.0 - alpha_spread * (1.0 / 0.35)).clamp(0.0, 1.0),
            torch.full_like(alpha_mean, 0.55),
        )
        text_context = ((local_max_w > 110.0) & (effective_min < 68.0)).to(alpha_mean.dtype)
        white_alpha = alpha_mean * alpha_agreement * text_context * 255.0
        alpha_local_min = -F.max_pool2d(
            (-white_alpha).unsqueeze(0).unsqueeze(0), kernel_size=5, stride=1, padding=2
        ).squeeze(0).squeeze(0)
        alpha_halo = ((white_alpha - alpha_local_min) * (1.0 / 42.0)).clamp_(0.05, 1.0)
        alpha_outline_gate = ((76.0 - torch.maximum(alpha_local_min, local_min_dark * 0.72)) * (1.0 / 54.0)).clamp_(0.08, 1.0)
        alpha_signal = white_alpha * alpha_halo * alpha_outline_gate

        halo_factor = ((white_core - local_min_w) * (1.0 / 42.0)).clamp_(0.05, 1.0)
        dark_outline_gate = ((76.0 - effective_min) * (1.0 / 54.0)).clamp_(0.08, 1.0)
        outline_boost = ((72.0 - effective_min) * (local_max_w * (1.0 / 255.0))).clamp_(0.0, 255.0)

        stroke = (white_core - 0.88 * w_bg + 0.65 * outline_boost).clamp_(0.0, 255.0) * (
            halo_factor * dark_outline_gate
        )
        # Smooth GPU-only white-flash suppression (zero host sync): erases open white outside dark outlines.
        white_bg_frac = (white_core > 180.0).to(torch.float32).mean()
        is_white_bg = ((white_bg_frac - 0.25) * 6.0).clamp(0.0, 1.0)
        encl = self._enclosed_outline_mask_gpu(
            (dark_val < 120.0).to(torch.float32).unsqueeze(0).unsqueeze(0),
            radius=max(5, int(round(int(bgr_f32.shape[0]) * 0.28))),
        )
        bg_gate = 1.0 - is_white_bg * (1.0 - encl)
        stroke = stroke * bg_gate
        alpha_signal = alpha_signal * bg_gate

        nearby_white = F.max_pool2d(
            min_c[None, None], kernel_size=2 * RESOURCE_WHITE_RADIUS + 1, stride=1, padding=RESOURCE_WHITE_RADIUS
        )[0, 0]
        support = nearby_white >= RESOURCE_WHITE_LEVEL
        stroke = torch.maximum(stroke, alpha_signal) * support
        return stroke, lum * support, white_core * support, halo_factor, alpha_signal * support, dark_outline_gate

    def _compute_overlay_pair(self, bgr_f32, sh, sw, corridor_mask=None, chroma_reject=0.68, halo_weight=0.45, bounds=None):
        """Returns (ov_norm, lum_norm, fallback_input) tightly trimmed horizontally in [-1, 1] for CRNN."""
        stroke, lum, white, _halo, alpha_signal, dark_gate = self._compute_stroke_and_lum(
            bgr_f32, chroma_reject=chroma_reject, halo_weight=halo_weight
        )
        stroke_masked = stroke * corridor_mask if corridor_mask is not None else stroke
        lum_masked = lum * corridor_mask if corridor_mask is not None else lum
        tx0, tx1 = self._gpu_active_x_bounds(stroke_masked, sh, sw) if bounds is None else bounds
        stroke_c = stroke_masked[:, tx0:tx1]
        lum_c = lum_masked[:, tx0:tx1]
        s_max = stroke_c.max().clamp(min=24.0)
        ov_norm = (stroke_c * (2.0 / s_max) - 1.0).clamp_(-1.0, 1.0)
        lum_norm = (lum_c * (1.0 / 127.5) - 1.0).clamp_(-1.0, 1.0)
        fallback_input = (stroke, white, alpha_signal, dark_gate, corridor_mask, tx0, tx1)
        return ov_norm, lum_norm, fallback_input

    def recognize_packed(self, gpu_strips, changed_indices, strip_dims, corridors=None, chroma_reject=0.68, corridor_margin=0.52, halo_weight=0.45, stream=None, *, fallback_inputs=None):
        """Returns ([(ov_text, ov_conf), ...], [(lum_text, lum_conf), ...]) with batched single-sync GPU bounds."""
        if not self.enabled or not changed_indices:
            return [], []
        n_items = len(changed_indices)
        for j, orig_i in enumerate(changed_indices):
            self._idx_cpu_buf[j] = orig_i
        if gpu_strips.device == self.device:
            self._idx_buf[:n_items].copy_(self._idx_cpu_buf[:n_items])
            sel_bgr = gpu_strips.index_select(0, self._idx_buf[:n_items])[:, :, :, :3].to(torch.float32)
        else:
            sel_bgr = gpu_strips.index_select(0, self._idx_cpu_buf[:n_items])[:, :, :, :3].to(
                device=self.device, dtype=torch.float32
            )

        # Prepare all strips on the GPU before synchronizing with the CPU.
        prepared = []
        sig_list = []
        dims_list = []
        for j, orig_i in enumerate(changed_indices):
            sh, sw = strip_dims[orig_i]
            dims_list.append((sh, sw))
            if sh <= 0 or sw <= 0:
                prepared.append(None)
                sig_list.append(None)
                continue
            corridor = corridors[orig_i] if (corridors is not None and orig_i < len(corridors)) else None
            cmask = self._get_corridor_mask(sh, sw, corridor, corridor_margin)
            stroke, lum, white, _halo, alpha_signal, dark_gate = self._compute_stroke_and_lum(
                sel_bgr[j, :sh, :sw], chroma_reject=chroma_reject, halo_weight=halo_weight
            )
            stroke_masked = stroke * cmask if cmask is not None else stroke
            lum_masked = lum * cmask if cmask is not None else lum
            prepared.append((stroke, white, alpha_signal, dark_gate, cmask, stroke_masked, lum_masked))
            sig_list.append(stroke_masked)

        # Transfer column projections in one batch.
        bounds_list = self._gpu_active_x_bounds_batch(sig_list, dims_list)

        crops = []
        tws = []
        for j, orig_i in enumerate(changed_indices):
            entry = prepared[j]
            sh, sw = dims_list[j]
            if entry is None:
                crops.append(None)
                tws.append(16)
                continue
            stroke, white, alpha_signal, dark_gate, cmask, stroke_masked, lum_masked = entry
            tx0, tx1 = bounds_list[j]
            stroke_c = stroke_masked[:, tx0:tx1]
            lum_c = lum_masked[:, tx0:tx1]
            s_max = stroke_c.max().clamp(min=24.0)
            ov_norm = (stroke_c * (2.0 / s_max) - 1.0).clamp_(-1.0, 1.0)
            lum_norm = (lum_c * (1.0 / 127.5) - 1.0).clamp_(-1.0, 1.0)
            if fallback_inputs is not None:
                fallback_inputs[orig_i] = (stroke, white, alpha_signal, dark_gate, cmask, tx0, tx1)
            stacked = torch.stack((ov_norm, lum_norm, -ov_norm, -lum_norm), dim=0).unsqueeze(1)
            tw_j = self._get_target_w(sh, max(1, tx1 - tx0))
            crops.append(stacked)
            tws.append(tw_j)

        target_w = max(tws, default=64)
        total_b = n_items * 4
        buf = self._get_batch_buf(total_b, target_w)
        for j, stacked in enumerate(crops):
            base = j * 4
            tw_j = tws[j]
            if stacked is None:
                buf[base : base + 4].fill_(-1.0)
                continue
            resized = self._resize_bicubic(stacked, tw_j)
            buf[base : base + 4, :, :, :tw_j].copy_(resized)
            if tw_j < target_w:
                buf[base : base + 4, :, :, tw_j:target_w].copy_(resized[:, :, :, tw_j - 1 : tw_j])

        decoded = self._run_and_decode(buf, total_b)
        overlay_best = []
        luminance_best = []
        for j in range(n_items):
            base = j * 4
            # Keep the higher-confidence polarity for each independent signal.
            overlay_best.append(max((decoded[base], decoded[base + 2]), key=lambda item: item[1]))
            luminance_best.append(max((decoded[base + 1], decoded[base + 3]), key=lambda item: item[1]))
        return overlay_best, luminance_best

    def recognize_bright_fallback_batch(self, gpu_strips, orig_indices, strip_dims, corridors=None, chroma_reject=0.68, corridor_margin=0.52, *, fallback_inputs=None):
        """Runs 6 spatially-masked overlay-isolation projections per uncertain strip in 1 tightly cropped GPU batch."""
        if not self.enabled or not orig_indices:
            return []
        n_items = len(orig_indices)
        if fallback_inputs is None:
            fallback_inputs = {}

        def znorm(t, min_std, mask=None, neutral_fill=-1.0):
            if mask is not None:
                t = t * mask
            std, mean = torch.std_mean(t, unbiased=False)
            scale = (std * 2.4).clamp(min=min_std)
            out = ((t - mean) / scale).clamp_(-1.0, 1.0)
            if mask is not None:
                out = out * mask + neutral_fill * (1.0 - mask)
            return out

        # Precompute any uncached foreground signals first, then sync missing bounds in ONE batch.
        resolved = []
        need_bounds_pos = []
        need_bounds_sigs = []
        need_bounds_dims = []
        for orig_i in orig_indices:
            sh, sw = strip_dims[orig_i]
            if sh <= 0 or sw <= 0:
                resolved.append(None)
                continue
            prepared = fallback_inputs.get(orig_i)
            if prepared is None:
                corridor = corridors[orig_i] if (corridors is not None and orig_i < len(corridors)) else None
                cmask = self._get_corridor_mask(sh, sw, corridor, corridor_margin)
                bgr = gpu_strips[orig_i, :sh, :sw, :3].to(device=self.device, dtype=torch.float32)
                stroke, _, white, _, alpha_signal, dark_gate = self._compute_stroke_and_lum(
                    bgr, chroma_reject=chroma_reject
                )
                masked_stroke = stroke * cmask if cmask is not None else stroke
                need_bounds_pos.append(len(resolved))
                need_bounds_sigs.append(masked_stroke)
                need_bounds_dims.append((sh, sw))
                resolved.append([stroke, white, alpha_signal, dark_gate, cmask, 0, sw])
            else:
                resolved.append(list(prepared))

        if need_bounds_sigs:
            computed_bounds = self._gpu_active_x_bounds_batch(need_bounds_sigs, need_bounds_dims)
            for pos, (tx0, tx1) in zip(need_bounds_pos, computed_bounds):
                resolved[pos][5] = tx0
                resolved[pos][6] = tx1

        crops = []
        tws = []
        for orig_i, entry in zip(orig_indices, resolved):
            sh, sw = strip_dims[orig_i]
            if entry is None:
                crops.append(None)
                tws.append(16)
                continue
            stroke, white, alpha_signal, dark_gate, cmask, tx0, tx1 = entry
            high_white = ((white - 190.0) * (255.0 / 50.0)).clamp_(0.0, 255.0)
            if cmask is not None:
                high_white = high_white * cmask
            w_bg = F.avg_pool2d(
                white.unsqueeze(0).unsqueeze(0), kernel_size=(13, 27), stride=1, padding=(6, 13), count_include_pad=False
            ).squeeze(0).squeeze(0)

            p0 = znorm(stroke, 12.0, cmask)[:, tx0:tx1]
            p1 = znorm(alpha_signal, 8.0, cmask)[:, tx0:tx1]
            p2_hw = (high_white * (2.0 / 255.0) - 1.0).clamp_(-1.0, 1.0)[:, tx0:tx1]
            p2_bg = znorm((white - 0.80 * w_bg) * dark_gate, 14.0, cmask)[:, tx0:tx1]
            p2 = torch.where(high_white.amax() >= 40.0, p2_hw, p2_bg)
            p3 = -p0
            p4 = -p1
            p5 = -p2
            stacked = torch.stack((p0, p1, p2, p3, p4, p5), dim=0).unsqueeze(1)
            crops.append(stacked)
            tws.append(self._get_target_w(sh, max(1, tx1 - tx0)))

        target_w = max(tws, default=64)
        total_b = n_items * 6
        buf = self._get_batch_buf(total_b, target_w)
        for j, stacked in enumerate(crops):
            base = j * 6
            tw_j = tws[j]
            if stacked is None:
                buf[base : base + 6].fill_(-1.0)
                continue
            resized = self._resize_bicubic(stacked, tw_j)
            buf[base : base + 6, :, :, :tw_j].copy_(resized)
            if tw_j < target_w:
                buf[base : base + 6, :, :, tw_j:target_w].copy_(resized[:, :, :, tw_j - 1 : tw_j])

        return self._run_and_decode(buf, total_b)

    def recognize_bright_fallback(self, gpu_strips, orig_i, strip_dims):
        """Single-strip wrapper returning decoded candidate strings for bright VFX fallback."""
        return [text for text, _conf in self.recognize_bright_fallback_batch(gpu_strips, [orig_i], strip_dims)]

    def recognize_batch(self, bgr_crops):
        """Takes a list of GPU uint8 (H, W, 3) BGR tensors and returns decoded text strings."""
        if not self.enabled or not bgr_crops:
            return []
        batch_size = len(bgr_crops)
        tws = [self._get_target_w(int(c.shape[0]), int(c.shape[1])) for c in bgr_crops]
        target_w = max(tws, default=64)
        buf = self._get_batch_buf(batch_size, target_w)

        with torch.inference_mode():
            for j, crop_bgr in enumerate(bgr_crops):
                sh, sw = int(crop_bgr.shape[0]), int(crop_bgr.shape[1])
                tw_j = tws[j]
                if sh <= 0 or sw <= 0:
                    buf[j : j + 1].fill_(-1.0)
                    continue
                norm = (crop_bgr.to(torch.float32) @ self.bgr_norm_weights).squeeze(-1).sub_(1.0)
                resized = self._resize_bicubic(norm.unsqueeze(0).unsqueeze(0), tw_j)
                buf[j : j + 1, :, :, :tw_j].copy_(resized)
                if tw_j < target_w:
                    buf[j : j + 1, :, :, tw_j:target_w].copy_(resized[:, :, :, tw_j - 1 : tw_j])
            decoded = self._run_and_decode(buf, batch_size)
        return [text for text, _conf in decoded]

    def _decode_gpu_candidates(self, stroke, lum, boxes):
        """Decodes a list of (x0, y0, x1, y1) sub-boxes purely on GPU using batched overlay + bright projections."""
        if not boxes:
            return []
        h, w = int(stroke.shape[0]), int(stroke.shape[1])
        crops = []
        tws = []
        proj_per_box = 6
        for x0, y0, x1, y1 in boxes:
            iy0 = max(0, min(h - 1, int(math.floor(y0))))
            iy1 = max(iy0 + 1, min(h, int(math.ceil(y1))))
            ix0 = max(0, min(w - 1, int(math.floor(x0))))
            ix1 = max(ix0 + 1, min(w, int(math.ceil(x1))))
            sh = iy1 - iy0
            sw = ix1 - ix0
            st_c = stroke[iy0:iy1, ix0:ix1]
            lu_c = lum[iy0:iy1, ix0:ix1]
            smax = st_c.max().clamp(min=24.0)
            p_ov = (st_c * (2.0 / smax) - 1.0).clamp_(-1.0, 1.0)
            p_lum = (lu_c * (1.0 / 127.5) - 1.0).clamp_(-1.0, 1.0)
            std, mean = torch.std_mean(st_c, unbiased=False)
            scale = (std * 2.2).clamp(min=12.0)
            p_zn = ((st_c - mean) / scale).clamp_(-1.0, 1.0)
            stacked = torch.stack((p_ov, p_lum, p_zn, -p_ov, -p_lum, -p_zn), dim=0).unsqueeze(1)
            crops.append(stacked)
            tws.append(self._get_target_w(sh, sw))

        target_w = max(tws, default=64)
        total_b = len(crops) * proj_per_box
        buf = self._get_batch_buf(total_b, target_w)
        for j, stacked in enumerate(crops):
            base = j * proj_per_box
            tw_j = tws[j]
            resized = self._resize_bicubic(stacked, tw_j)
            buf[base : base + proj_per_box, :, :, :tw_j].copy_(resized)
            if tw_j < target_w:
                buf[base : base + proj_per_box, :, :, tw_j:target_w].copy_(resized[:, :, :, tw_j - 1 : tw_j])

        decoded = self._run_and_decode(buf, total_b)
        grouped = []
        for j in range(len(boxes)):
            base = j * proj_per_box
            grouped.append(decoded[base : base + proj_per_box])
        return grouped

    def calibrate_side_gpu(
        self,
        bgr_np,
        side,
        rel_zone,
        union_size,
        anchor_memory=None,
        abs_zone=None,
        scale=(1.0, 1.0),
        prev_max_map=None,
        hint_pitch=None,
        chroma_reject=0.68,
        halo_weight=0.45,
        use_anchor_prior=True,
        visible_stats=None,
        labels=(),
    ):
        """
        Pure-GPU HUD row detector + batched CRNN verifier + geometric row extrapolation.
        Replaces CRAFT overhead with GPU overlay foreground projection, keeping CPU usage near zero alongside PoE2.
        Returns (readings, strips, glyph_boxes, halo_scores, measured_pitch).
        """
        if not self.enabled or bgr_np is None or bgr_np.size == 0:
            return {}, {}, {}, {}, hint_pitch

        h, w = int(bgr_np.shape[0]), int(bgr_np.shape[1])
        expected = tuple(name for name in SIDE_ORDER[side]
                         if name != "darkness" or any(label.name == name for label in labels))
        sx, sy = scale
        zx0, zy0, zx1, zy1 = rel_zone
        uw, uh = union_size

        bgr_t = torch.from_numpy(np.ascontiguousarray(bgr_np[:, :, :3])).to(device=self.device, dtype=torch.float32)
        stroke, lum, white_core, halo_factor, _alpha_signal, _dark_gate = self._compute_stroke_and_lum(
            bgr_t, chroma_reject=chroma_reject, halo_weight=halo_weight
        )

        smax = float(stroke.max().item())
        if smax <= 20.0:
            return {}, {}, {}, {}, hint_pitch

        pix_thr = max(22.0, min(68.0, smax * 0.15))
        active = stroke > pix_thr
        row_cnt = active.sum(dim=1).tolist()

        # 1. Extract clean horizontal HUD text bands from GPU row projection
        raw_ybands = []
        in_band = False
        y_start = 0
        for y, cnt in enumerate(row_cnt):
            if cnt >= 3 and not in_band:
                in_band = True
                y_start = y
            elif cnt < 3 and in_band:
                in_band = False
                raw_ybands.append((y_start, y))
        if in_band:
            raw_ybands.append((y_start, h))

        max_band_h = max(32, int(round(h * 0.26)))
        merged_ybands = []
        for by0, by1 in raw_ybands:
            if merged_ybands and (by0 - merged_ybands[-1][1]) <= 1 and (by1 - merged_ybands[-1][0]) <= max_band_h:
                merged_ybands[-1] = (merged_ybands[-1][0], by1)
            else:
                merged_ybands.append((by0, by1))

        # 2. Segment words along X inside each band via morphological closing on GPU
        row_segments = []
        for by0, by1 in merged_ybands:
            bh_raw = by1 - by0
            if bh_raw < 5 or bh_raw > max_band_h:
                continue
            py0 = max(0, by0 - 1)
            py1 = min(h, by1 + 1)
            bh = max(5.0, float(bh_raw))
            col_mask = active[py0:py1].any(dim=0).to(torch.float32).view(1, 1, -1)
            r_gap = max(2, min(6, int(round(bh * 0.35))))
            k = 2 * r_gap + 1
            dil = F.max_pool1d(col_mask, kernel_size=k, stride=1, padding=r_gap)
            closed = (-F.max_pool1d(-dil, kernel_size=k, stride=1, padding=r_gap)).squeeze() > 0.5
            col_flags = closed.tolist()

            segs = []
            in_seg = False
            sx_start = 0
            min_seg_w = max(10, int(round(bh * 0.9)))
            for x, flag in enumerate(col_flags):
                if flag and not in_seg:
                    in_seg = True
                    sx_start = x
                elif not flag and in_seg:
                    in_seg = False
                    if (x - sx_start) >= min_seg_w:
                        segs.append((sx_start, x))
            if in_seg and (w - sx_start) >= min_seg_w:
                segs.append((sx_start, w))
            if not segs:
                continue

            # Merge narrow intra-number gaps (e.g. '2,520 / 2,520') without merging the distant left label ('Rage'/'Spirit')
            merge_gap = max(8, int(round(bh * 1.10)))
            merged_segs = [segs[0]]
            for sx0_s, sx1_s in segs[1:]:
                if (sx0_s - merged_segs[-1][1]) <= merge_gap:
                    merged_segs[-1] = (merged_segs[-1][0], sx1_s)
                else:
                    merged_segs.append((sx0_s, sx1_s))

            # Candidate number boxes (prioritize rightmost segments in row, keep at most 2)
            right_cands = merged_segs[-2:] if len(merged_segs) >= 2 else merged_segs
            left_label_box = merged_segs[0] if len(merged_segs) >= 2 else None
            row_segments.append({
                "py0": py0,
                "py1": py1,
                "bh": bh,
                "yc": (by0 + by1) * 0.5,
                "cands": right_cands,
                "left_box": left_label_box,
            })

        # Flatten candidate boxes for 1 single batched GPU CRNN decode
        flat_boxes = []
        flat_meta = []
        for r_idx, row in enumerate(row_segments):
            bh = row["bh"]
            pad_x = max(5, int(round(bh * 0.55)))
            pad_y = max(2, int(round(bh * 0.25)))
            for seg_x0, seg_x1 in row["cands"]:
                cx0 = max(0, seg_x0 - pad_x)
                cy0 = max(0, row["py0"] - pad_y)
                cx1 = min(w, seg_x1 + pad_x)
                cy1 = min(h, row["py1"] + pad_y)
                flat_boxes.append((cx0, cy0, cx1, cy1))
                flat_meta.append((r_idx, seg_x0, seg_x1))

        if not flat_boxes:
            return {}, {}, {}, {}, hint_pitch

        decoded_groups = self._decode_gpu_candidates(stroke, lum, flat_boxes)

        row_best = {}
        for g_idx, candidates_text in enumerate(decoded_groups):
            r_idx, seg_x0, seg_x1 = flat_meta[g_idx]
            row = row_segments[r_idx]
            bh = row["bh"]
            pair_votes = {}
            for projection_idx, (txt, conf) in enumerate(candidates_text):
                p = _parse_number_pair(txt)
                if p is None:
                    continue
                entry = pair_votes.setdefault(p, {"weight": 0.0, "support": 0, "peak": 0.0})
                entry["weight"] += max(0.0, float(conf))
                entry["support"] += 1
                entry["peak"] = max(entry["peak"], float(conf))

            if not pair_votes:
                continue
            ranked_pairs = sorted(
                pair_votes.items(),
                key=lambda item: (item[1]["weight"] + 0.12 * max(0, item[1]["support"] - 1),
                                  item[1]["support"], item[1]["peak"]),
                reverse=True,
            )
            best_pair, best_vote = ranked_pairs[0]
            # Most one-frame VFX mistakes are projection-specific. Require
            # agreement, or an unusually confident single-view read.
            if best_vote["support"] < 2 and best_vote["peak"] < 0.90:
                continue
            best_conf = best_vote["weight"] / max(1, best_vote["support"])

            patch_w = white_core[row["py0"]:row["py1"], seg_x0:seg_x1]
            patch_h = halo_factor[row["py0"]:row["py1"], seg_x0:seg_x1]
            fg_score = float(
                (torch.quantile(patch_w.reshape(-1), 0.90) / 255.0) * (0.45 + 0.55 * patch_h.mean())
            ) if patch_w.numel() > 0 else 0.5

            prev_row = row_best.get(r_idx)
            cand_score = fg_score * 2.0 + best_conf
            if prev_row is None or cand_score > prev_row["rank"]:
                lx1_guard = None
                if row["left_box"] is not None and row["left_box"][1] < seg_x0 - 2:
                    lx1_guard = float(row["left_box"][1])
                row_best[r_idx] = {
                    "r_idx": r_idx,
                    "yc": row["yc"],
                    "xc": (seg_x0 + seg_x1) * 0.5,
                    "bh": bh,
                    "pair": best_pair,
                    "box": (float(seg_x0), float(row["py0"]), float(seg_x1), float(row["py1"])),
                    "x1": float(seg_x1),
                    "fg_score": fg_score,
                    "conf": best_conf,
                    "rank": cand_score,
                    "left_box": row["left_box"],
                    "lx1_guard": lx1_guard,
                }

        all_blocks = sorted(row_best.values(), key=lambda b: b["yc"])
        if not all_blocks:
            return {}, {}, {}, {}, hint_pitch

        # 3. Cluster blocks along the consensus right-aligned HUD column edge
        tol_x = max(18.0, max((b["bh"] for b in all_blocks), default=12.0) * 2.0)
        best_cluster = all_blocks
        best_cluster_score = -1.0
        for seed in all_blocks:
            cl = [b for b in all_blocks if abs(b["x1"] - seed["x1"]) <= tol_x]
            sc = sum(b["fg_score"] + 0.6 for b in cl) + (0.8 * len(cl))
            if sc > best_cluster_score:
                best_cluster_score = sc
                best_cluster = cl
        hud_blocks = sorted(best_cluster, key=lambda b: b["yc"])

        # Measure HUD inter-row pitch cleanly (reject wild outliers)
        diffs = [
            hud_blocks[k + 1]["yc"] - hud_blocks[k]["yc"]
            for k in range(len(hud_blocks) - 1)
        ]
        mean_bh = sum(b["bh"] for b in hud_blocks) / len(hud_blocks)
        valid_diffs = [d for d in diffs if mean_bh * 1.15 <= d <= mean_bh * 3.0]
        if valid_diffs:
            valid_diffs.sort()
            measured_pitch = float(valid_diffs[len(valid_diffs) // 2])
        elif hint_pitch is not None and mean_bh * 1.15 <= hint_pitch <= mean_bh * 3.0:
            measured_pitch = float(hint_pitch)
        else:
            measured_pitch = max(12.0, mean_bh * 1.85)

        named, used_blocks = _bind_hud_labels(hud_blocks, labels, expected)
        reserved = {label.name for label in labels}
        assigned_idx = {expected.index(name): hud_blocks[k] for name, k in named.items()}

        # Spatial anchors apply only to rows without a recognized label.
        if use_anchor_prior and anchor_memory is not None and abs_zone is not None:
            for slot_i, name in enumerate(expected):
                if name in reserved:
                    continue
                anchor = anchor_memory.get_zone_anchor(name, abs_zone, sx, sy)
                if anchor is None:
                    continue
                p_max = prev_max_map.get(name) if prev_max_map else None
                best_k = None
                best_sc = -1.0
                for k, blk in enumerate(hud_blocks):
                    if k in used_blocks:
                        continue
                    dy = abs(blk["yc"] - anchor["yc"])
                    dx = abs(blk["xc"] - anchor["xc"])
                    dy_limit = (
                        max(18.0, anchor["glyph_h"] * 1.35)
                        if anchor.get("reference", False)
                        else max(10.0, anchor["glyph_h"] * 0.90)
                    )
                    if dy > dy_limit:
                        continue
                    h_ratio = max(blk["bh"], anchor["glyph_h"]) / max(1.0, min(blk["bh"], anchor["glyph_h"]))
                    if anchor["locked"] and h_ratio > 1.75:
                        continue
                    sc = max(0.0, 2.5 - dy / max(5.0, anchor["glyph_h"] * 0.6)) + max(0.0, 1.0 - dx / max(36.0, anchor["glyph_h"] * 3.0))
                    if p_max is not None and blk["pair"][1] == p_max:
                        sc += 1.2
                    if sc > best_sc:
                        best_sc = sc
                        best_k = k
                if best_k is not None:
                    assigned_idx[slot_i] = hud_blocks[best_k]
                    used_blocks.add(best_k)

        # Pitch-consistent sequential mapping along remaining HUD stack blocks
        remaining_k = [k for k in range(len(hud_blocks)) if k not in used_blocks]
        if remaining_k:
            if assigned_idx:
                ref_slot, ref_blk = next(iter(assigned_idx.items()))
                for k in remaining_k:
                    blk = hud_blocks[k]
                    est_slot = int(round(ref_slot + (blk["yc"] - ref_blk["yc"]) / max(8.0, measured_pitch)))
                    if 0 <= est_slot < len(expected) and est_slot not in assigned_idx and expected[est_slot] not in reserved:
                        assigned_idx[est_slot] = blk
                        used_blocks.add(k)
            else:
                # Top-to-bottom sequential assignment: account for gaps (~2*pitch) & unparsed top row (e.g. obscured Mana 0/0)
                first_yc = hud_blocks[remaining_k[0]]["yc"]
                has_unparsed_above = any(
                    (first_yc - rs["yc"]) >= measured_pitch * 0.65 and (first_yc - rs["yc"]) <= measured_pitch * 1.45
                    for rs in row_segments
                )
                best_mapping = None
                best_map_score = -1.0
                max_start = 1 if len(remaining_k) < len(expected) else 0
                for start_slot in range(max_start + 1):
                    slot_cursor = start_slot
                    prev_yc = None
                    mapping = []
                    sc_map = 0.25 if (start_slot == 1 and has_unparsed_above) else 0.0
                    for k in remaining_k:
                        blk = hud_blocks[k]
                        if prev_yc is not None and (blk["yc"] - prev_yc) > measured_pitch * 1.65:
                            slot_cursor += 1
                        if slot_cursor < len(expected):
                            sname = expected[slot_cursor]
                            mapping.append((slot_cursor, k, blk))
                            p_max = prev_max_map.get(sname) if prev_max_map else None
                            if p_max is not None and blk["pair"][1] == p_max:
                                sc_map += 2.0
                            slot_cursor += 1
                            prev_yc = blk["yc"]
                    if len(mapping) == len(remaining_k) and sc_map > best_map_score:
                        best_map_score = sc_map
                        best_mapping = mapping
                if best_mapping is None:
                    best_mapping = [(idx_s, k, hud_blocks[k]) for idx_s, k in enumerate(remaining_k) if idx_s < len(expected)]
                for slot_s, k, blk in best_mapping:
                    if expected[slot_s] in reserved:
                        continue
                    assigned_idx[slot_s] = blk
                    used_blocks.add(k)

        # 5. Pure-GPU Geometric Extrapolation Rescue for missing slots (e.g. Rage 0/44 right below Spirit 35/130)
        if not labels and assigned_idx and len(assigned_idx) < len(expected):
            ref_slot, ref_blk = next(iter(assigned_idx.items()))
            x1_col = sum(b["x1"] for b in assigned_idx.values()) / len(assigned_idx)
            col_bh = sum(b["bh"] for b in assigned_idx.values()) / len(assigned_idx)
            for slot_i, name in enumerate(expected):
                if slot_i in assigned_idx:
                    continue
                if visible_stats is not None and name not in visible_stats:
                    continue
                yc_pred = ref_blk["yc"] + (slot_i - ref_slot) * measured_pitch
                if yc_pred < 2.0 or yc_pred > h - 3.0:
                    continue
                rx0 = max(0, int(round(x1_col - max(48.0, col_bh * 4.8))))
                rx1 = min(w, int(round(x1_col + max(6.0, col_bh * 0.6))))
                ry0 = max(0, int(round(yc_pred - col_bh * 0.85)))
                ry1 = min(h, int(round(yc_pred + col_bh * 0.85)))
                if (ry1 - ry0) < 6 or (rx1 - rx0) < 16:
                    continue

                # Measure GPU dark-halo foreground energy in right-aligned glyph core
                r_active = active[ry0:ry1, max(rx0, int(round(x1_col - max(34.0, col_bh * 3.8)))):rx1]
                if int(r_active.sum().item()) < 8:
                    continue

                # Tighten row vertical span around peak horizontal stroke density
                row_dens = r_active.sum(dim=1).tolist()
                nz_rows = [y_loc for y_loc, cnt in enumerate(row_dens) if cnt >= 2]
                if nz_rows:
                    tight_y0 = max(0, ry0 + nz_rows[0] - 1)
                    tight_y1 = min(h, ry0 + nz_rows[-1] + 2)
                    if (tight_y1 - tight_y0) > col_bh * 1.9:
                        # Trim to densest cluster near yc_pred
                        tight_y0 = max(0, int(round(yc_pred - col_bh * 0.68)))
                        tight_y1 = min(h, int(round(yc_pred + col_bh * 0.68)))
                else:
                    tight_y0, tight_y1 = ry0, ry1

                # Find tight active digit columns inside [tight_y0:tight_y1, rx0:rx1] avoiding left label
                gap_split_x = int(round(x1_col - max(36.0, col_bh * 4.2)))
                seg_x0 = max(rx0, gap_split_x)
                seg_x1 = min(w, int(round(x1_col + 2)))
                if (seg_x1 - seg_x0) < 12:
                    continue

                p_max = prev_max_map.get(name) if prev_max_map else None
                cand_dec = self._decode_gpu_candidates(
                    stroke, lum, [(max(0, seg_x0 - 4), max(0, tight_y0 - 2), min(w, seg_x1 + 4), min(h, tight_y1 + 2))],
                )[0]
                rescued_pair = None
                rescued_conf = 0.0
                for txt, conf in cand_dec:
                    p = _parse_number_pair(txt, prev_max=p_max)
                    if p is not None and conf > rescued_conf:
                        rescued_pair = p
                        rescued_conf = conf

                # Refine with previous known max OR register active stroke box for live monitoring if prev_max exists
                patch_w = white_core[tight_y0:tight_y1, seg_x0:seg_x1]
                patch_h = halo_factor[tight_y0:tight_y1, seg_x0:seg_x1]
                fg_score = float(
                    (torch.quantile(patch_w.reshape(-1), 0.90) / 255.0) * (0.45 + 0.55 * patch_h.mean())
                ) if patch_w.numel() > 0 else 0.0

                if rescued_pair is not None or (p_max is not None and fg_score >= 0.35):
                    assigned_idx[slot_i] = {
                        "r_idx": -1,
                        "yc": (tight_y0 + tight_y1) * 0.5,
                        "xc": (seg_x0 + seg_x1) * 0.5,
                        "bh": max(6.0, float(tight_y1 - tight_y0)),
                        "pair": rescued_pair,  # None allowed if prev_max existed & GPU stroke confirmed
                        "box": (float(seg_x0), float(tight_y0), float(seg_x1), float(tight_y1)),
                        "x1": float(seg_x1),
                        "fg_score": max(0.35, fg_score),
                        "conf": rescued_conf,
                        "rank": 1.0,
                        "left_box": None,
                        "lx1_guard": None,
                    }

        # 6. Build output maps, including zero-capacity rows for live reads.
        strips = {}
        readings = {}
        glyph_boxes = {}
        halo_scores = {}
        raw_boxes = []
        for slot_i, name in enumerate(expected):
            blk = assigned_idx.get(slot_i)
            if blk is None:
                continue
            pair = blk["pair"]
            if pair is not None:
                readings[name] = pair
            halo_scores[name] = blk["fg_score"]
            bx0, by0, bx1, by1 = blk["box"]
            glyph_boxes[name] = (zx0 + bx0, zy0 + by0, zx0 + bx1, zy0 + by1)
            bh = max(8.0, by1 - by0)
            pad_x_left = max(12, int(round(bh * 1.35)))
            pad_x_right = max(6, int(round(bh * 0.55)))
            pad_y = max(2, int(round(bh * 0.25)))
            sx0 = zx0 if pair == (0, 0) else max(zx0, min(zx1 - 4, zx0 + int(round(bx0)) - pad_x_left))
            if blk.get("lx1_guard") is not None:
                sx0 = max(sx0, zx0 + int(round(blk["lx1_guard"])) + 3)
            sy0 = max(zy0, min(zy1 - 4, zy0 + int(round(by0)) - pad_y))
            sx1 = max(sx0 + 4, min(zx1, uw, zx0 + int(round(bx1)) + pad_x_right))
            sy1 = max(sy0 + 4, min(zy1, uh, zy0 + int(round(by1)) + pad_y))
            raw_boxes.append([name, blk["yc"], sy0, sy1, sx0, sx1])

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
        return readings, strips, glyph_boxes, halo_scores, measured_pitch

    def build_graphs(self, stream):
        """Static CUDA/HIP Graph CRNN capture is disabled in favor of eager fused CRNN for stability."""
        self._graph_source_model = None
        return False

    def release(self, stream=None):
        """Synchronizes and frees GPU tensors and CUDA Graphs before shutdown."""
        if self.use_cuda:
            try:
                if stream is not None:
                    stream.synchronize()
                torch.cuda.synchronize(self.device)
            except Exception:
                pass
        if self._cuda_graph_module is not None:
            self._cuda_graph_module.release()
            self._cuda_graph_module = None
        self._graph_source_model = None
        self.use_cuda_graphs = False
        self._sync_event = None
        self._flat_buf = None
        self._idx_cpu_buf = None
        self._idx_buf = None
        self._num_cpu_buf = None
        self._dim_cache.clear()
        self._corridor_cache.clear()
        self.text_for_pred = None
        self.bgr_weights_f32 = None
        self.bgr_norm_weights = None
        self.allow_indices = None
        self.model = None
        self.enabled = False
