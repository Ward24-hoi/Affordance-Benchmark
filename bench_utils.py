"""
Measurement functions for ALL model workers. Runs in the model's venv.

Usage in a worker (import at the top of the file, BEFORE the sys.path
cleanup in main()):

    from bench_utils import measure

    stats = measure(
        lambda: run_inference(...),   # tensor on device -> mask on CPU
        device, runs=args.runs, warmup=args.warmup, model=model,
    )
    json_stats.update(stats)

Optional in the venv: pip install nvidia-ml-py   (for GPU utilization)

What is measured
- Latency: wall-clock per call of fn(), with torch.cuda.synchronize()
  before and after. So it is the full pipeline that fn() contains (incl.
  post-processing and .cpu()), batch size 1.
    ms_mean            arithmetic mean over the runs
    ms_median          median
    ms_std             standard deviation over the runs (population, n)
    ms_p95 / ms_p99    95th / 99th percentile (only from 100 / 300 runs,
                       otherwise None: with fewer samples a percentile is
                       not meaningful)
    fps                1000 / ms_mean
- Peak VRAM: torch.cuda.max_memory_allocated() after reset = weights +
  activations. The CUDA context itself (a few hundred MB) is NOT included.
- GPU util: mean/max of NVML samples (every 20 ms) during the timed runs.
  Coarse measure: NVML reports the % of time a kernel was active, and the
  driver only refreshes it every ~0.1-1 s, so short runs give few distinct
  samples.
- FLOPs: torch.utils.flop_counter (PyTorch >= 2.1). Counts a multiply-add
  as 2 FLOPs (papers that use thop/fvcore often report MACs under the name
  "FLOPs", i.e. half of this number). Only known ops (conv, matmul,
  attention) are counted; custom CUDA ops (e.g. deformable attention in
  RT-DETR/Mask2Former) are NOT counted -> lower bound. With older torch
  (e.g. AffKernel: 2.0.1) flops_g is simply None.
- inference_mode: True (default) runs fn() under torch.inference_mode();
  False uses torch.no_grad(), for models that cannot handle inference
  tensors.

The benchmark app (app.py) re-computes mean / median / std / P95 over the
per-image latencies of a whole dataset, so these per-worker statistics only
describe the repeated runs on a single image.
"""

import threading
import time

import numpy as np
import torch


# ============================================================
# GPU UTILIZATION (NVML)
# ============================================================

class GpuSampler:
    """Samples GPU utilization (%) in a background thread."""

    def __init__(self, interval=0.02):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = None
        self._nvml = None
        self._handle = None

        if torch.cuda.is_available():
            try:
                import pynvml
                pynvml.nvmlInit()
                # Note: with CUDA_VISIBLE_DEVICES the NVML index can differ
                # from the CUDA index.
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(
                    torch.cuda.current_device()
                )
                self._nvml = pynvml
            except Exception:
                self._nvml = None
                self._handle = None

    def _loop(self):
        while not self._stop.is_set():
            try:
                rates = self._nvml.nvmlDeviceGetUtilizationRates(
                    self._handle
                )
                self.samples.append(float(rates.gpu))
            except Exception:
                break
            time.sleep(self.interval)

    def __enter__(self):
        if self._handle is not None:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def summary(self):
        if not self.samples:
            return None, None
        return float(np.mean(self.samples)), float(np.max(self.samples))


# ============================================================
# PARAMETERS AND FLOPS
# ============================================================

def count_params(model):
    """Number of parameters in millions (all parameters)."""

    if model is None:
        return None

    try:
        return sum(p.numel() for p in model.parameters()) / 1e6
    except Exception:
        return None


def count_flops(fn):
    """GFLOPs (multiply-add = 2) for one call of fn(). None if it fails.

    Only torch ops are counted, so a model whose forward runs through
    torch.compile or a custom CUDA kernel reports a lower number than it
    really costs. The value is a diagnostic, not a published figure.
    """

    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        print("[WARN] FLOP counting unavailable: torch.utils.flop_counter missing")
        return None

    try:
        with FlopCounterMode(display=False) as counter:
            fn()
        total = counter.get_total_flops() / 1e9

        if total == 0:
            # AffNet-style models return their outputs through torchvision's
            # post-processing, which runs under no_grad; the counter then sees
            # nothing. A second attempt with gradients enabled still counts
            # the conv/linear ops and costs one extra forward pass.
            try:
                with torch.enable_grad(), FlopCounterMode(display=False) as c2:
                    fn()
                total = c2.get_total_flops() / 1e9
            except Exception:
                pass

        if total == 0:
            print(
                "[WARN] FLOP counting saw no torch ops in this forward pass "
                "(custom kernel or compiled path); reporting None instead of 0."
            )
            return None

        return total
    except Exception as error:
        print(f"[WARN] FLOP counting failed: {error}")
        return None


# ============================================================
# MAIN FUNCTION
# ============================================================

def release_memory():
    """Give the cache back to the driver and restart the VRAM peak counter.

    empty_cache() alone often leaves the reserved blocks in place, which is
    why a peak measured after the FLOP pass stayed far too high.
    """
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    try:
        torch.cuda.memory._record_memory_history(enabled=None)
    except Exception:
        pass
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.reset_accumulated_memory_stats()


def measure(fn, device, runs=200, warmup=20, model=None, flops=True,
            inference_mode=True, flop_fn=None):
    """
    Measure latency, VRAM, GPU util, params and FLOPs of fn().

    Returns a dict with ms_mean, ms_median (= ms_p50), ms_std, ms_min,
    ms_max, ms_p95, ms_p99, fps, vram_peak_mb, vram_reserved_mb,
    gpu_util_mean, gpu_util_max, params_m, flops_g, gpu_name.
    """

    runs = int(runs)
    warmup = int(warmup)
    cuda = device.type == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize()

    stats = {
        "runs": runs,
        "warmup": warmup,
        "batch_size": 1,
        "timing": "wall-clock, cuda-synchronized",
        "torch": torch.__version__,
        "hardware": "GPU" if cuda else "CPU",
        "gpu_name": torch.cuda.get_device_name() if cuda else None,
        "params_m": count_params(model),
        "inference_mode": bool(inference_mode),
    }

    grad_ctx = torch.inference_mode() if inference_mode else torch.no_grad()

    # FLOPs once, before the timing, and OUTSIDE the no-grad context:
    # FlopCounterMode sees no torch ops at all under inference_mode, which
    # made every FLOPs column empty.
    if flops:
        # Only the real call is counted: the same tensor the timed runs use.
        # flop_fn lets a worker hand in the same computation without
        # inference_mode, for models where the counter sees nothing inside it.
        stats["flops_g"] = count_flops(flop_fn or fn)

        if stats["flops_g"] is None:
            # Some models (Mask R-CNN with torchvision post-processing) run
            # under inference_mode, where FlopCounterMode sees no ops at all.
            # Recount the same fn on the same input with no_grad: identical
            # computation, visible to the counter. No invented tensor.
            def counted():
                with torch.no_grad():
                    return fn()

            stats["flops_g"] = count_flops(counted)

        if stats["flops_g"] is None:
            # No invented input size: FLOPs depend on the image, so counting
            # on a placeholder tensor would not describe this model's real
            # inference. Leaving it empty with the reason is the honest option.
            stats["flops_note"] = (
                "not counted: this model's environment has no "
                "torch.utils.flop_counter (needs torch 2.1 or newer)"
            )
            print(f"[WARN] FLOPs {stats['flops_note']}.")

    else:
        stats["flops_g"] = None

    # The FLOP measurement ran forward passes of its own. Throw that memory
    # back before the warm-up, so the VRAM peak belongs to the timed runs.
    if flops and cuda:
        release_memory()
        # The FLOP passes are bigger than a timed run (they keep the graph),
        # so the peak they leave behind is not the inference peak. Reset it
        # once more right before the timed loop, after a synchronised sync.
        torch.cuda.synchronize()

    with grad_ctx:

        for _ in range(warmup):
            fn()

        sync()

        if cuda:
            release_memory()

        times = []

        with GpuSampler() as gpu:

            for _ in range(runs):
                sync()
                start = time.perf_counter()
                fn()
                sync()
                times.append((time.perf_counter() - start) * 1000.0)

        util_mean, util_max = gpu.summary()

    times = np.asarray(times, dtype=np.float64)
    p50 = float(np.percentile(times, 50))

    stats.update({
        "ms_mean": float(times.mean()),
        "ms_median": p50,
        "ms_p50": p50,
        "ms_std": float(times.std()),
        "ms_min": float(times.min()),
        "ms_max": float(times.max()),
        "ms_p95": float(np.percentile(times, 95)) if runs >= 100 else None,
        "ms_p99": float(np.percentile(times, 99)) if runs >= 300 else None,
        # Keep the measured request distribution so a multi-image upload can
        # report pooled percentiles instead of averaging per-image percentiles.
        "latency_samples_ms": times.tolist(),
        "fps": float(1000.0 / times.mean()),
        # Backwards compatibility with existing app code.
        "inference_ms": float(times.mean()),
        "vram_peak_mb": (
            torch.cuda.max_memory_allocated() / 2**20 if cuda else None
        ),
        "vram_reserved_mb": (
            torch.cuda.max_memory_reserved() / 2**20 if cuda else None
        ),
        "gpu_util_mean": util_mean,
        "gpu_util_max": util_max,
    })

    print(
        f"[BENCH] mean {stats['ms_mean']:.2f} ms | "
        f"median {stats['ms_median']:.2f} | std {stats['ms_std']:.2f} | "
        f"p95 {stats['ms_p95']} | fps {stats['fps']:.1f} | "
        f"VRAM {stats['vram_peak_mb']} MB | util {util_mean}"
    )

    return stats
