"""Standardised computer-metrics launcher (outside the workers).

Usage (done for you by the dashboard):
    <model python> perf_probe.py <worker.py> [worker arguments...]

It runs the unchanged worker in the model's own Python environment, but swaps
bench_utils.measure for a standardised one:

  * latency    = GPU time spent INSIDE the model, measured with CUDA events
                 around the outermost call of the model's forward /
                 test_forward / get_intermediate_layers / forward_features.
                 Preprocessing, postprocessing, resizing, CPU copies and
                 text embedding (API or local SentenceTransformer) are NOT
                 counted. Same definition for every model.
  * throughput = 1000 / mean model-only latency (batch size 1)
  * peak VRAM  = torch.cuda.max_memory_allocated() during the timed runs
                 (same definition for every model)
  * params / FLOPs = taken from the original bench_utils.measure (a quick
                 3-run pass), so those numbers stay exactly what you had.

Hook tiers (reported in "latency_scope_detail" / "hook_tier"):
  1. the module the worker hands to measure(model=...)
  2. if that never fires: every sub-module of it
  3. if that never fires either: wall time of the whole pipeline, labelled
     "End-to-end (hooks did not fire)" instead of silently reporting it as
     model-only.

The standardised numbers are also merged into the worker's --out-json file
after the worker finishes, so they survive workers that copy only some keys
out of the measure() result (e.g. the AffNet worker).
"""
from __future__ import annotations

import json
import os
import runpy
import sys
import time

WRAPPED_METHODS = ("forward", "test_forward", "get_intermediate_layers", "forward_features")

# Everything the standardised measurement produced; merged into --out-json.
LAST: dict = {}


class _Recorder:
    """Records (start, end) CUDA events of the outermost model call only."""

    def __init__(self, torch):
        self.torch = torch
        self.depth = 0
        self.current = None
        self.spans = []

    def enter(self):
        if self.depth == 0:
            event = self.torch.cuda.Event(enable_timing=True)
            event.record()
            self.current = event
        self.depth += 1

    def leave(self):
        self.depth -= 1
        if self.depth == 0:
            event = self.torch.cuda.Event(enable_timing=True)
            event.record()
            self.spans.append((self.current, event))

    def reset(self):
        self.depth = 0
        self.current = None
        self.spans = []


def _install(modules, recorder):
    """Wrap entry points on the given modules. Returns an undo function."""
    undo = []

    for module in modules:
        for name in WRAPPED_METHODS:
            original = getattr(module, name, None)
            if original is None or not callable(original):
                continue

            def make(fn):
                def wrapped(*args, **kwargs):
                    recorder.enter()
                    try:
                        return fn(*args, **kwargs)
                    finally:
                        recorder.leave()
                return wrapped

            had_own = name in vars(module)
            previous = vars(module).get(name)
            object.__setattr__(module, name, make(original))
            undo.append((module, name, had_own, previous))

    def restore():
        for module, name, had_own, previous in reversed(undo):
            if had_own:
                object.__setattr__(module, name, previous)
            else:
                try:
                    object.__delattr__(module, name)
                except AttributeError:
                    pass

    return restore


def _with_descendants(modules):
    seen, ids = [], set()
    for module in modules:
        for sub in module.modules():
            if id(sub) not in ids:
                ids.add(id(sub))
                seen.append(sub)
    return seen


def make_std_measure(original):
    def std_measure(fn, device, *args, **kwargs):
        import numpy as np
        import torch

        runs = int(kwargs.get("runs", 200))
        warmup = int(kwargs.get("warmup", 20))
        model = kwargs.get("model")
        inference_mode = bool(kwargs.get("inference_mode", False))

        # Static numbers (parameters, FLOPs, GPU name, ...) from the original
        # implementation, with only a few timed runs.
        quick = dict(kwargs, runs=3, warmup=1)
        stats = original(fn, device, *args, **quick)

        if getattr(device, "type", str(device)) != "cuda" or not torch.cuda.is_available():
            return stats  # nothing standardised to add on CPU

        if isinstance(model, torch.nn.ModuleList):
            targets = list(model)
        elif isinstance(model, torch.nn.Module):
            targets = [model]
        else:
            targets = []

        # The local sentence-embedding encoder (UAD, st_emb) is text processing,
        # not the image model, so it is not part of the model-only latency.
        targets = [m for m in targets if type(m).__name__ != "SentenceTransformer"]

        recorder = _Recorder(torch)
        context = torch.inference_mode if inference_mode else torch.no_grad

        def one_call():
            recorder.reset()
            with context():
                fn()
            torch.cuda.synchronize()

        restore = lambda: None  # noqa: E731
        tier = 0

        try:
            for _ in range(warmup):
                with context():
                    fn()
            torch.cuda.synchronize()

            # Decide which hooks actually fire for this model.
            candidates = (
                (1, lambda: targets),
                (2, lambda: _with_descendants(targets)),
            )
            for number, pick in candidates:
                modules = pick()
                if not modules:
                    continue
                restore = _install(modules, recorder)
                one_call()
                if recorder.spans:
                    tier = number
                    break
                restore()
                restore = lambda: None  # noqa: E731

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            model_ms, wall_ms, silent = [], [], 0

            for _ in range(runs):
                recorder.reset()
                torch.cuda.synchronize()
                started = time.perf_counter()
                with context():
                    fn()
                torch.cuda.synchronize()
                wall_ms.append((time.perf_counter() - started) * 1000.0)

                if recorder.spans:
                    model_ms.append(sum(a.elapsed_time(b) for a, b in recorder.spans))
                else:
                    silent += 1

            peak_mb = torch.cuda.max_memory_allocated() / 1024 ** 2
            reserved_mb = torch.cuda.max_memory_reserved() / 1024 ** 2
        finally:
            restore()

        if tier and len(model_ms) >= max(1, runs // 2):
            samples = model_ms
            if tier == 1:
                scope = "Model-only (standardised)"
                detail = ("GPU time inside the model (CUDA events around the outermost "
                          "forward / test_forward / get_intermediate_layers call); "
                          "pre/postprocessing excluded")
            else:
                scope = "Model-only (standardised, submodules)"
                detail = ("GPU time inside the model's sub-modules (the worker's top module "
                          "is never called directly); code between modules is excluded")
        else:
            tier = 0
            samples = wall_ms
            scope = "End-to-end (hooks did not fire)"
            detail = "Model hooks did not fire for this model; wall time of the whole pipeline"

        values = np.asarray(samples, dtype=np.float64)
        mean_ms = float(values.mean())

        probe = {
            "timing": "model-only GPU time (CUDA events), cuda-synchronized"
                      if tier else "wall-clock, cuda-synchronized (hooks did not fire)",
            "ms_mean": mean_ms,
            "ms_median": float(np.percentile(values, 50)),
            "ms_p50": float(np.percentile(values, 50)),
            "ms_std": float(values.std()),
            "ms_min": float(values.min()),
            "ms_max": float(values.max()),
            "ms_p95": float(np.percentile(values, 95)) if runs >= 100 else None,
            "ms_p99": float(np.percentile(values, 99)) if runs >= 300 else None,
            "latency_samples_ms": values.tolist(),
            "fps": 1000.0 / mean_ms if mean_ms > 0 else None,
            "inference_ms": mean_ms,
            "e2e_ms_median": float(np.percentile(np.asarray(wall_ms), 50)),
            "vram_peak_mb": peak_mb,
            "vram_reserved_mb": reserved_mb,
            "vram_scope": "torch.cuda.max_memory_allocated during timed runs",
            # The quick pass of the original measure() had its own GPU sampler;
            # its numbers do not belong to these runs.
            "gpu_util_mean": None,
            "gpu_util_max": None,
            "latency_scope": scope,
            "latency_scope_detail": detail,
            "hook_tier": tier,
            "timed_runs": runs,
            "silent_runs": silent,
        }
        stats.update(probe)
        LAST.clear()
        LAST.update(probe)
        return stats

    return std_measure


def _merge_into_worker_json(argv, start_cwd):
    """Write the standardised numbers into the worker's --out-json file."""
    if not LAST:
        return

    path = None
    for index, item in enumerate(argv):
        if item == "--out-json" and index + 1 < len(argv):
            path = argv[index + 1]
        elif item.startswith("--out-json="):
            path = item.split("=", 1)[1]

    if not path:
        return

    path = path if os.path.isabs(path) else os.path.join(start_cwd, path)
    if not os.path.isfile(path):
        return

    try:
        with open(path, "r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            return
        data.update(LAST)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False)
    except (OSError, ValueError):
        pass


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: perf_probe.py <worker.py> [worker args...]")

    start_cwd = os.getcwd()
    worker = os.path.abspath(sys.argv[1])
    here = os.path.dirname(os.path.abspath(__file__))

    if here not in sys.path:
        sys.path.insert(0, here)

    import bench_utils

    bench_utils.measure = make_std_measure(bench_utils.measure)

    sys.argv = [worker, *sys.argv[2:]]
    argv = list(sys.argv)

    try:
        runpy.run_path(worker, run_name="__main__")
    finally:
        _merge_into_worker_json(argv, start_cwd)


if __name__ == "__main__":
    main()