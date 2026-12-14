"""
Persistent AffKernel worker for the live demo. Run it in the affkernel venv,
with the same --config and --ckpt that your benchmark app uses for AffKernel.

    <affkernel-venv python> live/live_worker_affkernel.py --repo <path>/affkernel --config <cfg> --ckpt <weights> [--trt auto|on|off]

Listens on 127.0.0.1:9102 for the gateway. Uses no files from the benchmark app.

Speed path: FP16 + fused Conv/BN + GPU preprocessing, and (optional) TensorRT FP16
via torch_tensorrt. TensorRT is verified against PyTorch before use and falls back
to the CUDA-graph path on any problem.
"""
from live_proto import blank_jpeg, serve  # import before sys.path changes

import argparse
import hashlib
import io
import os
import sys
import time
from collections import deque


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--port", type=int, default=9102)
    ap.add_argument("--class-names", default="contain,cut,display,engine,grasp,hit,pound,support,w-grasp",
                    help="names for class ids 1..N (IIT-AFF order by default)")
    ap.add_argument("--trt", choices=["auto", "on", "off"], default="off",
                    help="TensorRT FP16: auto = try and fall back, on = same but louder, off = disabled")
    ap.add_argument("--trt-cache", default=None, help="directory for compiled TensorRT engines")
    ap.add_argument("--trt-min-cos", type=float, default=0.99,
                    help="minimum cosine similarity between TensorRT and PyTorch outputs")
    ap.add_argument("--torch-threads", type=int, default=1,
                    help="PyTorch CPU threads; 1 is usually best for low-latency live inference")
    ap.add_argument("--png-compress-level", type=int, choices=range(0, 10), default=0,
                    help="PNG compression level (0 is fastest/largest; 1 is a smaller compromise)")
    ap.add_argument("--warmup-frames", type=int, default=2,
                    help="warm-up frames before serving (primes CUDA/cuDNN/CUDA graphs)")
    ap.add_argument("--bench-frames", type=int, default=1,
                    help="number of local benchmark frames printed at startup")
    ap.add_argument("--fps-window", type=int, default=30,
                    help="number of recent frames used for rolling average FPS")
    a = ap.parse_args()

    config, ckpt, repo = os.path.abspath(a.config), os.path.abspath(a.ckpt), os.path.abspath(a.repo)
    here = os.path.dirname(os.path.abspath(__file__))
    trt_cache_dir = os.path.abspath(a.trt_cache) if a.trt_cache else os.path.join(here, "trt_cache")
    sys.path = [p for p in sys.path if os.path.abspath(p or ".") != here]
    sys.path.insert(0, repo)
    os.chdir(repo)

    import numpy as np
    import torch
    from PIL import Image

    # Object-category labels used by the detector's `detection.label` field.
    # These are distinct from the affordance IDs stored in detection.mask.
    OBJECT_LABELS = (
        "__background__", "bowl", "tvm", "pan", "hammer", "knife",
        "cup", "drill", "racket", "spatula", "bottle",
    )

    # Low-latency inference generally benefits from avoiding CPU thread oversubscription.
    # This is configurable because the best value depends on the CPU and preprocessing load.
    if a.torch_threads < 1:
        raise ValueError("--torch-threads must be >= 1")
    torch.set_num_threads(a.torch_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # May already be initialized by the host environment.

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        # AffKernel runs FP16; keep cuDNN free to select the fastest valid kernels.
        torch.backends.cudnn.deterministic = False
        props = torch.cuda.get_device_properties(0)
        print(f"[GPU] {props.name} | VRAM {props.total_memory / (1024**3):.1f} GiB | "
              f"compute {props.major}.{props.minor}", flush=True)
    else:
        print("[GPU] CUDA niet beschikbaar; inference draait op CPU", flush=True)

    # The upstream src package eagerly imports its COCO dataset module, which
    # depends on torchvision.datapoints (removed in newer torchvision). This
    # inference worker does not use that dataset. Match the benchmark worker's
    # lazy package setup, while loading the repository's official infer.py.
    import importlib.util
    import types

    if "src" not in sys.modules:
        src_package = types.ModuleType("src")
        src_package.__path__ = [os.path.join(repo, "src")]
        src_package.__package__ = "src"
        sys.modules["src"] = src_package

    import src.core  # noqa: F401
    import src.nn  # noqa: F401
    import src.optim  # noqa: F401
    import src.zoo  # noqa: F401

    infer_path = os.path.join(repo, "tools", "infer.py")
    spec = importlib.util.spec_from_file_location("affkernel_live_infer", infer_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load AffKernel inference module: {infer_path}")
    infer_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = infer_module
    spec.loader.exec_module(infer_module)
    AffordanceModel = infer_module.AffordanceModel

    def build_model(cudagraph):
        # FP16 wrapper from upstream (documented drift < 0.1%), fused Conv/BN and
        # GPU preprocessing. CUDA graph is only used on the non-TensorRT path.
        return AffordanceModel(
            config, ckpt, half=True, fuse_conv_bn=True, cudagraph=cudagraph,
            gpu_preprocess=True
        )

    # ------------------------------------------------------------------ TensorRT
    def find_core_module(model):
        """Largest nn.Module held by the wrapper (the network). Returns (owner, attr, module)."""
        best = None
        owners = [model]
        for value in list(vars(model).values()):
            if not isinstance(value, torch.nn.Module) and hasattr(value, "__dict__"):
                owners.append(value)
        for owner in owners:
            for attr, value in list(vars(owner).items()):
                if isinstance(value, torch.nn.Module):
                    count = sum(p.numel() for p in value.parameters())
                    if best is None or count > best[0]:
                        best = (count, owner, attr, value)
        if best is None:
            raise RuntimeError("no nn.Module found inside AffordanceModel")
        return best[1], best[2], best[3]

    def flatten_tensors(obj):
        if isinstance(obj, torch.Tensor):
            return [obj]
        if isinstance(obj, dict):
            return [t for k in sorted(obj, key=str) for t in flatten_tensors(obj[k])]
        if isinstance(obj, (list, tuple)):
            return [t for item in obj for t in flatten_tensors(item)]
        return []

    def min_cosine(ref, out):
        ref_t, out_t = flatten_tensors(ref), flatten_tensors(out)
        if not ref_t or len(ref_t) != len(out_t):
            return -1.0
        worst = 1.0
        for r, o in zip(ref_t, out_t):
            if r.shape != o.shape or not r.is_floating_point():
                continue
            r, o = r.float().flatten(), o.float().flatten()
            denom = r.norm() * o.norm()
            if denom.item() == 0.0:
                continue
            worst = min(worst, float(torch.dot(r, o) / denom))
        return worst

    def trt_cache_path(shapes):
        import torch_tensorrt
        key = "|".join([
            os.path.abspath(ckpt), str(os.path.getmtime(ckpt)), str(os.path.getsize(ckpt)),
            str(shapes), torch.__version__, torch_tensorrt.__version__,
            torch.cuda.get_device_name(0), str(torch.cuda.get_device_capability(0)),
        ])
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
        return os.path.join(trt_cache_dir, f"affkernel_{digest}.ep")

    def try_tensorrt():
        """Return a model with a TensorRT FP16 core, or None (caller falls back)."""
        if a.trt == "off":
            return None
        if not torch.cuda.is_available():
            print("[TRT] geen CUDA, TensorRT overgeslagen", flush=True)
            return None
        try:
            import torch_tensorrt
        except Exception as exc:
            print(f"[TRT] torch_tensorrt niet beschikbaar ({exc}); pip install torch-tensorrt. Terugval op FP16 + CUDA graph.", flush=True)
            return None

        try:
            model = build_model(cudagraph=False)
            owner, attr, core = find_core_module(model)
            core.eval()

            # Capture the real input of the core network with a pre-hook.
            captured = {}

            def pre_hook(_module, args):
                if "args" not in captured:
                    captured["args"] = tuple(
                        x.detach().clone() if isinstance(x, torch.Tensor) else x for x in args)

            handle = core.register_forward_pre_hook(pre_hook)
            warm_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
            with torch.inference_mode():
                model.infer(warm_rgb, score_thresh=0.5)
            handle.remove()
            sample = captured.get("args")
            if not sample or not all(isinstance(x, torch.Tensor) for x in sample):
                raise RuntimeError("kon de inputtensors van het netwerk niet afleiden")
            shapes = [tuple(x.shape) for x in sample]
            print(f"[TRT] netwerk '{attr}' ({type(core).__name__}), input {shapes}", flush=True)

            with torch.inference_mode():
                reference = core(*sample)

            path = trt_cache_path(shapes)
            trt_mod = None
            if os.path.exists(path):
                try:
                    t0 = time.perf_counter()
                    trt_mod = torch_tensorrt.load(path).module()
                    print(f"[TRT] engine uit cache geladen in {time.perf_counter() - t0:.1f}s", flush=True)
                except Exception as exc:
                    print(f"[TRT] cache onbruikbaar ({exc}); opnieuw compileren", flush=True)
                    trt_mod = None
                    try:
                        os.remove(path)
                    except OSError:
                        pass

            if trt_mod is None:
                print("[TRT] compileren (eerste keer duurt enkele minuten) ...", flush=True)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    trt_mod = torch_tensorrt.compile(
                        core, ir="dynamo", inputs=list(sample),
                        enabled_precisions={torch.half},
                        truncate_double=True, min_block_size=3,
                    )
                print(f"[TRT] gecompileerd in {time.perf_counter() - t0:.1f}s", flush=True)
                try:
                    os.makedirs(trt_cache_dir, exist_ok=True)
                    torch_tensorrt.save(trt_mod, path, output_format="exported_program",
                                        arg_inputs=list(sample))
                    print(f"[TRT] engine gecachet: {path}", flush=True)
                except Exception as exc:
                    print(f"[TRT] cache opslaan mislukt ({exc}); gaat zonder cache verder", flush=True)

            with torch.inference_mode():
                out = trt_mod(*sample)
            cos = min_cosine(reference, out)
            print(f"[TRT] min. cosine similarity t.o.v. PyTorch: {cos:.5f}", flush=True)
            if cos < a.trt_min_cos:
                raise RuntimeError(f"TensorRT-output wijkt af (cos {cos:.4f} < {a.trt_min_cos})")

            try:
                torch_tensorrt.runtime.set_cudagraphs_mode(True)
                with torch.inference_mode():
                    for _ in range(2):
                        out = trt_mod(*sample)
                cos_cg = min_cosine(reference, out)
                if cos_cg < a.trt_min_cos:
                    raise RuntimeError(f"cos {cos_cg:.4f} met CUDA graphs")
                print("[TRT] CUDA graphs actief", flush=True)
            except Exception as exc:
                try:
                    torch_tensorrt.runtime.set_cudagraphs_mode(False)
                except Exception:
                    pass
                print(f"[TRT] CUDA graphs uit ({exc})", flush=True)

            setattr(owner, attr, trt_mod)

            # Full pipeline sanity check through the wrapper with the swapped core.
            with torch.inference_mode():
                model.infer(warm_rgb, score_thresh=0.5)
            return model
        except Exception as exc:
            print(f"[TRT] terugval op FP16 + CUDA graph: {exc}", flush=True)
            if a.trt == "on":
                import traceback
                traceback.print_exc()
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            return None

    model = try_tensorrt()
    mode = "TensorRT FP16"
    if model is None:
        model = build_model(cudagraph=True)
        mode = "FP16 + CUDA graph"

    # ------------------------------------------------------------------ handler
    def resize_mask_nearest(mask, out_h, out_w):
        """Nearest-neighbour resize; avoids allocating a PIL image per detection."""
        in_h, in_w = mask.shape[:2]
        if (in_h, in_w) == (out_h, out_w):
            return mask
        ys = np.minimum(
            ((np.arange(out_h, dtype=np.float32) + 0.5) * (in_h / out_h)).astype(np.intp),
            in_h - 1,
        )
        xs = np.minimum(
            ((np.arange(out_w, dtype=np.float32) + 0.5) * (in_w / out_w)).astype(np.intp),
            in_w - 1,
        )
        return mask[ys[:, None], xs[None, :]]

    # Reuse a rolling window; this is lightweight and gives a useful live FPS
    # value instead of reporting only the latest frame's reciprocal.
    frame_ms_window = deque(maxlen=max(1, int(a.fps_window)))

    def scalar(value):
        """Convert Python / NumPy / scalar-Tensor values to JSON-safe numbers."""
        if isinstance(value, torch.Tensor):
            value = value.detach().item()
        return float(value)

    def box_values(detection):
        """Return detector box as xyxy floats (the official wrapper exposes box_xyxy)."""
        box = detection.box_xyxy
        if isinstance(box, torch.Tensor):
            box = box.detach().float().cpu().tolist()
        else:
            box = np.asarray(box).reshape(-1).tolist()
        if len(box) != 4:
            raise ValueError(f"Expected 4 box_xyxy values, got {len(box)}")
        return [round(float(v), 1) for v in box]

    def make_box(detection):
        label = int(detection.label)
        return {
            "box_xyxy": box_values(detection),
            "score": round(scalar(detection.score), 4),
            "label": label,
            "class_id": label,
            "label_name": OBJECT_LABELS[label] if 0 <= label < len(OBJECT_LABELS) else None,
        }

    def handle(header, jpeg):
        if header.get("op") == "info":
            return {
                "kind": "classes",
                "needs": "none",
                "class_names": [n.strip() for n in a.class_names.split(",")],
                "box_class_names": list(OBJECT_LABELS[1:]),
                "box_format": "xyxy (x1,y1,x2,y2), pixel coordinates in original image",
            }, b""

        frame_t0 = time.perf_counter()
        thr = float(header.get("thr", 0.6))

        # Decode once to contiguous RGB. Keep the existing wire protocol unchanged.
        t0 = time.perf_counter()
        with Image.open(io.BytesIO(jpeg)) as image:
            rgb = np.asarray(image.convert("RGB"))
        decode_ms = (time.perf_counter() - t0) * 1000.0
        h, w = rgb.shape[:2]

        # Synchronize only around the model call so inference_ms reflects completed
        # GPU work rather than just asynchronous kernel-launch time.
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            detections = model.infer(rgb, score_thresh=thr)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        inference_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        # Higher-score detections overwrite lower-score detections on overlap.
        # Build boxes from the same detections so labels/scores stay aligned.
        ordered = sorted(detections, key=lambda d: scalar(d.score))
        class_mask = np.zeros((h, w), dtype=np.uint8)
        boxes = []
        for det in ordered:
            m = np.asarray(det.mask)
            if m.ndim != 2:
                m = np.squeeze(m)
            if m.ndim != 2:
                raise ValueError(f"Invalid detection mask shape: {m.shape}")
            if m.shape != (h, w):
                m = resize_mask_nearest(m, h, w)
            np.copyto(class_mask, m, where=(m > 0), casting="unsafe")
            boxes.append(make_box(det))

        class_ids = [int(v) for v in np.unique(class_mask) if v > 0]
        post_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        buf = io.BytesIO()
        Image.fromarray(class_mask).save(
            buf, format="PNG", compress_level=a.png_compress_level
        )
        mask_png = buf.getvalue()
        encode_ms = (time.perf_counter() - t0) * 1000.0

        total_ms = (time.perf_counter() - frame_t0) * 1000.0
        frame_ms_window.append(total_ms)
        avg_ms = sum(frame_ms_window) / len(frame_ms_window)
        fps = 1000.0 / total_ms if total_ms > 0 else 0.0
        fps_avg = 1000.0 / avg_ms if avg_ms > 0 else 0.0

        return {
            "kind": "classes",
            "n": len(detections),
            "max": max((scalar(d.score) for d in detections), default=0.0),
            # Backward-compatible `ms` remains total end-to-end worker time.
            "ms": round(total_ms, 2),
            "total_ms": round(total_ms, 2),
            "decode_ms": round(decode_ms, 2),
            "inference_ms": round(inference_ms, 2),
            "post_ms": round(post_ms, 2),
            "encode_ms": round(encode_ms, 2),
            "fps": round(fps, 2),
            "fps_avg": round(fps_avg, 2),
            "class_ids": class_ids,
            "boxes": boxes,
            "box_format": "xyxy",
            "image_hw": [h, w],
            "mask_bytes": len(mask_png),
        }, mask_png

    # Warm-up primes model kernels, cuDNN autotuning and CUDA graph capture.
    if a.warmup_frames < 1 or a.bench_frames < 1:
        raise ValueError("--warmup-frames and --bench-frames must be >= 1")
    blank = blank_jpeg()
    for _ in range(a.warmup_frames):
        handle({"thr": 0.6}, blank)

    # Report per-request latency distribution; this includes JPEG decode + PNG encode.
    timings = []
    for _ in range(a.bench_frames):
        t0 = time.perf_counter()
        handle({"thr": 0.6}, blank)
        timings.append((time.perf_counter() - t0) * 1000.0)
    timings.sort()
    avg_ms = sum(timings) / len(timings)
    p50_ms = timings[len(timings) // 2]
    p95_ms = timings[min(len(timings) - 1, int(len(timings) * 0.95))]
    print(f"[INFO] AffKernel mode: {mode}; blank-frame worker latency "
          f"avg {avg_ms:.1f} ms | p50 {p50_ms:.1f} ms | p95 {p95_ms:.1f} ms "
          f"| avg-equivalent {1000.0 / avg_ms:.1f} FPS", flush=True)
    print("[INFO] Per live frame: ms/total_ms=worker latency; inference_ms=GPU inference; "
          "fps=last frame; fps_avg=rolling average; boxes=xyxy object detections.", flush=True)
    print("[INFO] Blank-frame benchmark is indicative; validate with real camera frames.", flush=True)
    print("[INFO] AffKernel ready", flush=True)
    serve("127.0.0.1", a.port, handle)


if __name__ == "__main__":
    main()