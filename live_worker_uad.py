"""
Fast persistent UAD worker for live demo.

Run:
    <uad-venv python> live/live_worker_uad.py \
        --repo <path>/unsup-affordance \
        --ckpt <path>/uad.pth

Listens on 127.0.0.1:9101 for the gateway.
Uses no files from the benchmark app.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

from live_proto import blank_jpeg, serve

import argparse
import io
import sys
import time
from functools import lru_cache

import numpy as np
import torch
from PIL import Image


# ---------------------------------------------------------
# GPU OPTIMIZATION
# ---------------------------------------------------------

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    # Allow faster FP32 matrix multiplication where supported.
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

torch.set_grad_enabled(False)


# ---------------------------------------------------------
# TEXT EMBEDDING CACHE
# ---------------------------------------------------------

def cache_embeddings(func):
    """
    Cache repeated text embeddings.
    """

    @lru_cache(maxsize=128)
    def cached(task):
        return func(task)

    def wrapped(*args, **kwargs):
        try:
            if len(args) == 1 and not kwargs and isinstance(args[0], str):
                return cached(args[0])

            key = (args, tuple(sorted(kwargs.items())))
            hash(key)

        except TypeError:
            return func(*args, **kwargs)

        # General fallback for hashable arguments.
        return func(*args, **kwargs)

    return wrapped


# ---------------------------------------------------------
# IMAGE PREPROCESSING
# ---------------------------------------------------------

def prepare_uad_frame(rgb, max_size=448):
    """
    Resize input while preserving aspect ratio.
    Ensure dimensions are multiples of 14.
    """

    h, w = rgb.shape[:2]

    max_dim = max(h, w)

    if max_dim > max_size:
        scale = max_size / float(max_dim)

        h = max(1, int(h * scale))
        w = max(1, int(w * scale))

    new_h = ((h + 13) // 14) * 14
    new_w = ((w + 13) // 14) * 14

    if rgb.shape[0] == new_h and rgb.shape[1] == new_w:
        return rgb

    image = Image.fromarray(rgb)

    image = image.resize(
        (new_w, new_h),
        Image.Resampling.BILINEAR
    )

    return np.asarray(image)


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt", required=True)

    ap.add_argument(
        "--config",
        default=os.path.join("configs", "st_emb.yaml")
    )

    ap.add_argument("--port", type=int, default=9101)

    ap.add_argument("--no-embed-cache", action="store_true")

    ap.add_argument(
        "--max-size",
        type=int,
        default=448,
        help="Maximum input image dimension."
    )

    ap.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="Number of GPU warmup iterations."
    )

    a = ap.parse_args()

    repo = os.path.abspath(a.repo)
    ckpt = os.path.abspath(a.ckpt)

    config = (
        a.config
        if os.path.isabs(a.config)
        else os.path.join(repo, a.config)
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "UAD requires a CUDA GPU."
        )

    # -----------------------------------------------------
    # CPU THREADS
    # -----------------------------------------------------

    torch.set_num_threads(4)

    try:
        torch.set_num_interop_threads(2)
    except RuntimeError:
        pass

    # -----------------------------------------------------
    # LOAD UAD
    # -----------------------------------------------------

    sys.path.insert(0, os.path.join(repo, "src"))

    os.chdir(repo)

    from inference import AffordanceInference
    from utils.vlm_utils import get_text_embedding_options

    print("[INFO] Initializing text embeddings...", flush=True)

    embed = get_text_embedding_options("embeddings_st")

    if not a.no_embed_cache:
        embed = cache_embeddings(embed)

    print("[INFO] Loading UAD model...", flush=True)

    predictor = AffordanceInference(
        config_path=config,
        checkpoint_path=ckpt,
        text_embedding_func=embed
    )

    print("[INFO] Model loaded.", flush=True)

    # -----------------------------------------------------
    # INFERENCE FUNCTION
    # -----------------------------------------------------

    def run_inference(model_rgb, task):

        with torch.inference_mode():

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=True
            ):

                prob = predictor.predict(
                    model_rgb,
                    task,
                    thresh=None
                )

        return prob

    # -----------------------------------------------------
    # WARMUP
    # -----------------------------------------------------

    print("[INFO] Warming up GPU...", flush=True)

    dummy = np.zeros(
        (a.max_size // 14 * 14, a.max_size // 14 * 14, 3),
        dtype=np.uint8
    )

    try:
        for i in range(max(1, a.warmup)):

            with torch.inference_mode():
                run_inference(dummy, "warm up")

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            print(
                f"[INFO] Warmup {i + 1}/{a.warmup}",
                flush=True
            )

    except Exception as exc:
        print(
            f"[WARNING] Warmup failed: {exc}",
            flush=True
        )

    print("[INFO] UAD ready.", flush=True)

    # -----------------------------------------------------
    # REQUEST HANDLER
    # -----------------------------------------------------

    def handle(header, jpeg):

        if header.get("op") == "info":
            return {
                "kind": "heat",
                "needs": "text"
            }, b""

        task = str(
            header.get("task", "")
        ).strip()

        if not task:
            return {
                "error": "Type an instruction first."
            }, b""

        t0 = time.perf_counter()

        # Decode JPEG.
        rgb = np.asarray(
            Image.open(
                io.BytesIO(jpeg)
            ).convert("RGB")
        )

        # Resize.
        model_rgb = prepare_uad_frame(
            rgb,
            max_size=a.max_size
        )

        t_dec = time.perf_counter()

        # GPU inference.
        prob = run_inference(
            model_rgb,
            task
        )
        torch.cuda.synchronize()
        t_inf = time.perf_counter()

        # Convert output to compact CPU heatmap.
        if isinstance(prob, torch.Tensor):
            if prob.is_cuda:
                prob = prob.float().cpu().numpy()
            else:
                prob = prob.float().numpy()

        prob = np.asarray(
            prob,
            dtype=np.float32
        )

        np.nan_to_num(
            prob,
            copy=False,
            nan=0.0,
            posinf=1.0,
            neginf=0.0
        )

        np.clip(
            prob,
            1e-3,
            1.0 - 1e-3,
            out=prob
        )

        map_height, map_width = prob.shape

        # Peak location.
        peak_index = int(
            np.argmax(prob)
        )

        py, px = np.unravel_index(
            peak_index,
            prob.shape
        )

        peak_x = float(px) / map_width
        peak_y = float(py) / map_height

        max_prob = float(
            prob[py, px]
        )

        # Encode heatmap.
        heatmap = Image.fromarray(
            (prob * 255.0).astype(np.uint8),
            mode="L"
        )

        buf = io.BytesIO()

        heatmap.save(
            buf,
            format="PNG",
            compress_level=1
        )

        elapsed = (
            time.perf_counter() - t0
        ) * 1000.0
        print(
            f"[TIME] UAD decode+resize {(t_dec - t0) * 1000:.1f} | model {(t_inf - t_dec) * 1000:.1f} "
            f"| post+png {elapsed - (t_inf - t0) * 1000:.1f} | total {elapsed:.1f} ms "
            f"| input {model_rgb.shape[1]}x{model_rgb.shape[0]}",
            flush=True
        )

        return {
            "kind": "heat",
            "task": task,
            "max": max_prob,
            "ms": round(elapsed, 1),
            "peak": [
                peak_x,
                peak_y
            ]
        }, buf.getvalue()

    # -----------------------------------------------------
    # SERVER
    # -----------------------------------------------------

    print(
        f"[INFO] Listening on 127.0.0.1:{a.port}",
        flush=True
    )

    serve(
        "127.0.0.1",
        a.port,
        handle
    )


if __name__ == "__main__":
    main()