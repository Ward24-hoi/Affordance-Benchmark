
"""
Optimized persistent OOAL worker for live demo.

Run:
    <ooal-venv python> live/live_worker_ooal.py \
        --repo <path>/OOAL \
        --ckpt <path>/weights/<file>.pth

Listens on 127.0.0.1:9103.

Default precision: fp16
Alternative: --precision fp32

Optimizations:
    - torch.inference_mode()
    - CUDA autocast
    - cuDNN benchmark
    - TF32 support
    - Reused GPU affordance tensors
    - Optional channels_last
    - CUDA warm-up
    - FP32 fallback on NaN/Inf
"""

from live_proto import blank_jpeg, serve

import argparse
import io
import math
import os
import sys
import time


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt", required=True)

    ap.add_argument(
        "--divide",
        default="Seen",
        choices=["Seen", "Unseen"]
    )

    ap.add_argument("--port", type=int, default=9103)

    ap.add_argument(
        "--precision",
        default="fp16",
        choices=["fp16", "fp32"]
    )

    ap.add_argument(
        "--channels-last",
        action="store_true",
        help="Enable channels_last memory format"
    )

    a = ap.parse_args()

    repo = os.path.abspath(a.repo)
    ckpt = os.path.abspath(a.ckpt)

    here = os.path.dirname(os.path.abspath(__file__))

    sys.path = [
        p for p in sys.path
        if os.path.abspath(p or ".") != here
    ]

    sys.path.insert(0, repo)
    os.chdir(repo)

    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass

    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F

    from PIL import Image
    from torchvision import transforms

    # --------------------------------------------------
    # CUDA optimization
    # --------------------------------------------------

    if not torch.cuda.is_available():
        raise RuntimeError("OOAL needs a CUDA GPU.")

    device = torch.device("cuda")

    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    use_amp = a.precision == "fp16"

    print("[INFO] CUDA device:", torch.cuda.get_device_name(0))
    print("[INFO] Precision:", a.precision)
    print("[INFO] Channels last:", a.channels_last)

    # --------------------------------------------------
    # Compatibility: pkg_resources
    # --------------------------------------------------

    try:
        from pkg_resources import packaging
    except ModuleNotFoundError as exc:

        if exc.name != "pkg_resources":
            raise

        import types
        import packaging
        import packaging.version

        pkg_resources_compat = types.ModuleType(
            "pkg_resources"
        )

        pkg_resources_compat.packaging = packaging

        sys.modules["pkg_resources"] = (
            pkg_resources_compat
        )

    # --------------------------------------------------
    # Compatibility: PyTorch 1.12 SDPA
    # --------------------------------------------------

    if not hasattr(F, "scaled_dot_product_attention"):

        def _sdpa(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
            scale=None
        ):

            scale = (
                scale
                if scale is not None
                else 1.0 / math.sqrt(q.size(-1))
            )

            attn = (
                q @ k.transpose(-2, -1)
            ) * scale

            if is_causal:

                causal = torch.ones(
                    q.size(-2),
                    k.size(-2),
                    dtype=torch.bool,
                    device=q.device
                ).tril()

                attn = attn.masked_fill(
                    ~causal,
                    float("-inf")
                )

            if attn_mask is not None:

                if attn_mask.dtype == torch.bool:
                    attn = attn.masked_fill(
                        ~attn_mask,
                        float("-inf")
                    )
                else:
                    attn = attn + attn_mask

            attn = attn.softmax(dim=-1)

            if dropout_p > 0.0:
                attn = F.dropout(
                    attn,
                    p=dropout_p
                )

            return attn @ v

        F.scaled_dot_product_attention = _sdpa

    # --------------------------------------------------
    # OOAL imports
    # --------------------------------------------------

    from data.agd20k_ego import SEEN_AFF, UNSEEN_AFF
    from models.ooal import Net

    class_names = list(
        SEEN_AFF if a.divide == "Seen" else UNSEEN_AFF
    )

    crop = 224

    args = argparse.Namespace(

        data_root="./dataset/",

        model_file=ckpt,

        save_path="./save_preds",

        divide=a.divide,

        crop_size=crop,

        resize_size=256,

        test_batch_size=1,

        test_num_workers=0,

        gpu="0",

        viz=False,

        class_names=class_names,

        mask_root=os.path.join(
            "./dataset/",
            a.divide,
            "testset",
            "GT"
        )
    )

    # --------------------------------------------------
    # Load model
    # --------------------------------------------------

    print("[INFO] Loading OOAL model...")

    model = Net(args, 768, 512).to(device)

    checkpoint = torch.load(
        ckpt,
        map_location=device
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=False
    )

    del checkpoint

    model.eval()

    if a.channels_last:

        model = model.to(
            memory_format=torch.channels_last
        )

    # --------------------------------------------------
    # Preprocessing
    # --------------------------------------------------

    tf = transforms.Compose([

        transforms.Resize(
            (crop, crop)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        )

    ])

    # --------------------------------------------------
    # Reusable affordance tensors
    # --------------------------------------------------

    aff_tensors = [

        torch.tensor(
            [i],
            dtype=torch.long,
            device=device
        )

        for i in range(len(class_names))

    ]

    # --------------------------------------------------
    # Optimized forward
    # --------------------------------------------------

    def forward(x, aff_idx, amp):

        with torch.inference_mode():

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=amp
            ):

                pred = model(
                    x,
                    gt_aff=aff_tensors[aff_idx]
                )

        return (
            pred.squeeze()
            .float()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )

    # --------------------------------------------------
    # Warm-up
    # --------------------------------------------------

    print("[INFO] Warming up model...")

    warmup = torch.zeros(
        (1, 3, crop, crop),
        device=device,
        dtype=torch.float32
    )

    if a.channels_last:

        warmup = warmup.contiguous(
            memory_format=torch.channels_last
        )

    for _ in range(3):

        forward(
            warmup,
            0,
            use_amp
        )

    torch.cuda.synchronize()

    del warmup

    print("[INFO] Warm-up complete.")

    # --------------------------------------------------
    # Request handler
    # --------------------------------------------------

    def handle(header, jpeg):

        if header.get("op") == "info":

            return {

                "kind": "heat",

                "needs": "choice",

                "options": class_names,

                "precision": a.precision

            }, b""

        aff = str(
            header.get("task", "")
        ).strip()

        if aff not in class_names:

            return {
                "error": f"Unknown affordance '{aff}'."
            }, b""

        t0 = time.perf_counter()

        # Decode image
        input_image = Image.open(
            io.BytesIO(jpeg)
        ).convert("RGB")

        display_size = input_image.size

        # CPU preprocessing
        x = tf(input_image).unsqueeze(0)

        # Transfer to GPU
        x = x.to(
            device,
            non_blocking=True
        )

        if a.channels_last:

            x = x.contiguous(
                memory_format=torch.channels_last
            )

        aff_idx = class_names.index(aff)

        used = a.precision

        # FP16 inference
        heat = forward(
            x,
            aff_idx,
            use_amp
        )

        # Numerical stability fallback
        if use_amp and not np.isfinite(heat).all():

            print(
                "[WARN] FP16 instability. Retrying FP32.",
                flush=True
            )

            heat = forward(
                x,
                aff_idx,
                False
            )

            used = "fp32-fallback"

        # Ensure correct heatmap shape
        heat = np.asarray(
            heat,
            dtype=np.float32
        ).reshape(crop, crop)

        # Min-max normalization
        h_min = float(heat.min())
        h_max = float(heat.max())

        heat = (
            heat - h_min
        ) / (
            h_max - h_min + 1e-10
        )

        # Peak location in model coordinates
        py, px = np.unravel_index(
            int(np.argmax(heat)),
            heat.shape
        )

        peak = [
            float(px) / crop,
            float(py) / crop
        ]

        # Resize only for visualization
        heat = cv2.resize(
            heat,
            display_size,
            interpolation=cv2.INTER_CUBIC
        )

        heat = np.clip(
            heat,
            0.0,
            1.0
        )

        # Encode PNG
        buf = io.BytesIO()

        Image.fromarray(
            (heat * 255).astype(np.uint8)
        ).save(
            buf,
            format="PNG"
        )

        elapsed = (
            time.perf_counter() - t0
        ) * 1000.0

        return {

            "kind": "heat",

            "task": aff,

            "max": float(heat.max()),

            "ms": round(elapsed, 1),

            "precision": used,

            "peak": peak

        }, buf.getvalue()

    # --------------------------------------------------
    # Final warm-up with actual input path
    # --------------------------------------------------

    handle(
        {"task": class_names[0]},
        blank_jpeg()
    )

    print(
        f"[INFO] OOAL ready ({a.precision})",
        flush=True
    )

    # --------------------------------------------------
    # Persistent server
    # --------------------------------------------------

    serve(
        "127.0.0.1",
        a.port,
        handle
    )


if __name__ == "__main__":
    main()
