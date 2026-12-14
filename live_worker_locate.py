"""Persistent LOCATE worker for the live demo, using the official unseen model."""
from live_proto import blank_jpeg, serve

import argparse
import io
import os
import sys
import time


UNSEEN_AFF = [
    "carry", "catch", "cut", "cut_with", "drink_with", "eat", "hit",
    "hold", "jump", "kick", "lie_on", "open", "peel", "pick_up", "pour",
    "push", "ride", "sip", "sit_on", "stick", "swing", "take_photo",
    "throw", "type_on", "wash",
]
CROP = 224

_T_START = time.perf_counter()
_T_LAST = _T_START


def stage(name):
    """Print how long each loading stage took, so the slow one is visible in the log."""
    global _T_LAST
    now = time.perf_counter()
    print(f"[INFO] LOCATE load | {name}: {now - _T_LAST:.1f}s (total {now - _T_START:.1f}s)", flush=True)
    _T_LAST = now


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--port", type=int, default=9103)
    args = ap.parse_args()

    repo, checkpoint = os.path.abspath(args.repo), os.path.abspath(args.ckpt)
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path = [p for p in sys.path if os.path.abspath(p or ".") != here]
    sys.path.insert(0, repo)
    os.chdir(repo)
    stage("start-up")

    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms
    from models import locate as locate_module
    from utils.util import normalize_map
    stage("imports (numpy, torch, torchvision, LOCATE)")

    if not torch.cuda.is_available():
        raise RuntimeError("LOCATE live inference requires a CUDA GPU.")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    stage("CUDA check")

    state = torch.load(checkpoint, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    n_classes = int(state["aff_fc.weight"].shape[0])
    if n_classes != len(UNSEEN_AFF):
        raise RuntimeError(
            f"LOCATE live demo expects the unseen checkpoint ({len(UNSEEN_AFF)} classes), "
            f"got {n_classes}."
        )
    stage("checkpoint read from disk")

    # Use LOCATE's official DINO ViT-S/16 weights from its existing torch hub cache.
    dino_weights = os.path.join(
        torch.hub.get_dir(), "checkpoints", "dino_deitsmall16_pretrain.pth"
    )
    if not os.path.isfile(dino_weights):
        raise FileNotFoundError(f"LOCATE DINO weights are missing: {dino_weights}")
    original_loader = locate_module.load_pretrained_weights

    def load_cached_dino(model_part, pretrained_weights, checkpoint_key, model_name, patch_size):
        if model_name != "vit_small" or patch_size != 16:
            raise RuntimeError(f"Unexpected LOCATE DINO config: {model_name}, patch {patch_size}")
        return original_loader(
            model_part, dino_weights, checkpoint_key, model_name, patch_size
        )

    locate_module.load_pretrained_weights = load_cached_dino
    try:
        model = locate_module.Net(aff_classes=n_classes).cuda()
    finally:
        locate_module.load_pretrained_weights = original_loader
    stage("model built + DINO weights + move to GPU")
    model.load_state_dict(state, strict=True)
    model.eval()
    stage("checkpoint weights applied")

    transform = transforms.Compose([
        transforms.Resize((CROP, CROP)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    labels = {name: torch.tensor([i], dtype=torch.long, device="cuda")
              for i, name in enumerate(UNSEEN_AFF)}

    def handle(header, jpeg):
        if header.get("op") == "info":
            return {"kind": "heat", "needs": "choice", "options": UNSEEN_AFF}, b""
        affordance = str(header.get("task", "")).strip()
        if affordance not in labels:
            return {"error": f"Unknown affordance '{affordance}'."}, b""

        start = time.perf_counter()
        image = Image.open(io.BytesIO(jpeg)).convert("RGB")
        tensor = transform(image).unsqueeze(0).cuda()
        t_dec = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            cam = model.test_forward(tensor, labels[affordance])
        heat = normalize_map(np.asarray(cam.squeeze().cpu()), CROP)
        t_inf = time.perf_counter()
        peak_y, peak_x = np.unravel_index(int(np.argmax(heat)), heat.shape)
        heat = np.clip(heat, 0.0, 1.0)
        output = io.BytesIO()
        Image.fromarray((heat * 255).astype(np.uint8)).save(output, format="PNG")
        t_end = time.perf_counter()
        print(f"[TIME] LOCATE decode+prep {(t_dec - start) * 1000:.1f} | model+norm {(t_inf - t_dec) * 1000:.1f} "
              f"| png {(t_end - t_inf) * 1000:.1f} | total {(t_end - start) * 1000:.1f} ms", flush=True)
        return {
            "kind": "heat", "task": affordance, "max": float(heat.max()),
            "ms": round((time.perf_counter() - start) * 1000.0, 1),
            "peak": [float(peak_x) / CROP, float(peak_y) / CROP],
        }, output.getvalue()

    stage("transforms + labels")
    handle({"task": UNSEEN_AFF[0]}, blank_jpeg())
    stage("first forward pass (warm-up)")
    print("[INFO] LOCATE ready (unseen checkpoint)", flush=True)
    serve("127.0.0.1", args.port, handle)


if __name__ == "__main__":
    main()