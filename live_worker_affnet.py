"""Persistent live worker using the benchmark's official AffNet adapter."""
from live_proto import blank_jpeg, serve

import argparse
import io
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--port", type=int, default=9104)
    args = parser.parse_args()

    app_root = Path(__file__).resolve().parent.parent
    if str(app_root) not in sys.path:
        sys.path.insert(0, str(app_root))

    # Reuse the benchmark adapter for the official architecture, checkpoint,
    # preprocessing, and exact class-mask decoding used by the benchmark.
    import aff_seg_worker as adapter
    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms

    if not torch.cuda.is_available():
        raise RuntimeError("AffNet live inference requires a CUDA GPU.")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    repo, checkpoint = Path(args.repo).resolve(), Path(args.ckpt).resolve()
    model = adapter.load_model(
        argparse.Namespace(model="AffNet"), repo, checkpoint, torch.device("cuda")
    )
    class_names = list(adapter.UMD_CLASSES.values())[1:]
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    def handle(header, jpeg):
        if header.get("op") == "info":
            return {"kind": "classes", "needs": "none", "class_names": class_names}, b""
        threshold = float(header.get("thr", 0.6))
        start = time.perf_counter()
        image = Image.open(io.BytesIO(jpeg)).convert("RGB")
        tensor = preprocess(image).to("cuda")
        # Keep the released weights and official input transform unchanged.
        # FP16 autocast only changes the execution dtype of supported GPU ops.
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            # Use AffNet's official tester decoding (score filter, per-instance
            # class argmax, then class-index max across detections). A custom
            # foreground-margin merge can erase all foreground pixels.
            class_mask = adapter.predict(model, "AffNet", tensor, threshold)
        class_mask = np.asarray(class_mask, dtype=np.uint8)
        output = io.BytesIO()
        Image.fromarray(class_mask, mode="L").save(output, format="PNG")
        return {
            "kind": "classes", "n": int(np.count_nonzero(class_mask)),
            "ms": round((time.perf_counter() - start) * 1000.0, 1),
            "class_ids": [int(v) for v in np.unique(class_mask) if v > 0],
        }, output.getvalue()

    handle({"thr": 0.6}, blank_jpeg())
    print("[INFO] AffNet ready", flush=True)
    serve("127.0.0.1", args.port, handle)


if __name__ == "__main__":
    main()
