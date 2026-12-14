from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

from bench_utils import measure


def find_module(model, torch):
    modules = [
        value for value in vars(model).values()
        if isinstance(value, torch.nn.Module)
    ]
    return max(
        modules,
        key=lambda module: sum(p.numel() for p in module.parameters()),
        default=None,
    )


def class_scores(detections, np):
    """Highest detection score per IIT-AFF class id.

    This is the per-class confidence the official IIT-AFF evaluator needs to
    build a weighted foreground map; the hard label mask alone cannot express
    it. No metric is computed here.
    """
    best = {}

    for detection in detections:
        mask = np.asarray(detection.mask)

        for class_id in np.unique(mask):
            class_id = int(class_id)

            if class_id <= 0:
                continue

            score = float(detection.score)
            best[class_id] = max(best.get(class_id, 0.0), score)

    return {str(k): v for k, v in sorted(best.items())}


def build_class_mask(detections, height, width, Image, np):
    class_mask = np.zeros((height, width), dtype=np.uint8)

    # Lower confidence first; higher confidence wins overlapping pixels.
    for detection in sorted(detections, key=lambda item: float(item.score)):
        mask = np.asarray(detection.mask)

        if mask.ndim != 2:
            raise ValueError(f"Invalid affordance mask shape: {mask.shape}")

        if mask.min() < 0 or mask.max() > 9:
            raise ValueError("AffKernel mask contains IDs outside IIT-AFF 0-9.")

        if mask.shape != (height, width):
            mask = np.asarray(
                Image.fromarray(mask.astype(np.uint8)).resize(
                    (width, height), Image.NEAREST
                )
            )

        pixels = mask > 0
        class_mask[pixels] = mask[pixels].astype(np.uint8)

    return class_mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--image")
    parser.add_argument("--data-root")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--out-dir")
    parser.add_argument("--split", default="test")
    parser.add_argument("--chunk-index", type=int, default=None)
    parser.add_argument("--chunk-count", type=int, default=None)
    parser.add_argument("--out-mask")
    parser.add_argument("--out-classes")
    parser.add_argument("--out-json")
    # The official IIT-AFF evaluator gates detections at a fixed score of
    # 0.5 (src/solver/det_engine.py); the CLI default of tools/infer.py is
    # 0.6, which is a different protocol. Default here = official evaluator.
    parser.add_argument("--score-thr", type=float, default=0.5)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()

    if args.data_root:
        return run_dataset(args)

    if not args.image or not args.out_mask or not args.out_json:
        parser.error(
            "--image, --out-mask and --out-json are required for a single "
            "image (or pass --data-root for the whole split)."
        )

    repo = Path(args.repo).resolve()
    config = Path(args.config).resolve()
    checkpoint = Path(args.ckpt).resolve()
    image_path = Path(args.image).resolve()
    out_mask = Path(args.out_mask).resolve()
    out_json = Path(args.out_json).resolve()
    out_classes = Path(args.out_classes).resolve() if args.out_classes else None

    for path in (repo, config, checkpoint, image_path):
        if not path.exists():
            raise FileNotFoundError(path)

    if not repo.is_dir():
        raise NotADirectoryError(repo)

    if not 0 <= args.score_thr <= 1 or args.runs < 1 or args.warmup < 0:
        raise ValueError("Invalid benchmark parameters.")

    here = Path(__file__).resolve().parent
    sys.path = [
        entry for entry in sys.path
        if Path(entry or ".").resolve() != here
    ]
    sys.path.insert(0, str(repo))
    os.chdir(repo)

    import numpy as np
    import torch
    from PIL import Image

    # Import order note (official code untouched):
    #   src/__init__.py eagerly imports src.data -> src.data.coco, which uses
    #   torchvision's beta "datapoints" API (torchvision <= 0.15) and raises
    #   ImportError on newer torchvision. Inference never instantiates the
    #   COCO dataset, so the package is imported the way the repository's own
    #   modules import it (src.core / src.nn / src.optim / src.zoo), which is
    #   the same registration order as src/__init__.py minus that dataset.
    import importlib.util as _ilu

    #   A namespace placeholder for "src" lets the subpackages load without
    #   executing src/__init__.py; nothing is modified in the repository.
    import types as _types

    if "src" not in sys.modules:
        _src_pkg = _types.ModuleType("src")
        _src_pkg.__path__ = [str(repo / "src")]
        _src_pkg.__package__ = "src"
        sys.modules["src"] = _src_pkg

    import src.core  # noqa: F401
    import src.nn  # noqa: F401
    import src.optim  # noqa: F401
    import src.zoo  # noqa: F401

    # tools/infer.py is then loaded from its file, so that importing it does
    # not re-trigger the package initialiser.

    _spec = _ilu.spec_from_file_location(
        "affkernel_tools_infer", repo / "tools" / "infer.py"
    )
    _infer_module = _ilu.module_from_spec(_spec)
    # Register before executing: tools/infer.py defines frozen dataclasses,
    # and dataclasses resolves the defining module through sys.modules.
    sys.modules[_spec.name] = _infer_module
    _spec.loader.exec_module(_infer_module)
    AffordanceModel = _infer_module.AffordanceModel

    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"))

    height, width = rgb.shape[:2]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AffordanceModel(str(config), str(checkpoint))

    inference = lambda: model.infer(rgb, score_thresh=args.score_thr)

    timing = measure(
        inference,
        device,
        runs=args.runs,
        warmup=args.warmup,
        model=find_module(model, torch),
        inference_mode=False,
    )

    detections = inference()
    class_mask = build_class_mask(
        detections, height, width, Image, np
    )

    out_mask.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    Image.fromarray((class_mask > 0).astype(np.uint8) * 255).save(out_mask)

    if out_classes:
        out_classes.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(class_mask).save(out_classes)

    result = dict(timing)
    result.update({
        "model": "affkernel",
        "status": "completed",
        "dataset": "IIT-AFF",
        "class_set": "IIT-AFF",
        "class_ids": [int(v) for v in np.unique(class_mask) if v > 0],
        "n_detections": len(detections),
        # De officiele IIT-AFF-meting heeft de per-klasse score nodig, niet
        # alleen de labels: F_beta^w weegt de fout per pixel tegen de afstand
        # tot de ground truth. Daarom gaat de confidentie per klasse mee.
        "class_scores": class_scores(detections, np),
        "boxes": [
            {
                "box_xyxy": [round(float(v), 1) for v in detection.box_xyxy],
                "score": round(float(detection.score), 4),
                "label": int(detection.label),
                "label_name": ["__background__", "bowl", "tvm", "pan", "hammer", "knife", "cup", "drill", "racket", "spatula", "bottle"][int(detection.label)]
                if 0 <= int(detection.label) <= 10 else None,
            }
            for detection in detections
        ],
        "image_hw": [height, width],
        # The official inference helper resizes RGB to MODEL_INPUT_SIZE square
        # before the detector; keep this distinct from the original resolution.
        "input_hw": [640, 640],
        "preprocessing": "RGB resize to 640x640; official AffKernel normalization and postprocessing",
        "precision": "FP32",
        "score_thr": args.score_thr,
        "score_thr_protocol": (
            "official IIT-AFF evaluator gate (0.5)"
            if args.score_thr == 0.5
            else "custom gate, NOT comparable with the official evaluator"
        ),
        "checkpoint": str(checkpoint),
        "config": str(config),
        "device": str(device),
        "timing_scope": "RGB input to detections, including official preprocessing and decoding",
        "class_mask_source": "Detection.mask, native IIT-AFF IDs 0-9",
        # The image and the class order, so the dashboard can draw the class
        # overlay without having to guess either one.
        "input_image": str(Path(args.image).resolve()),
        "binary_mask": str(out_mask),
        "class_mask": str(out_classes) if out_classes else None,
    })

    with out_json.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False, allow_nan=False)

    print(f"Detections: {len(detections)}")
    print(f"IIT-AFF classes: {result['class_ids']}")
    print(f"Results: {out_json}")



# ------------------------------------------------------------------
# Dataset mode: the official IIT-AFF test list, scored with the
# repository's own IITEvaluator.evaluate_affordances_fbw().
# ------------------------------------------------------------------

IIT_AFFORDANCE_CLASSES = [
    "__background__", "contain", "cut", "display", "engine",
    "grasp", "hit", "pound", "support", "w-grasp",
]


def _read_list(path):
    """One official image-list file, as a list of file names."""
    from pathlib import Path as _Path

    path = _Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Official image list not found: {path}")
    return [n.strip() for n in path.read_text().split() if n.strip()]


# Ground truth is read on demand, never kept for the whole split: holding
# 6184 float64 masks of 1024x1024 needs 52 GB and killed the train run with
# numpy.core._exceptions._ArrayMemoryError.
_GT_PATHS: dict = {}
_GT_CACHE: dict = {}
_GT_CACHE_LIMIT = 256


def _ground_truth_mask(label_file):
    """The 1024x1024 class-id mask the IIT-AFF release ships as text."""
    import numpy as np

    return np.loadtxt(label_file, dtype=np.uint8)


def _cached_ground_truth(stem):
    """Read one image's text mask, keeping only the last few in memory."""
    path = _GT_PATHS.get(stem)

    if path is None:
        return None

    if stem in _GT_CACHE:
        return _GT_CACHE[stem]

    mask = _ground_truth_mask(path)

    if len(_GT_CACHE) >= _GT_CACHE_LIMIT:
        _GT_CACHE.clear()

    _GT_CACHE[stem] = mask
    return mask


def run_dataset(args):
    """Score the whole split with the repository's own F_beta^w evaluator.

    The official IITEvaluator expects a dataset object for the class names
    and for the ground-truth path, and per-image predictions keyed by image
    id. The repository's own GT cache (.sm pickles) is not part of the
    release, so the shipped text masks are used instead - they carry exactly
    the same class ids, which is what the evaluator compares against.
    """
    import json
    import os
    import sys
    import time
    from pathlib import Path

    import numpy as np
    from PIL import Image

    repo = Path(args.repo).resolve()
    config = Path(args.config).resolve()
    checkpoint = Path(args.ckpt).resolve()
    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.out_dir or ".").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for path in (repo, config, checkpoint, data_root):
        if not path.exists():
            raise FileNotFoundError(path)

    here = Path(__file__).resolve().parent
    sys.path = [e for e in sys.path if Path(e or ".").resolve() != here]
    sys.path.insert(0, str(repo))
    os.chdir(repo)

    import torch
    import importlib.util as _ilu
    import types as _types

    if "src" not in sys.modules:
        _src_pkg = _types.ModuleType("src")
        _src_pkg.__path__ = [str(repo / "src")]
        _src_pkg.__package__ = "src"
        sys.modules["src"] = _src_pkg

    import src.core  # noqa: F401
    import src.nn  # noqa: F401
    import src.optim  # noqa: F401
    import src.zoo  # noqa: F401

    _spec = _ilu.spec_from_file_location(
        "affkernel_tools_infer", repo / "tools" / "infer.py"
    )
    _infer_module = _ilu.module_from_spec(_spec)
    sys.modules[_spec.name] = _infer_module
    _spec.loader.exec_module(_infer_module)
    AffordanceModel = _infer_module.AffordanceModel

    # src/data/__init__.py pulls in the COCO dataset, which needs
    # torchvision.datapoints (removed in torchvision 0.16). Load the evaluator
    # module directly instead of through the package, exactly as tools/infer.py
    # is loaded. The repository is not modified.
    _eval_spec = _ilu.spec_from_file_location(
        "affkernel_iit_eval", repo / "src" / "data" / "iit" / "iit_eval.py"
    )
    _eval_module = _ilu.module_from_spec(_eval_spec)
    sys.modules[_eval_spec.name] = _eval_module
    _eval_spec.loader.exec_module(_eval_module)
    weighted_fbeta_measure = _eval_module.weighted_fbeta_measure

    # The release ships three official lists. "train" is train_and_val minus
    # val, which is how the repository's own IIT dataset builds it.
    split = (args.split or "test").lower()
    if split == "test":
        names = _read_list(data_root / "test.txt")
    elif split == "val":
        names = _read_list(data_root / "val.txt")
    elif split == "train":
        val = set(_read_list(data_root / "val.txt"))
        names = [n for n in _read_list(data_root / "train_and_val.txt")
                 if n not in val]
    else:
        raise ValueError(
            f"Unknown split '{args.split}'. Use test, val or train."
        )

    if not names:
        raise ValueError(f"The {split} list is empty.")
    if not torch.cuda.is_available():
        raise RuntimeError("Full-dataset evaluation requires a CUDA GPU; refusing to fall back to CPU.")
    # Chunking: the train split is 6184 images, which does not fit in one
    # process on this machine. Each chunk is an independent, honest run over
    # its own slice of the official list.
    if args.chunk_count:
        count = int(args.chunk_count)
        index = int(args.chunk_index or 0)

        if count < 1 or not 0 <= index < count:
            raise ValueError("Invalid --chunk-count / --chunk-index.")

        size = (len(names) + count - 1) // count
        names = names[index * size:(index + 1) * size]
        print(f"[INFO] chunk {index + 1}/{count}: {len(names)} images")

    if args.max_images:
        names = names[: int(args.max_images)]

    model = AffordanceModel(str(config), str(checkpoint))
    device = torch.device("cuda")

    # Accumulate the paper's per-image weighted F-beta scores by class. This
    # uses the repository's exact helper and avoids retaining every full-size
    # predicted instance mask in memory for an entire split.
    fbw_scores_03 = {i: [] for i in range(1, len(IIT_AFFORDANCE_CLASSES))}
    fbw_scores_10 = {i: [] for i in range(1, len(IIT_AFFORDANCE_CLASSES))}

    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    per_image, failures = [], []
    started = time.perf_counter()

    for index, name in enumerate(names):
        stem = Path(name).stem
        image_path = data_root / "rgb" / f"{stem}.jpg"
        label_path = data_root / "affordances_labels" / f"{stem}.txt"

        if not image_path.is_file() or not label_path.is_file():
            failures.append({"index": index, "image": stem,
                             "error": "image or label missing"})
            continue

        try:
            with Image.open(image_path) as image:
                rgb = np.asarray(image.convert("RGB"))

            height, width = rgb.shape[:2]
            detections = model.infer(rgb, score_thresh=args.score_thr)
            class_mask = build_class_mask(
                detections, height, width, Image, np
            )

            # The evaluator matches predictions and ground truth per image
            # and per affordance class, so both go in under the same id.
            gt = _ground_truth_mask(label_path)

            if gt.shape != class_mask.shape:
                gt = np.asarray(
                    Image.fromarray(gt).resize(
                        (class_mask.shape[1], class_mask.shape[0]),
                        Image.NEAREST,
                    )
                )

            # Match IITEvaluator.evaluate_affordances_fbw: union the
            # per-detection masks for each affordance within this image, then
            # apply the repository's weighted F-beta helper when GT is present.
            for class_id in fbw_scores_03:
                gt_class = gt == class_id
                if not gt_class.any():
                    continue
                pred_class = None
                for detection in detections:
                    detected_class = np.asarray(detection.mask) == class_id
                    if pred_class is None:
                        pred_class = detected_class
                    elif pred_class.shape == detected_class.shape:
                        pred_class |= detected_class
                if pred_class is None or pred_class.shape != gt_class.shape:
                    pred_class = np.zeros_like(gt_class)
                pred_class = pred_class.astype(np.float64)
                score_03 = weighted_fbeta_measure(pred_class, gt_class, beta2=0.3)
                score_10 = weighted_fbeta_measure(pred_class, gt_class, beta2=1.0)
                if score_03 is not None:
                    fbw_scores_03[class_id].append(float(score_03))
                    fbw_scores_10[class_id].append(float(score_10))

            np.save(samples_dir / f"{index:05d}_{stem}.npy", class_mask)
            Image.fromarray(class_mask).save(
                samples_dir / f"{index:05d}_{stem}.png"
            )
            gt_visual_path = samples_dir / f"{index:05d}_{stem}_gt.png"
            Image.fromarray(gt.astype(np.uint8)).save(gt_visual_path)

            per_image.append(
                {
                    "index": index,
                    "image": stem,
                    "input_image": str(image_path),
                    "ground_truth_mask": str(gt_visual_path),
                    "mask": str(samples_dir / f"{index:05d}_{stem}.png"),
                    "boxes": [
                        {
                            "box_xyxy": [round(float(v), 1) for v in detection.box_xyxy],
                            "score": round(float(detection.score), 4),
                            "label": int(detection.label),
                            "label_name": ["__background__", "bowl", "tvm", "pan", "hammer", "knife", "cup", "drill", "racket", "spatula", "bottle"][int(detection.label)]
                            if 0 <= int(detection.label) <= 10 else None,
                        }
                        for detection in detections
                    ],
                    "n_detections": len(detections),
                    "classes": sorted(
                        int(v) for v in np.unique(class_mask) if v > 0
                    ),
                }
            )

        except Exception as error:  # noqa: BLE001
            failures.append(
                {"index": index, "image": stem, "error": repr(error)[:300]}
            )

    per_class_fbw_03 = [
        float(np.mean(scores)) for scores in fbw_scores_03.values() if scores
    ]
    per_class_fbw_10 = [
        float(np.mean(scores)) for scores in fbw_scores_10.values() if scores
    ]

    summary = {
        "n_images": len(per_image),
        "n_failed": len(failures),
        "Fbeta_w (b2=0.3)": float(np.mean(per_class_fbw_03)) if per_class_fbw_03 else None,
        "Fbeta_w (b2=1.0)": float(np.mean(per_class_fbw_10)) if per_class_fbw_10 else None,
        "per_class_Fbeta_w_0.3": per_class_fbw_03,
        "per_class_Fbeta_w_1.0": per_class_fbw_10,
        "per_image": per_image,
    }

    result = {
        "status": "completed",
        "model": "AffKernel",
        "dataset": "IIT-AFF",
        "split": split,
        "chunk_index": args.chunk_index,
        "chunk_count": args.chunk_count,
        "protocol": "official IITEvaluator.evaluate_affordances_fbw via weighted_fbeta_measure",
        "checkpoint": str(checkpoint),
        "summary": summary,
        "failures": failures,
    }

    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )

    print(f"[INFO] split {split}: images {len(per_image)}, "
          f"failed {len(failures)}")
    print(f"[INFO] F_beta^w (beta2=0.3): {summary['Fbeta_w (b2=0.3)']}")
    print(f"[INFO] F_beta^w (beta2=1.0): {summary['Fbeta_w (b2=1.0)']}")
    return 0


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
