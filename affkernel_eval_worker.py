"""Official IIT-AFF F_beta^w for AffKernel, using the repository's own code.

Nothing in this file computes a metric. The weighted F-measure is
``src.data.iit.iit_eval.weighted_fbeta_measure`` from the AffKernel
repository, imported as-is, and the aggregation follows the repository's own
``evaluate_affordances_fbw``: per image, the union of the GT masks of a class
against the union of the predicted masks of that class, then the mean over
images, then the mean over classes.

The paper reports this metric under two conventions, and both are produced
here from one forward pass per image:

    beta^2 = 0.3   the AffordanceNet / IIT-AFF convention (tools/train.py)
    beta^2 = 1.0   the paper's primary number (tools/decompose_fbw_gap.py)

Usage:

    python affkernel_eval_worker.py --repo <affkernel> --ckpt <pth>
        --config <yml> --data-root <IIT_Affordances_2017> --out-dir <dir>
        [--max-images N] [--split val]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np
from PIL import Image


AFFORDANCE_CLASSES = (
    "__background__", "contain", "cut", "display", "engine",
    "grasp", "hit", "pound", "support", "w-grasp",
)


def load_metric(path):
    """Load weighted_fbeta_measure() from the repository file, unmodified."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_iit_eval", path)
    module = importlib.util.module_from_spec(spec)

    # iit_eval.py itself only needs numpy/scipy, so a direct file load works
    # where importing the src package does not.
    spec.loader.exec_module(module)

    return module.weighted_fbeta_measure


def write_progress(out_dir, **fields):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "progress.json")
    current = {}

    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as handle:
                current = json.load(handle)
        except Exception:
            current = {}

    current.update(fields)

    with open(path, "w", encoding="utf-8") as handle:
        json.dump(current, handle, indent=2)


def load_split(data_root, split):
    """Image stems of one split, from the IIT-AFF split files."""
    candidates = [
        os.path.join(data_root, f"{split}.txt"),
        os.path.join(data_root, "..", f"{split}.txt"),
    ]

    for path in candidates:
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as handle:
                stems = [
                    line.strip().split()[0]
                    for line in handle
                    if line.strip()
                ]
            return [stem for stem in stems if stem]

    raise FileNotFoundError(f"Geen splitbestand {split}.txt in {data_root}")


def image_path(data_root, stem):
    for folder, extension in (("rgb", ".jpg"), ("rgb", ".png")):
        path = os.path.join(data_root, folder, stem + extension)

        if os.path.isfile(path):
            return path

    return None


def gt_mask_paths(data_root, stem, class_name):
    """GT mask files of one image for one affordance class.

    IIT-AFF ships its masks as .png files per affordance under
    affordances_labels/<affordance>/ with the image stem as file name. A
    single image can carry several instances of the same class, so a list is
    returned and the union is taken.
    """
    folder = os.path.join(data_root, "affordances_labels", class_name)

    if not os.path.isdir(folder):
        return []

    matches = []

    for name in os.listdir(folder):
        stem_part, _extension = os.path.splitext(name)

        if stem_part == stem or stem_part.startswith(stem + "_"):
            matches.append(os.path.join(folder, name))

    return matches


def build_prediction_maps(detections, height, width, np):
    """Per class id, the confidence-weighted foreground map of one image.

    The IIT-AFF metric takes a soft foreground map, not a binary mask: the
    detection score scales the mask so a low-confidence region counts as a
    weaker claim. Each pixel keeps the strongest class that covers it.
    """
    maps = {}

    for detection in detections:
        score = float(detection.score)
        mask = np.asarray(detection.mask)

        if mask.ndim != 2:
            continue

        if mask.shape != (height, width):
            mask = np.asarray(
                Image.fromarray(mask.astype(np.uint8)).resize(
                    (width, height), Image.NEAREST
                )
            )

        for class_id in np.unique(mask):
            class_id = int(class_id)

            if class_id <= 0:
                continue

            layer = maps.setdefault(
                class_id, np.zeros((height, width), dtype=np.float64)
            )
            pixels = mask == class_id
            layer[pixels] = np.maximum(layer[pixels], score)

    return maps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--score-thr", type=float, default=0.5)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--betas", nargs="+", type=float, default=[0.3, 1.0],
        help="beta^2 values to report (0.3 = AffordanceNet, 1.0 = paper)",
    )
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    repo = os.path.abspath(args.repo)
    sys.path.insert(0, repo)
    sys.path.insert(0, os.path.join(repo, "tools"))

    # src/__init__.py eagerly imports src.data -> src.data.coco, which needs
    # torchvision's removed "datapoints" API, and both the official metric and
    # tools/infer.py import from "src". A namespace placeholder for "src" plus
    # the submodules they actually use skips that dataset while loading
    # everything else from the repository untouched. Nothing is modified.
    import importlib.util as _ilu
    import types as _types

    if "src" not in sys.modules:
        package = _types.ModuleType("src")
        package.__path__ = [os.path.join(repo, "src")]
        package.__package__ = "src"
        sys.modules["src"] = package

    import src.core  # noqa: F401
    import src.misc  # noqa: F401
    import src.nn  # noqa: F401
    import src.optim  # noqa: F401
    import src.zoo  # noqa: F401

    weighted_fbeta_measure = load_metric(
        os.path.join(repo, "src", "data", "iit", "iit_eval.py")
    )

    # Load tools/infer.py from its file so importing it does not re-trigger
    # the package initialiser.
    infer_spec = _ilu.spec_from_file_location(
        "affkernel_tools_infer", os.path.join(repo, "tools", "infer.py")
    )
    infer_module = _ilu.module_from_spec(infer_spec)
    sys.modules[infer_spec.name] = infer_module
    infer_spec.loader.exec_module(infer_module)
    AffordanceModel = infer_module.AffordanceModel

    data_root = os.path.abspath(args.data_root)
    stems = load_split(data_root, args.split)
    limit = int(args.max_images) if args.max_images else len(stems)
    stems = stems[:limit]

    write_progress(
        out_dir, status="running", phase="loading model",
        total=len(stems), done=0,
    )

    model = AffordanceModel(str(args.config), str(args.ckpt))

    # per beta^2 -> per class -> list of per-image scores
    scores = {
        float(beta2): {name: [] for name in AFFORDANCE_CLASSES if name != "__background__"}
        for beta2 in args.betas
    }
    failures = []
    started = time.perf_counter()

    for index, stem in enumerate(stems):
        try:
            path = image_path(data_root, stem)

            if path is None:
                raise FileNotFoundError(f"geen afbeelding voor {stem}")

            rgb = np.asarray(Image.open(path).convert("RGB"))
            height, width = rgb.shape[:2]
            detections = model.infer(rgb, score_thresh=args.score_thr)
            predicted = build_prediction_maps(detections, height, width, np)

            for class_id, class_name in enumerate(AFFORDANCE_CLASSES):
                if class_id == 0:
                    continue

                gt_files = gt_mask_paths(data_root, stem, class_name)

                if not gt_files:
                    continue

                union = None

                for gt_file in gt_files:
                    mask = np.asarray(
                        Image.open(gt_file).convert("L")
                    ) > 127

                    if mask.shape != (height, width):
                        mask = np.asarray(
                            Image.fromarray(mask.astype(np.uint8) * 255).resize(
                                (width, height), Image.NEAREST
                            )
                        ) > 127

                    union = mask if union is None else (union | mask)

                if union is None or not union.any():
                    continue

                foreground = predicted.get(
                    class_id, np.zeros((height, width), dtype=np.float64)
                )

                for beta2 in args.betas:
                    value = weighted_fbeta_measure(
                        foreground, union, beta2=beta2
                    )

                    if value is not None:
                        scores[beta2][class_name].append(value)

        except Exception as error:
            failures.append(f"{stem}: {type(error).__name__}: {error}")

        write_progress(
            out_dir, status="running", phase="evaluating",
            total=len(stems), done=index + 1,
            percent=round(100.0 * (index + 1) / max(1, len(stems)), 1),
            last_image=stem,
        )

    summary = {}
    per_class = {}

    for beta2, by_class in scores.items():
        class_means = {
            name: float(np.mean(values))
            for name, values in by_class.items()
            if values
        }
        per_class[f"beta2={beta2}"] = class_means
        summary[f"Fbeta_w_beta2={beta2}"] = (
            float(np.mean(list(class_means.values()))) if class_means else None
        )

    result = {
        "status": "completed" if summary else "failed",
        "model": "affkernel",
        "dataset": "IIT-AFF",
        "split": args.split,
        "metric_family": "official",
        "protocol": (
            "AffKernel src/data/iit/iit_eval.py weighted_fbeta_measure, "
            "aggregated as evaluate_affordances_fbw"
        ),
        "official_metrics": summary,
        "per_class": per_class,
        "score_threshold": args.score_thr,
        "n_images": len(stems),
        "n_failures": len(failures),
        "failures": failures[:20],
        "wall_time_s": round(time.perf_counter() - started, 2),
    }

    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    write_progress(
        out_dir, status=result["status"], phase="done",
        total=len(stems), done=len(stems), percent=100.0,
    )

    print(json.dumps(summary, indent=2))

    return 0 if summary else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
