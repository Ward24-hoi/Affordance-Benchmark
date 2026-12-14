"""
UAD worker (Category 3: instruction-based affordance detection).

Single-image-inferentie met de officiële UAD-predictor.

UAD predicts a dense affordance probability map for the supplied
instruction. The binary mask (single mode) is created by applying --threshold.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

# Imported before sys.path is adjusted, as in the other workers.
from bench_utils import measure

import argparse
import json
import sys
import traceback

import types
from contextlib import contextmanager

import numpy as np
import matplotlib.pyplot as plt
import torch
from PIL import Image


DEFAULT_RUNS = 200
DEFAULT_WARMUP = 20



def parse_bg(text):
    try:
        parts = [int(v) for v in text.split(",")]
        if len(parts) != 3:
            raise ValueError
        return tuple(max(0, min(255, v)) for v in parts)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Use three comma-separated values, e.g. 255,255,255"
        )


def to_rgb(image, bg=(255, 255, 255)):
    """Convert an image to RGB, compositing transparency over bg."""
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        image = image.convert("RGBA")
        canvas = Image.new("RGBA", image.size, tuple(bg) + (255,))
        canvas.alpha_composite(image)
        return canvas.convert("RGB")

    return image.convert("RGB")


@contextmanager
def _guarded_vlm_import(text_embedding_option):
    """Allow importing utils.vlm_utils with only the needed embedding family.

    The official module executes ``from openai import OpenAI`` and builds a
    SentenceTransformer at import time, for *both* embedding options. When the
    dependency of the unused family is missing, that import is stubbed while
    the module (and inference.py, which imports it) is imported, so the
    official implementation still runs with the family the config selects.
    The stubbed class raises if it is ever instantiated. Nothing is installed,
    replaced or modified on disk.
    """
    import builtins
    import importlib.util

    # utils/vlm_utils.py imports BOTH families at module level, so the
    # dependency of whichever family is not selected must be stubbed.
    needed = (
        ("openai", "OpenAI")
        if text_embedding_option == "embeddings_st"
        else ("sentence_transformers", "SentenceTransformer")
    )

    # Both packages are installed here, so nothing needs stubbing at all.
    # Stubbing anyway would break transformers, which probes openai through
    # importlib.util.find_spec and chokes on a module without __spec__.
    if importlib.util.find_spec(needed[0]) is not None:
        yield
        return

    real_import = builtins.__import__

    class _Missing:
        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                f"{needed[0]} is not installed; the "
                f"{text_embedding_option} embedding family is unavailable "
                "in this environment."
            )

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if name.split(".")[0] != needed[0]:
            return real_import(name, globals, locals, fromlist, level)

        # A stubbed module only lives for the duration of the import, so a
        # repeated import gets a fresh stub instead of a partial module.
        for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
            if getattr(sys.modules[key], "_uad_stub", False):
                del sys.modules[key]

        module = types.ModuleType(name)
        setattr(module, needed[1], _Missing)
        module._uad_stub = True
        sys.modules[name] = module

        return module

    preexisting = needed[0] in sys.modules

    builtins.__import__ = guarded

    # The selected family itself must be importable; failing here gives a
    # clear message instead of an obscure error further down.
    try:
        real_import(needed[0])
    except ImportError as error:
        builtins.__import__ = real_import
        raise RuntimeError(
            f"The UAD config selects '{text_embedding_option}', but its "
            f"dependency '{needed[0]}' is not installed in this Python "
            f"environment. Nothing was downloaded or installed."
        ) from error

    try:
        if not preexisting:
            guarded(needed[0])

        yield
    finally:
        builtins.__import__ = real_import

        if not preexisting:
            for key in [k for k in sys.modules
                        if k == needed[0] or k.startswith(needed[0] + ".")]:
                if getattr(sys.modules[key], "_uad_stub", False):
                    del sys.modules[key]


def load_uad(repo, config_path, checkpoint_path, device):
    """Load UAD using the repository's own inference implementation."""

    src_dir = os.path.join(repo, "src")

    # Ensure imports such as `from model.network import ...` resolve
    # from the UAD repository, not from the benchmark project.
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    os.chdir(repo)

    # The embedding family is a property of the checkpoint, not of the code:
    # st_emb.pth uses all-MiniLM-L6-v2 ("embeddings_st"), eval_agd.pth uses
    # OpenAI text-embedding-3-large ("embeddings_oai"). It is read from the
    # config and recorded in the result instead of being hard-coded.
    text_embedding_option = os.environ.get("UAD_TEXT_EMBEDDING") or None

    if text_embedding_option is None:
        # Only the YAML key is needed. utils/file_utils.py imports h5py at
        # module level, which is unrelated to inference, so the config file
        # is read directly with PyYAML (the loader is the same one the
        # repository uses in load_config).
        import yaml

        with open(config_path, "r", encoding="utf-8") as handle:
            text_embedding_option = (
                (yaml.safe_load(handle) or {}).get("text_embedding")
                or "embeddings_st"
            )

    # inference.py imports utils.vlm_utils, so the guard has to be active
    # while inference itself is imported.
    with _guarded_vlm_import(text_embedding_option):
        from inference import AffordanceInference
        from utils.vlm_utils import get_text_embedding_options

    # The checkpoint determines the language-embedding family: st_emb.pth
    # expects all-MiniLM-L6-v2 ("embeddings_st"), eval_agd.pth expects OpenAI
    # text-embedding-3-large ("embeddings_oai"); the option is read from the
    # config and recorded instead of being hard-coded.
    text_embedding_func = get_text_embedding_options(text_embedding_option)

    predictor = AffordanceInference(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        text_embedding_func=text_embedding_func,
    )

    predictor.text_embedding_option = text_embedding_option

    if predictor.device.type != device.type:
        raise RuntimeError(
            f"UAD selected device {predictor.device}, "
            f"but worker selected {device}"
        )

    return predictor


def predict_probability(predictor, image_np, task):
    """Return a float32 probability map at the original image size."""
    probability = predictor.predict(
        image_np,
        task,
        thresh=None,
    )

    probability = np.asarray(probability, dtype=np.float32)

    if probability.ndim != 2:
        raise RuntimeError(
            f"Expected a 2D probability map, got shape {probability.shape}"
        )

    if not np.isfinite(probability).all():
        raise RuntimeError("UAD returned NaN or infinite prediction values")

    return np.clip(probability, 0.0, 1.0)


def run_inference(predictor, image_np, task, threshold):
    """Return binary mask and probability map."""
    probability = predict_probability(predictor, image_np, task)
    mask = (probability >= threshold).astype(np.uint8)
    return mask, probability


UAD_DISAMBIGUATION = {
    ("hit", "axe"): "handle of axe to hold during hitting",
    ("ride", "bicycle"): "region to sit on and push the bicycle",
    ("pour", "cup"): "handle of the cup to hold while pouring",
    ("wash", "cup"): "rim of the cup to wash",
    ("hold", "cup"): "handle to hold the cup",
}


def run_dataset(args):
    """Score AGD20K with the repository's own src/eval_agd.py protocol.

    Same image path, same prompt wording, same resize, same upsample, same
    metrics (cal_kl / cal_sim / cal_nss at threshold 0.1 and 0.5) as
    eval_agd.py. Only the loop over the split is written here, because the
    repository's eval script takes its own agd_root layout.
    """
    import json
    from pathlib import Path as _Path

    import numpy as np
    from PIL import Image

    Path = _Path
    repo = Path(args.repo).resolve()
    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.out_dir or ".").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    split_name = "Unseen" if args.split.lower() == "unseen" else "Seen"
    gt_root = data_root / split_name / "testset" / "GT"
    ego_root = data_root / split_name / "testset" / "egocentric"

    if not gt_root.is_dir():
        raise FileNotFoundError(gt_root)

    items = []

    for action_dir in sorted(p for p in gt_root.iterdir() if p.is_dir()):
        for obj_dir in sorted(p for p in action_dir.iterdir() if p.is_dir()):
            for gt_path in sorted(obj_dir.glob("*.png")):
                img_path = (
                    ego_root / action_dir.name / obj_dir.name
                    / gt_path.name.replace(".png", ".jpg")
                )

                if img_path.is_file():
                    items.append((action_dir.name, obj_dir.name, img_path,
                                  gt_path))

    available_items = len(items)
    start_index = max(0, int(getattr(args, "start_index", 0)))
    if args.max_images:
        limit = int(args.max_images)
        if args.evenly_spaced and limit < available_items:
            # A requested quick subset should cover the split, not just its
            # first sorted action/object folder.
            chosen = np.linspace(0, available_items - 1, limit, dtype=int)
            items = [items[i] for i in chosen]
        else:
            items = items[start_index : start_index + limit]
    elif start_index:
        items = items[start_index:]

    if not items:
        raise ValueError(f"No image/label pairs in {split_name}.")

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Full-dataset evaluation requires a CUDA GPU; refusing to fall back to CPU.")

    device = torch.device(
        "cuda"
    )
    config_path = Path(args.config).resolve()
    checkpoint_path = Path(args.ckpt).resolve()
    predictor = load_uad(repo, config_path, checkpoint_path, device)

    # AGD20K repeats a relatively small set of instruction/object prompts
    # across many images.  The OpenAI embeddings are deterministic, so retain
    # each exact prompt embedding in memory for this run and avoid billing for
    # duplicate embedding requests.  This leaves the official model inputs
    # unchanged while reducing API calls to the number of unique prompts.
    original_embedding_func = predictor.text_embedding_func
    embedding_cache = {}

    def cached_embedding(prompt):
        key = str(prompt)
        if key not in embedding_cache:
            embedding_cache[key] = original_embedding_func(key)
            print(
                f"[API] Cached embedding {len(embedding_cache)}: {key}",
                flush=True,
            )
        return embedding_cache[key]

    predictor.text_embedding_func = cached_embedding

    # The repository's own helpers, used as eval_agd.py uses them.
    sys.path.insert(0, str(repo / "src"))
    from utils.eval_utils import cal_kl, cal_sim, cal_nss

    # output_upsample and resize_to_multiple_of_14 are defined in
    # src/eval_agd.py itself, so that module is loaded for them.
    import importlib.util as _ilu

    _spec = _ilu.spec_from_file_location(
        "uad_eval_agd", repo / "src" / "eval_agd.py"
    )
    _eval_module = _ilu.module_from_spec(_spec)
    sys.modules[_spec.name] = _eval_module
    _spec.loader.exec_module(_eval_module)
    output_upsample = _eval_module.output_upsample
    resize_to_multiple_of_14 = _eval_module.resize_to_multiple_of_14

    samples = out_dir / "samples"
    visual_count = min(5, len(items))
    visual_indices = set(
        np.linspace(0, len(items) - 1, visual_count, dtype=int).tolist()
    ) if visual_count else set()

    per_image, failures = [], []
    lowest_maps = []

    for index, (action, obj, img_path, gt_path) in enumerate(items):
        try:
            img = np.array(Image.open(img_path).convert("RGB"))

            if len(img.shape) == 2:
                img = np.stack([img, img, img], axis=-1)

            prompt = UAD_DISAMBIGUATION.get(
                (action, obj), f"region to {action} the {obj}"
            )

            resized, original_shape = resize_to_multiple_of_14(
                img, max_size=672
            )
            out = predictor.predict(resized, prompt, thresh=None)
            out = output_upsample(out, original_shape, mode="bilinear")
            out = np.clip(out, 1e-3, 1 - (1e-3))

            gt_mask = plt.imread(gt_path)
            kld = cal_kl(out, gt_mask)
            sim = cal_sim(out, gt_mask)
            nss_01 = cal_nss(out, gt_mask, threshold=0.1)
            nss_05 = cal_nss(out, gt_mask, threshold=0.5)

            # Keep only the four lowest-NSS maps in memory.  This makes the
            # dashboard's low-score gallery correspond to this exact run
            # without retaining hundreds of full-resolution heatmaps.
            lowest_maps.append((float(nss_01), index, action, obj,
                                str(img_path), str(gt_path), out.astype(np.float32)))
            lowest_maps.sort(key=lambda item: (item[0], item[1]))
            del lowest_maps[4:]

            prediction_path = None
            if index in visual_indices:
                samples.mkdir(parents=True, exist_ok=True)
                prediction_path = samples / f"{index:05d}_{action}_{obj}.npy"
                np.save(prediction_path, out.astype(np.float32))

            per_image.append({
                "index": index,
                "representative_example": index in visual_indices,
                "image": str(img_path),
                "input_image": str(img_path),
                "ground_truth_heatmap": str(gt_path),
                "heatmap": str(prediction_path) if prediction_path else None,
                "prompt": prompt,
                "kld": float(kld),
                "sim": float(sim),
                "nss": float(nss_01),
                "nss_05": float(nss_05),
            })
        except Exception as error:  # noqa: BLE001
            failures.append({
                "index": index, "image": str(img_path),
                "error": repr(error)[:300],
            })

        if (index + 1) % 25 == 0 or index + 1 == len(items):
            print(
                f"[PROGRESS] {split_name}: {index + 1}/{len(items)} "
                f"images; {len(per_image)} scored, {len(failures)} failed",
                flush=True,
            )

    if not per_image:
        raise RuntimeError(
            f"No image scored ({len(failures)} failures). "
            f"First: {failures[0]['error'] if failures else 'none'}"
        )

    summary = {
        "KLD": float(np.mean([r["kld"] for r in per_image])),
        "SIM": float(np.mean([r["sim"] for r in per_image])),
        "NSS": float(np.mean([r["nss"] for r in per_image])),
        "NSS@0.5": float(np.mean([r["nss_05"] for r in per_image])),
        "n_images": len(per_image),
        "n_failed": len(failures),
        "per_image": per_image,
    }

    # Save the per-image prediction maps for the objective low-score examples
    # in the same sidecar format used by the Results gallery.
    samples.mkdir(parents=True, exist_ok=True)
    low_map_paths = {}
    low_scores = {}
    for score, index, action, obj, image_path, gt_path, probability in lowest_maps:
        matching_row = next((row for row in per_image if row["index"] == index), None)
        if matching_row is None:
            continue
        prediction_path = samples / f"{index:05d}_{action}_{obj}.npy"
        if not prediction_path.is_file():
            np.save(prediction_path, probability)
        matching_row["heatmap"] = str(prediction_path)
        low_map_paths[gt_path] = str(prediction_path)
        low_scores[gt_path] = score

    (out_dir / "lowest_visuals.json").write_text(
        json.dumps({
            "selected": list(low_map_paths),
            "maps": low_map_paths,
            "scores": low_scores,
        }, indent=2),
        encoding="utf-8",
    )

    result = {
        "status": "completed",
        "model": "UAD",
        "dataset": "AGD20K",
        "split": split_name,
        "protocol": "src/eval_agd.py (cal_kl / cal_sim / cal_nss)",
        "evaluation_scope": (
            "full" if len(per_image) == available_items else "deterministic_subset"
        ),
        "evaluated_images": len(per_image),
        "available_labelled_images": available_items,
        "subset_start_index": start_index if len(per_image) != available_items else None,
        "subset_selection": (
            "evenly spaced across official split"
            if args.evenly_spaced and args.max_images and args.max_images < available_items
            else "contiguous chunk in official split order"
            if len(per_image) != available_items
            else "all official split image-label pairs"
        ),
        "checkpoint_variant": (
            "official_openai"
            if Path(args.ckpt).name == "eval_agd.pth"
            else "local_sentence_transformer"
        ),
        "text_embedding_option": predictor.text_embedding_option,
        "text_encoder": {
            "embeddings_st": "all-MiniLM-L6-v2",
            "embeddings_oai": "text-embedding-3-large",
        }.get(predictor.text_embedding_option, "unknown"),
        "openai_embedding_api_calls": len(embedding_cache),
        "unique_text_prompts": len(embedding_cache),
        "embedding_cache_policy": "one API call per unique prompt; reused within this run",
        "paper_comparable": (
            Path(args.ckpt).name == "eval_agd.pth"
            and predictor.text_embedding_option == "embeddings_oai"
        ),
        "paper_comparability_note": (
            "Official eval_agd.pth and OpenAI text-embedding-3-large; "
            "dataset coverage is reported separately."
            if Path(args.ckpt).name == "eval_agd.pth"
            and predictor.text_embedding_option == "embeddings_oai"
            else "Local st_emb checkpoint; not the paper's official "
            "AGD20K evaluation encoder/checkpoint pair."
        ),
        "representative_indices": sorted(visual_indices),
        "summary": summary,
        "failures": failures,
    }

    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )

    print(f"[INFO] {split_name}: images {len(per_image)}, "
          f"failed {len(failures)}")
    print(f"[INFO] KL: {summary['KLD']}, SIM: {summary['SIM']}, "
          f"NSS: {summary['NSS']}, NSS_05: {summary['NSS@0.5']}")
    return 0


def main():
    global _OUT_DIR

    parser = argparse.ArgumentParser(
        description="UAD instruction-based affordance worker"
    )

    parser.add_argument("--repo", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument(
        "--config",
        default=os.path.join("configs", "st_emb.yaml"),
    )

    # single-image mode
    parser.add_argument("--image", default=None)
    parser.add_argument("--out-mask", default=None)
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--out-heat", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--split", default="unseen")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--evenly-spaced", action="store_true")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument(
        "--task",
        default=None,
        help='Free-text affordance instruction, e.g. "twist open"',
    )
    parser.add_argument("--threshold", type=float, default=0.5)

    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--bg", type=parse_bg, default=(255, 255, 255))

    args = parser.parse_args()

    if args.data_root:
        return run_dataset(args)

    for needed in ("image", "task", "out_mask", "out_json"):
        if getattr(args, needed) is None:
            parser.error("--%s is verplicht" % needed.replace("_", "-"))

    if not args.task.strip():
        raise ValueError("--task must contain a non-empty instruction")

    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("--threshold must be between 0 and 1")

    if args.runs < 1 or args.warmup < 0:
        raise ValueError("--runs must be >= 1 and --warmup must be >= 0")

    repo = os.path.abspath(args.repo)
    checkpoint = os.path.abspath(args.ckpt)
    config_path = os.path.abspath(
        os.path.join(repo, args.config)
        if not os.path.isabs(args.config)
        else args.config
    )

    required = [
        (repo, "UAD repository"),
        (checkpoint, "checkpoint"),
        (config_path, "config"),
    ]

    image_path = os.path.abspath(args.image)
    output_mask = os.path.abspath(args.out_mask)
    output_json = os.path.abspath(args.out_json)
    output_heat = (
        os.path.abspath(args.out_heat) if args.out_heat else None
    )
    required.append((image_path, "input image"))

    for path, description in required:
        if not os.path.exists(path):
            raise FileNotFoundError(f"{description} not found: {path}")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # The current UAD DINO loader calls .cuda() internally.
    if device.type != "cuda":
        raise RuntimeError(
            "This UAD implementation loads DINOv2 with .cuda(). "
            "A CUDA-compatible GPU is required unless img_utils.py "
            "is modified for CPU execution."
        )

    print("=" * 60)
    print("[INFO] Model: UAD")
    print("[INFO] Device:", device)
    print("[INFO] Repository:", repo)
    print("[INFO] Config:", config_path)
    print("[INFO] Checkpoint:", checkpoint)
    print("=" * 60)

    predictor = load_uad(
        repo,
        config_path,
        checkpoint,
        device,
    )

    # SINGLE-IMAGE MODE
    # ========================================================

    print("[INFO] Instruction:", args.task)
    print("[INFO] Threshold:", args.threshold)

    image = to_rgb(Image.open(image_path), args.bg)
    image_np = np.asarray(image)
    height, width = image_np.shape[:2]

    print("[INFO] Input image:", image_np.shape)

    # Model-only scope: DINOv2 image encoder + UAD decoder. The local text
    # encoder (SentenceTransformer) is text processing, so it is excluded from
    # the parameter count AND from the standardised latency (perf_probe.py
    # filters it out as well). Params and latency now describe the same thing.
    parameter_modules = torch.nn.ModuleList([
        predictor.model,
        predictor.dino,
    ])
    parameter_components = {
        "uad_decoder": sum(p.numel() for p in predictor.model.parameters()) / 1e6,
        "dino_image_encoder": sum(p.numel() for p in predictor.dino.parameters()) / 1e6,
    }

    # Reported separately for transparency; NOT part of the total.
    excluded_components = {}
    if predictor.text_embedding_option == "embeddings_st":
        vlm_utils = sys.modules.get("utils.vlm_utils")
        text_encoder = getattr(vlm_utils, "sentence_transformer_model", None)
        if text_encoder is not None:
            excluded_components["local_text_encoder"] = round(
                sum(p.numel() for p in text_encoder.parameters()) / 1e6, 6
            )

    # Warm-up and timed inference use the same prediction function.
    # UAD does not update cluster buffers, so inference_mode=True is safe.
    timing_stats = measure(
        lambda: run_inference(
            predictor,
            image_np,
            args.task,
            args.threshold,
        ),
        device,
        runs=args.runs,
        warmup=args.warmup,
        model=parameter_modules,
        inference_mode=True,
    )
    timing_stats["parameter_components_m"] = {
        name: round(value, 6) for name, value in parameter_components.items()
    }
    timing_stats["parameter_components_excluded_m"] = excluded_components
    timing_stats["parameter_count_scope"] = (
        "Model-only: DINOv2 image encoder + UAD decoder; text encoder "
        "(local or cloud) excluded"
    )

    # Run once more to obtain the output files.
    with torch.inference_mode():
        prediction, probability = run_inference(
            predictor,
            image_np,
            args.task,
            args.threshold,
        )

    if prediction.shape != (height, width):
        raise RuntimeError(
            f"Output mask shape {prediction.shape} does not match "
            f"input image size {(height, width)}"
        )

    # Save binary mask as 0/255.
    os.makedirs(os.path.dirname(output_mask) or ".", exist_ok=True)
    Image.fromarray(prediction * 255).save(output_mask)

    # Save probability heatmap as grayscale 0-255, if requested.
    if output_heat:
        os.makedirs(os.path.dirname(output_heat) or ".", exist_ok=True)
        heat = np.round(probability * 255.0).astype(np.uint8)
        Image.fromarray(heat, mode="L").save(output_heat)

    n_positive = int(prediction.sum())
    total_pixels = int(prediction.size)

    stats = {
        "model": "UAD",
        "category": 3,
        "task": args.task,
        "threshold": args.threshold,
        # Official transform_imgs doubles H/W and rounds down to DINOv2's
        # patch-size grid. This is the tensor size actually seen by DINO.
        "input_hw": [(height * 2 // 14) * 14, (width * 2 // 14) * 14],
        "image_hw": [height, width],
        "preprocessing": "Official transform_imgs: 2x image scale, DINOv2 14-pixel patch grid, ImageNet normalization",
        "output_hw": list(prediction.shape),
        "mask_pixels": n_positive,
        "mask_pixel_ratio": round(
            n_positive / max(total_pixels, 1), 6
        ),
        "probability_min": round(float(probability.min()), 6),
        "probability_max": round(float(probability.max()), 6),
        "probability_mean": round(float(probability.mean()), 6),
        "runs": args.runs,
        "benchmark_repetitions": args.runs,
        "warmup_iterations": args.warmup,
        "precision": "fp32",
        "text_embedding_option": getattr(
            predictor, "text_embedding_option", "unknown"
        ),
        "text_encoder": {
            "embeddings_st": "all-MiniLM-L6-v2",
            "embeddings_oai": "text-embedding-3-large",
        }.get(getattr(predictor, "text_embedding_option", ""), "unknown"),
        "image_encoder": "from config (dino_model_type)",
        "checkpoint": checkpoint,
        "config": config_path,
        "timing_scope": (
            "Via perf_probe: GPU time inside DINOv2 + UAD decoder only "
            "(see latency_scope). Run directly without the probe: "
            "end-to-end incl. preprocessing and text embedding."
        ),
        "hardware": "GPU" if device.type == "cuda" else "CPU",
        "heatmap_saved": output_heat is not None,
    }

    stats.update(timing_stats)

    # Keep a consistent, convenient inference_ms field.
    if "ms_mean" in timing_stats:
        stats["inference_ms"] = round(
            float(timing_stats["ms_mean"]), 4
        )

    os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)

    with open(output_json, "w", encoding="utf-8") as file:
        json.dump(stats, file, indent=4)

    print("=" * 60)
    print("[RESULT]", json.dumps(stats, indent=4))
    print("[INFO] Mask saved:", output_mask)

    if output_heat:
        print("[INFO] Heatmap saved:", output_heat)

    print("[INFO] JSON saved:", output_json)
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()


        sys.exit(1)