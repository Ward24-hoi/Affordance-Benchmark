"""
Afford-X worker (Category 3: task-driven affordance reasoning).

Same contract as the other workers:
    --image, --out-mask, --out-json, --runs, --warmup, --bg
    writes: a binary mask at the ORIGINAL image size (0/255) and a JSON
    with the efficiency statistics produced by bench_utils.measure().

Extra arguments:
    --task        COCO-Tasks task: number 1-14 or its name, e.g.
                  "sit comfortably on" (= 2). The model was trained on these
                  14 tasks only (cluster centers are per task).
    --threshold   score threshold for an instance to count as "suitable"
    --af-args=... flags for the repo's own argument parser (copy them from
                  scripts/distillation/eval_distill_mask.sh, without the
                  path / resume flags). Pass with "=".
    --inspect     build the model, run ONE forward pass, print the result
                  structure and exit.

Inference follows engine.evaluate():
    1. model(samples, captions, encode_and_save=True)
    2. cluster_criterion.infer_choice(cache, dataset_names, captions)
    3. model(samples, captions, encode_and_save=False, memory_cache=cache)
    4. postprocessors["bbox"] then postprocessors["segm"] (from the repo)
"""

import os

# The Afford-X repo opens a matplotlib window while running; a
# non-interactive backend turns plt.show() into a no-op.
os.environ.setdefault("MPLBACKEND", "Agg")

# VOOR de sys.path-opschoning in main(), anders is bench_utils niet te vinden.
from bench_utils import measure

import argparse
import json
import shlex
import sys
import time
import traceback
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image


DEFAULT_REPETITIONS = 200
DEFAULT_WARMUP = 20

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Fallback copy of datasets/tdod.py:load_tasks() (default branch).
TASKS_FALLBACK = {
    1: 'step on ',
    2: 'sit comfortably on ',
    3: 'place flowers in ',
    4: 'get potatoes out of fire with ',
    5: 'water plant with ',
    6: 'get lemon out of tea with ',
    7: 'dig hole with ',
    8: 'open bottle of beer with ',
    9: 'open parcel with ',
    10: 'serve wine with ',
    11: 'pour sugar with ',
    12: 'smear butter with ',
    13: 'extinguish fire with ',
    14: 'pound carpet with ',
}

# Filled in by build_afford_x().
_STATE = {}


# ============================================================
# IMAGE HELPERS
# ============================================================

def to_rgb(img, bg=(255, 255, 255)):
    if img.mode in ("RGBA", "LA") or "transparency" in img.info:
        img = img.convert("RGBA")
        canvas = Image.new("RGBA", img.size, tuple(bg) + (255,))
        canvas.alpha_composite(img)
        return canvas.convert("RGB")

    return img.convert("RGB")


def parse_bg(text):
    try:
        parts = [int(v) for v in text.split(",")]
        if len(parts) != 3:
            raise ValueError
        return tuple(max(0, min(255, v)) for v in parts)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Gebruik drie getallen, bijv. 255,255,255"
        )


def preprocess(image, short_side, max_size, device):
    """
    PIL RGB -> normalised [1,3,H,W] tensor.
    Same as the repo's eval transform: RandomResize([800], max_size=1333)
    + ToTensor + Normalize(ImageNet).
    """

    from torchvision.transforms import functional as TF

    w, h = image.size
    scale = short_side / min(w, h)

    if max(w, h) * scale > max_size:
        scale = max_size / max(w, h)

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = image.resize((new_w, new_h), Image.BILINEAR)

    tensor = TF.normalize(
        TF.to_tensor(resized), IMAGENET_MEAN, IMAGENET_STD
    )

    return tensor.unsqueeze(0).to(device), (new_h, new_w)


# ============================================================
# TASK / CAPTION
# ============================================================

def get_tasks(af_args_ns):
    """Task dict exactly as the repo builds it (falls back to a copy)."""

    try:
        from datasets.tdod import load_tasks
        return load_tasks(af_args_ns)
    except Exception as exc:
        print("[INFO] load_tasks() not importable "
              f"({type(exc).__name__}); using built-in task list")
        return TASKS_FALLBACK


def resolve_task(task_text, tasks):
    """'2' / 'sit comfortably on' -> (2, 'sit comfortably on ')."""

    text = task_text.strip()

    if text.isdigit():
        task_id = int(text)
    else:
        wanted = text.lower()
        task_id = next(
            (k for k, v in tasks.items() if v.strip().lower() == wanted),
            None,
        )

    if task_id not in tasks:
        names = "\n".join(f"  {k}: {v.strip()}" for k, v in tasks.items())
        raise ValueError(
            f"Unknown task {task_text!r}. Use a number or one of:\n{names}"
        )

    return task_id, tasks[task_id]


# ============================================================
# MODEL LOADING
# ============================================================

def _split_flags(text):
    """Split a flag string on whitespace but keep one Windows path together.

    A Windows path may contain a space, so a plain .split() cut the dataset
    config in two and the repository then received
    "C:Userswardkgithub-referencesaffordanceAfford-Xconfigstdod_coco.json" -
    which is why the config was reported as missing.
    """
    tokens = []
    current = ""
    quoted = False

    for char in (text or ""):
        if char == '"':
            quoted = not quoted
            continue

        if char.isspace() and not quoted:
            if current:
                tokens.append(current)
                current = ""
            continue

        current += char

    if current:
        tokens.append(current)

    return tokens


def build_afford_x(ckpt, device, af_args):

    # DEVIATION: the repo's main.py hardcodes
    #   os.chdir('/home/yuyang/dev/afford-x/AffordX-main')
    # at import time. Neutralised for the duration of the import.
    real_chdir = os.chdir
    os.chdir = lambda path: None

    try:
        import main as afford_main
    finally:
        os.chdir = real_chdir

    # DEVIATION: models/postprocessors.py does `from IPython import embed`
    # (unused). Provide a stub when IPython is not installed.
    try:
        import IPython  # noqa: F401
    except ImportError:
        stub = types.ModuleType("IPython")
        stub.embed = lambda *a, **k: None
        sys.modules["IPython"] = stub
        print("[INFO] IPython not installed - stub inserted")

    from models import build_model
    from models.postprocessors import build_postprocessors

    parser = argparse.ArgumentParser(
        parents=[afford_main.get_args_parser()]
    )
    # shlex.split() treats a backslash as an escape, so on Windows every
    # "C:\\Users\\wardk" became "C:Userswardk" and the dataset config was
    # never found. _split_flags keeps the path as it was typed.
    args = parser.parse_args(_split_flags(af_args))
    args.device = str(device)

    config = getattr(args, "dataset_config", None)

    if config:
        with open(config, "r", encoding="utf-8") as file:
            vars(args).update(json.load(file))

        print("[INFO] dataset_config applied:", config)

    # The released weights are the mask variant, trained with the
    # "smallconv" segmentation head; models/mdetr.py asserts that
    # mask_model != "none" whenever masks are on. Read from the checkpoint
    # itself instead of guessing.
    if hasattr(args, "masks") and not args.masks:
        args.masks = True
        print("[INFO] args.masks forced to True")

    if getattr(args, "mask_model", "none") == "none":
        args.mask_model = "smallconv"
        print("[INFO] args.mask_model forced to 'smallconv'")

    # DEVIATION: ClusterCriterion.__init__ calls
    # torch.distributed.get_world_size(), so a process group is needed.
    import socket
    import torch.distributed as dist

    if not dist.is_initialized():
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]

        # File-store instead of the TCP store: the TCP store wants libuv,
        # which this Windows torch build does not have. A single process
        # needs no rendezvous at all, only the process group.
        import tempfile

        store_file = os.path.join(tempfile.gettempdir(), "affordx_pg_store")

        if os.path.exists(store_file):
            os.remove(store_file)

        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{store_file}",
            world_size=1,
            rank=0,
        )

        print("[INFO] Single-process distributed group initialised")

    # main.py:390 -> model, criterion, cluster_criterion, weight_dict
    built = build_model(args)
    model = built[0]
    cluster = built[2] if len(built) > 2 else None

    print("[INFO] build_model returned:", [type(p).__name__ for p in built])

    checkpoint = torch.load(ckpt, map_location="cpu")
    print("[INFO] Checkpoint top-level keys:", list(checkpoint)[:10])

    # eval_distill_mask.sh runs with --ema: use the EMA weights.
    key = "model_ema" if "model_ema" in checkpoint else "model"
    print("[INFO] Using checkpoint key:", key)

    result = model.load_state_dict(checkpoint[key], strict=False)

    print(
        f"[INFO] Checkpoint loaded | missing: {len(result.missing_keys)} | "
        f"unexpected: {len(result.unexpected_keys)}"
    )

    if result.missing_keys:
        print("[INFO] Missing (first 5):", result.missing_keys[:5])

    if result.unexpected_keys:
        print("[INFO] Unexpected (first 5):", result.unexpected_keys[:5])

    # Cluster: feature bank + cluster centers (buffers). Like main.py:402/571
    # and engine.evaluate(): .to(device), load_state_dict, .eval().
    # syn_memory() is NOT called: with world_size=1 it is a no-op.
    if args.cluster:
        if cluster is None:
            raise RuntimeError("--cluster set but build_model gave no "
                               "cluster_criterion")

        cluster.to(device)

        if checkpoint.get("cluster_criterion") is not None:
            res = cluster.load_state_dict(
                checkpoint["cluster_criterion"], strict=False
            )
            print(
                f"[INFO] Cluster state loaded | missing: "
                f"{len(res.missing_keys)} | unexpected: "
                f"{len(res.unexpected_keys)}"
            )
        else:
            print("[WARN] checkpoint has no 'cluster_criterion'")

        cluster.eval()

    _STATE["args"] = args
    _STATE["cluster"] = cluster
    _STATE["post"] = build_postprocessors(args, "tdod")

    model.to(device)
    model.eval()

    return model, args


# ============================================================
# FORWARD + DECODE
# ============================================================

def make_samples(tensor):
    """[1,3,H,W] tensor -> NestedTensor (single image, so no padding)."""

    import util.misc as misc

    fn = getattr(misc, "nested_tensor_from_tensor_list", None)

    if fn is not None:
        return fn([tensor[0]])

    nested = getattr(misc, "NestedTensor", None)

    if nested is None:
        raise ImportError(
            "util.misc has neither nested_tensor_from_tensor_list nor "
            "NestedTensor. Run in the Afford-X folder: "
            "Select-String -Path util\\*.py,datasets\\*.py -Pattern "
            "'NestedTensor|def collate'"
        )

    # DETR convention: mask True = padding. One image -> all False.
    mask = torch.zeros(
        (tensor.shape[0],) + tuple(tensor.shape[-2:]),
        dtype=torch.bool,
        device=tensor.device,
    )

    return nested(tensor, mask)


def forward(model, tensor, caption, dataset_name, orig_hw, new_hw):
    """Mirror of engine.evaluate(), batch size 1. Returns postprocessed results."""

    args = _STATE["args"]
    cluster = _STATE["cluster"]
    post = _STATE["post"]
    device = tensor.device

    samples = make_samples(tensor)

    cache = model(samples, [caption], encode_and_save=True)

    if args.cluster:
        cache = cluster.infer_choice(cache, [dataset_name], [caption])

    outputs = model(
        samples, [caption], encode_and_save=False, memory_cache=cache
    )

    orig_sizes = torch.tensor([list(orig_hw)], device=device)
    new_sizes = torch.tensor([list(new_hw)], device=device)

    results = post["bbox"](outputs, orig_sizes)

    if "segm" in post:
        results = post["segm"](results, outputs, orig_sizes, new_sizes)

    return results


def decode(results, threshold, orig_hw, instance_archive=None):
    """
    results[0] -> (union mask [H,W] uint8 at original size, detections).
    Instances with score (= 1 - P(no-object)) > threshold are kept.
    """

    res = results[0]
    scores = res["scores"].detach().cpu()
    labels = res["labels"].detach().cpu()
    boxes = res["boxes"].detach().cpu()
    masks = res["masks"]                       # [nq, 1, H, W] bool (cpu)

    keep = scores > threshold
    # Highest suitability the model assigned at all, so a user can see that it
    # looked and how far below the cut it landed instead of only "0 objects".
    best_score = float(scores.max()) if scores.numel() else 0.0

    if keep.any():
        union = masks[keep].any(dim=0)[0].to(torch.uint8)
    else:
        union = torch.zeros(tuple(orig_hw), dtype=torch.uint8)

    detections = [
        {
            "score": float(scores[i]),
            "category_id": int(labels[i]),
            "box_xyxy": [round(float(v), 1) for v in boxes[i]],
            # Keep the corresponding unthresholded instance-mask index so
            # robustness evaluation can compare a perturbed run with its
            # clean prediction used as pseudo-ground-truth.
            "mask_index": int(i),
        }
        for i in keep.nonzero().flatten().tolist()
    ]

    detections.sort(key=lambda d: -d["score"])

    mask_predictions = []
    if instance_archive:
        # Retain the official instance masks and confidence/category values
        # for optional COCO-style mask AP on manually annotated uploads.
        # This is deliberately independent of the preview confidence cutoff:
        # AP ranks all model outputs, as the official evaluator does.
        archive_path = os.path.abspath(instance_archive)
        os.makedirs(os.path.dirname(archive_path), exist_ok=True)
        binary_masks = (masks[:, 0].numpy() > 0.5).astype(np.uint8)
        np.savez_compressed(archive_path, masks=binary_masks)
        mask_predictions = [
            {
                "score": float(scores[index]),
                "category_id": int(labels[index]),
                "mask_archive": archive_path,
                "mask_index": index,
                "box_xyxy": [round(float(v), 1) for v in boxes[index]],
            }
            for index in range(int(scores.numel()))
        ]

    return union.numpy(), detections, best_score, mask_predictions


def run_inference(model, tensor, caption, dataset_name,
                  orig_hw, new_hw, threshold, instance_archive=None):

    # no_grad instead of inference_mode: infer_choice()/kmeans may update
    # buffers in place.
    with torch.no_grad():
        results = forward(
            model, tensor, caption, dataset_name, orig_hw, new_hw
        )
        return decode(results, threshold, orig_hw, instance_archive)


def describe(obj, indent=0, name="output"):
    """Print the structure of a result (for --inspect)."""

    pad = "  " * indent

    if isinstance(obj, torch.Tensor):
        print(f"{pad}{name}: Tensor {tuple(obj.shape)} {obj.dtype}")
    elif isinstance(obj, dict):
        print(f"{pad}{name}: dict")
        for k, v in obj.items():
            describe(v, indent + 1, str(k))
    elif isinstance(obj, (list, tuple)):
        print(f"{pad}{name}: {type(obj).__name__} len={len(obj)}")
        for i, v in enumerate(obj[:3]):
            describe(v, indent + 1, f"[{i}]")
    else:
        print(f"{pad}{name}: {type(obj)}")


# ============================================================
# MAIN
# ============================================================

def run_official_eval(args) -> dict:
    """Run the repository's own evaluator and return its numbers.

    myeval_mask.py is Afford-X's published evaluation entry point: it loads
    the COCO-Tasks annotations through the repository's dataset config and
    reports task-averaged mAP@0.5 for boxes and masks. We call it as a
    subprocess so its own code and defaults stay authoritative; nothing here
    recomputes a metric.
    """
    import subprocess

    repo = Path(args.repo)
    script = repo / "main.py"

    if not script.is_file():
        raise FileNotFoundError(f"Officiele evaluator ontbreekt: {script}")

    dataset_config = None

    # The repo's parser takes the flag and its value as two tokens, so look
    # for the flag rather than for anything that ends in .json.
    tokens = _split_flags(args.af_args)

    for index, token in enumerate(tokens):
        if token == "--dataset_config" and index + 1 < len(tokens):
            dataset_config = tokens[index + 1]
        elif token.startswith("--dataset_config="):
            dataset_config = token.split("=", 1)[1]

    if dataset_config is None:
        raise ValueError(
            "Geen dataset_config gevonden in --af-args; de officiele "
            "evaluator heeft de COCO-Tasks config nodig."
        )

    run_config = json.loads(Path(dataset_config).read_text(encoding="utf-8"))
    annotation_root = Path(run_config["refexp_ann_path"])
    task_image_counts = {}
    unique_image_ids = set()
    for dataset_name in run_config.get("combine_datasets_val", []):
        task_id = dataset_name.rsplit("_", 1)[-1]
        annotation_path = annotation_root / f"task_{task_id}_test.json"
        task_data = json.loads(annotation_path.read_text(encoding="utf-8"))
        images = task_data.get("images", [])
        task_image_counts[dataset_name] = len(images)
        unique_image_ids.update(image.get("id") for image in images)
    task_image_evaluations = sum(task_image_counts.values())

    out_json = Path(args.out_json).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_json.parent / "official_eval.log"

    # The official entry point hard-codes the authors' Linux checkout path
    # with os.chdir() before parsing arguments. Run it through a tiny local
    # bootstrap that ignores only that stale path, preserving the repo's
    # requested working directory and all of its evaluation code.
    bootstrap_path = out_json.parent / "run_official_eval.py"
    bootstrap_path.write_text(
        "import os, runpy, sys\n"
        "from pathlib import Path\n"
        "from transformers import RobertaTokenizerFast\n"
        "import torch.distributed as dist\n"
        "target = sys.argv[1]\n"
        "original_chdir = os.chdir\n"
        "def _portable_chdir(path):\n"
        "    if os.fspath(path) == '/home/yuyang/dev/afford-x/AffordX-main':\n"
        "        return None\n"
        "    return original_chdir(path)\n"
        "os.chdir = _portable_chdir\n"
        "sys.path.insert(0, os.path.dirname(os.path.abspath(target)))\n"
        "if not dist.is_initialized():\n"
        "    store_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'affordx_official_eval_pg')\n"
        "    if os.path.exists(store_file):\n"
        "        os.remove(store_file)\n"
        "    dist.init_process_group(backend='gloo', init_method=Path(store_file).as_uri(), world_size=1, rank=0)\n"
        "_tokenizer_from_pretrained = RobertaTokenizerFast.from_pretrained.__func__\n"
        "def _cached_roberta_tokenizer(cls, path, *args, **kwargs):\n"
        "    if os.fspath(path).replace('\\\\', '/') == 'ckpt_new/path/roberta-base':\n"
        "        path = 'roberta-base'\n"
        "    return _tokenizer_from_pretrained(cls, path, *args, **kwargs)\n"
        "RobertaTokenizerFast.from_pretrained = classmethod(_cached_roberta_tokenizer)\n"
        # The official mask head independently processes each object query,
        # but expands all 100 queries into a single large activation tensor.
        # Chunk only that query dimension at inference to fit 4 GB GPUs; the
        # same official layers, weights, image size, and all 100 outputs remain.
        "import torch\n"
        "from models.segmentation import MaskHeadSmallConv\n"
        "_official_mask_forward = MaskHeadSmallConv.forward\n"
        "def _chunked_mask_forward(self, x, bbox_mask, fpns):\n"
        "    batch, queries = bbox_mask.shape[:2]\n"
        "    query_chunk = 16\n"
        "    batch_outputs = []\n"
        "    for batch_index in range(batch):\n"
        "        query_outputs = []\n"
        "        image_fpns = [feature[batch_index:batch_index + 1] for feature in fpns]\n"
        "        for start in range(0, queries, query_chunk):\n"
        "            stop = min(start + query_chunk, queries)\n"
        "            query_outputs.append(_official_mask_forward(\n"
        "                self, x[batch_index:batch_index + 1],\n"
        "                bbox_mask[batch_index:batch_index + 1, start:stop], image_fpns\n"
        "            ))\n"
        "        batch_outputs.append(torch.cat(query_outputs, dim=0))\n"
        "    return torch.cat(batch_outputs, dim=0)\n"
        "MaskHeadSmallConv.forward = _chunked_mask_forward\n"
        # Afford-X's --eval path writes a 1.5 GB training checkpoint before
        # evaluating. It is not consumed by evaluation; skip only this
        # redundant checkpoint copy so a full result run does not fill disk.
        "import util.dist as _affordx_dist\n"
        "_official_save_on_master = _affordx_dist.save_on_master\n"
        "def _skip_eval_checkpoint(state, path, *args, **kwargs):\n"
        "    if os.path.basename(os.fspath(path)) == 'checkpoint.pth':\n"
        "        print('Skipping redundant checkpoint save during eval.')\n"
        "        return None\n"
        "    return _official_save_on_master(state, path, *args, **kwargs)\n"
        "_affordx_dist.save_on_master = _skip_eval_checkpoint\n"
        "sys.argv = [target, *sys.argv[2:]]\n"
        "runpy.run_path(target, run_name='__main__')\n",
        encoding="utf-8",
    )
    project_root = Path(__file__).resolve().parent
    try:
        eval_output = str(
            (out_json.parent / "official_eval").relative_to(project_root)
        )
    except ValueError:
        eval_output = str(out_json.parent / "official_eval")

    # Exactly what scripts/distillation/eval_distill_mask.sh runs, minus the
    # torch.distributed launcher: on one GPU nproc_per_node=1 gives the same
    # code path without needing four processes.
    command = [
        sys.executable,
        str(bootstrap_path),
        str(script),
        "--dataset_config", str(dataset_config),
        "--valid_batch_size", "1",
        "--load", str(args.ckpt),
        "--ema",
        "--num_workers", "0",
        "--output-dir", eval_output,
        "--cluster",
        "--cluster_memory_size", "1024",
        "--cluster_num", "3",
        "--mask_model", "smallconv",
        "--no_contrastive_align_loss",
        "--fusion",
        "--verb_att",
        "--eval",
    ]

    started = time.perf_counter()
    # The model/tokenizer are cached locally. Do not let Transformers probe
    # Hugging Face over the network on every run; use the cached official files.
    eval_env = os.environ.copy()
    eval_env["HF_HUB_OFFLINE"] = "1"
    eval_env["TRANSFORMERS_OFFLINE"] = "1"
    process = subprocess.run(
        command, cwd=str(project_root), capture_output=True, text=True,
        encoding="utf-8", errors="replace", env=eval_env,
    )
    log_path.write_text(
        process.stdout + "\n" + process.stderr, encoding="utf-8"
    )

    # The repository prints the paper-level aggregate after evaluating each
    # task: one mean over tasks for boxes, and (for mask runs) one for masks.
    # Do not retain the final task's COCOeval AP@0.5 line as if it were mAP.
    metrics = {}

    for line in (process.stdout or "").splitlines():
        stripped = line.strip()
        lower = stripped.lower()
        if lower.startswith("***bbox map@0.5:"):
            try:
                metrics["mAP_box@0.5"] = float(stripped.split(":", 1)[1].strip())
            except ValueError:
                continue
        elif lower.startswith("***mask map@0.5:"):
            try:
                metrics["mAP_mask@0.5"] = float(stripped.split(":", 1)[1].strip())
            except ValueError:
                continue

    return {
        "status": "completed" if process.returncode == 0 else "failed",
        "model": "Afford-X",
        "split": "test",
        "metric_family": "official",
        "protocol": (
            "Afford-X main.py --eval / COCOeval (COCO-Tasks; "
            f"deterministic {args.subset_per_task}-image/task subset)"
            if args.subset_per_task > 0 else
            "Afford-X main.py --eval / COCOeval (COCO-Tasks)"
        ),
        "evaluator": str(script),
        "official_metrics": metrics,
        "evaluation_scope": "deterministic_subset" if args.subset_per_task > 0 else "full",
        "subset_per_task": args.subset_per_task or None,
        "task_image_evaluations": task_image_evaluations,
        "n_unique_images": len(unique_image_ids),
        "n_images": task_image_evaluations,
        "task_image_counts": task_image_counts,
        "returncode": process.returncode,
        "log": str(log_path),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--repo", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--image")
    parser.add_argument("--official-eval", action="store_true")
    parser.add_argument("--subset-per-task", type=int, default=0)
    parser.add_argument("--out-mask")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-heat", default=None)      # accepted, unused
    parser.add_argument("--out-classes", default=None)   # accepted, unused

    parser.add_argument("--task")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help=(
            "An instance counts as suitable when 1 - P(no-object) exceeds "
            "this. 0.5 is the neutral cut of a binary suitability score; the "
            "repository's script defaults to a stricter 0.7, so pass "
            "--threshold 0.7 to reproduce that behaviour exactly."
        ),
    )
    parser.add_argument("--af-args", default="")
    parser.add_argument("--short-side", type=int, default=800)
    parser.add_argument("--max-size", type=int, default=1333)

    parser.add_argument("--runs", type=int, default=DEFAULT_REPETITIONS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--bg", type=parse_bg, default=(255, 255, 255))
    parser.add_argument("--inspect", action="store_true")

    args = parser.parse_args()

    if args.official_eval:
        result = run_official_eval(args)
        output_json = Path(args.out_json).resolve()
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["status"] == "completed" else (result.get("returncode") or 1)

    for option in ("image", "out_mask", "task"):
        if not getattr(args, option):
            parser.error(f"--{option.replace('_', '-')} is required unless --official-eval is used")

    repo = os.path.abspath(args.repo)
    checkpoint = os.path.abspath(args.ckpt)
    image_path = os.path.abspath(args.image)
    output_mask = os.path.abspath(args.out_mask)
    output_json = os.path.abspath(args.out_json)

    here = os.path.dirname(os.path.abspath(__file__))

    # Zorg dat main.py / models/ uit de Afford-X repo komen, niet uit de app.
    sys.path = [
        p for p in sys.path
        if os.path.abspath(p or ".") != here
    ]

    sys.path.insert(0, repo)
    os.chdir(repo)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("[INFO] Model: Afford-X")
    print("[INFO] Device:", device)
    print("[INFO] Checkpoint:", checkpoint)
    print("=" * 60)

    model, af_ns = build_afford_x(checkpoint, device, args.af_args)

    tasks = get_tasks(af_ns)
    task_id, task_caption = resolve_task(args.task, tasks)

    # Same construction as datasets/tdod.py: task_caption + 'something'
    caption = task_caption + "something"
    dataset_name = f"tdod_{task_id}"

    print("[INFO] Task id:", task_id)
    print("[INFO] Caption:", repr(caption))
    print("[INFO] Dataset name:", dataset_name)

    print(
        "[INFO] Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    image = to_rgb(Image.open(image_path), args.bg)
    width, height = image.size
    orig_hw = (height, width)

    tensor, new_hw = preprocess(
        image, args.short_side, args.max_size, device
    )

    print("[INFO] Original H x W:", orig_hw)
    print("[INFO] Input H x W:", new_hw)

    if args.inspect:
        with torch.no_grad():
            results = forward(
                model, tensor, caption, dataset_name, orig_hw, new_hw
            )
            describe(results)

            union, dets, top, _ = decode(results, args.threshold, orig_hw)
            print(f"[INFO] top score: {top:.3f} | kept at "
                  f"{args.threshold}: {len(dets)} | mask pixels: "
                  f"{int(union.sum())}")
        return

    # --------------------------------------------------------
    # Benchmark (zelfde meetgrens als de andere workers)
    # --------------------------------------------------------

    timing_stats = measure(
        lambda: run_inference(
            model, tensor, caption, dataset_name,
            orig_hw, new_hw, args.threshold,
        ),
        device,
        runs=args.runs,
        warmup=args.warmup,
        model=model,
        inference_mode=False,
    )

    instance_archive = os.path.join(
        os.path.dirname(output_mask), "instance_masks.npz"
    )
    prediction, detections, top_score, mask_predictions = run_inference(
        model, tensor, caption, dataset_name,
        orig_hw, new_hw, args.threshold, instance_archive=instance_archive,
    )

    prediction = np.asarray(prediction, dtype=np.uint8)

    mask = Image.fromarray(prediction * 255)

    if mask.size != (width, height):
        mask = mask.resize((width, height), Image.NEAREST)

    folder = os.path.dirname(output_mask)
    if folder:
        os.makedirs(folder, exist_ok=True)

    mask.save(output_mask)

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    stats = {
        "model": "Afford-X",
        "task": task_caption.strip(),
        "task_id": task_id,
        "caption": caption,
        "threshold": args.threshold,
        "top_score": round(top_score, 4),
        "n_objects": len(detections),
        "detections": detections,
        "mask_predictions": mask_predictions,
        "runs": args.runs,
        "benchmark_repetitions": args.runs,
        "warmup_iterations": args.warmup,
        "input_hw": list(new_hw),
        "precision": "fp32",
        "class_set": "COCO-Tasks (task-driven, object-level)",
        "timing_scope": (
            "tensor on device -> encode + cluster + decode + "
            "postprocess (masks on CPU)"
        ),
        "hardware": "GPU" if device.type == "cuda" else "CPU",
    }

    # Keep the benchmark statistics exactly as bench_utils.measure() returned
    # them; do not round them again here.
    stats.update(timing_stats)

    folder = os.path.dirname(output_json)
    if folder:
        os.makedirs(folder, exist_ok=True)

    with open(output_json, "w", encoding="utf-8") as file:
        json.dump(stats, file, indent=4)

    print("=" * 60)
    print("[RESULT]", json.dumps(stats, indent=4))
    print("[INFO] Mask saved:", output_mask)
    print("[INFO] JSON saved:", output_json)
    print("=" * 60)


if __name__ == "__main__":

    try:
        main()

    except Exception:

        traceback.print_exc()
        sys.exit(1)
