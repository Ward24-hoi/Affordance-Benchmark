from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


UMD_CLASSES = {
    0: "background",
    1: "grasp",
    2: "cut",
    3: "scoop",
    4: "contain",
    5: "pound",
    6: "support",
    7: "wrap-grasp",
}

NUM_CLASSES = len(UMD_CLASSES)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Official AffNet / DRNAtt UMD inference worker"
    )

    parser.add_argument("--repo", required=True)
    parser.add_argument("--model", required=True, choices=["AffNet", "DRNAtt"])
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--image")
    parser.add_argument("--data-root")
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--out-dir")
    parser.add_argument("--out-mask")
    parser.add_argument("--out-json")
    parser.add_argument("--out-classes", default=None)

    parser.add_argument("--device", default="auto")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--train-dataset", default="UMD")
    # The runner still passes the class count the aff-seg model was trained
    # with (8 for UMD). The worker derives it from --train-dataset, so the
    # flag is accepted and then ignored; without it the whole call failed
    # with "unrecognized arguments: --num-classes 8".
    parser.add_argument("--num-classes", type=int, default=None)

    # Retained for compatibility with older orchestrator commands.
    parser.add_argument("--min-conf", type=float, default=0.1)
    parser.add_argument("--fg-threshold", type=float, default=0.5)
    parser.add_argument("--max-det", type=int, default=20)
    parser.add_argument("--hw", type=int, nargs=2, default=None)
    parser.add_argument("--bg", default="255,255,255")
    parser.add_argument("--no-norm", action="store_true")
    parser.add_argument(
        "--preproc",
        default="auto",
        choices=["auto", "imagenet", "none", "bgr", "raw255", "bgr255"],
    )

    return parser.parse_args()


def import_official_modules(repo: Path):
    """Import the aff-seg package the way its own demo.py does.

    src/demo.py is the reference entry point of the repository: it selects
    the model with get_model(model_name, classes_num, train_dataset) and
    preprocesses with ToTensor + ImageNet normalisation. We reuse exactly
    that function instead of re-implementing the model selection.
    """

    src_dir = repo / "src"

    if not src_dir.is_dir():
        raise NotADirectoryError(f"aff-seg src/ ontbreekt: {src_dir}")

    # The repository's own modules take precedence over project modules.
    sys.path.insert(0, str(src_dir))

    # aff-seg/src contains packages (models, utils, datasets) that also exist
    # at project level. Anything cached under those names is dropped, so the
    # repository's own packages are the ones that get imported.
    import importlib

    for name in [n for n in sys.modules if n.split(".")[0] in
                 ("models", "utils", "datasets", "demo")]:
        del sys.modules[name]

    # aff-seg/src/models has no __init__.py. Register it as a namespace
    # package pointing at the repository, so "models" can never resolve to
    # the project-level models.py that sits next to this worker.
    import types as _types

    _models_pkg = _types.ModuleType("models")
    _models_pkg.__path__ = [str(src_dir / "models")]
    _models_pkg.__package__ = "models"
    sys.modules["models"] = _models_pkg

    # drn_att.py en acanet.py importeren onnx_tool, dat alleen in de
    # __main__-exportfunctie (model_profile) wordt gebruikt en niet in de
    # inferentie. Ontbreekt het pakket, dan wordt het voor de duur van de
    # import vervangen door een lege module; er wordt niets geïnstalleerd.
    import builtins

    _real_import = builtins.__import__

    def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name.split(".")[0] == "onnx_tool":
            module = sys.modules.get("onnx_tool")

            if module is None:
                try:
                    return _real_import(name, globals, locals, fromlist, level)
                except ImportError:
                    def _unused_model_profile(*args, **kwargs):
                        raise RuntimeError(
                            "onnx_tool is niet geïnstalleerd; deze "
                            "exportfunctie valt buiten de benchmark."
                        )

                    module = _types.ModuleType("onnx_tool")
                    module.model_profile = _unused_model_profile
                    sys.modules["onnx_tool"] = module

            return module

        return _real_import(name, globals, locals, fromlist, level)

    # src/demo.py importeert bij het laden alle modellen (incl. ACANet, dat
    # de optionele export-afhankelijkheid onnx_tool importeert). Voor de
    # benchmark zijn alleen DRNatt en AffNet nodig, dus de officiële
    # get_model-selectie wordt hieronder uit demo.py overgenomen; de
    # modelarchitectuur zelf komt ongewijzigd uit de repository.
    builtins.__import__ = _guarded_import

    try:
        # affnetDR (de Mask R-CNN backbone van AffNet) staat niet in deze
        # kloon; alleen voor AffNet wordt die import dus overgeslagen. Voor
        # DRNatt is de import verplicht en faalt hieronder expliciet.
        try:
            import models.affnet.test_affordancenet_load as affnet_module
        except ModuleNotFoundError as error:
            if not str(error).startswith("No module named 'models.affnet"):
                raise

            affnet_module = None
            affnet_import_error = error

        try:
            import models.drnatt.drn_att as drn_att
        except ModuleNotFoundError as error:
            if not str(error).startswith("No module named 'models.drnatt"):
                raise

            drn_att = None
            drn_att_error = error
    finally:
        builtins.__import__ = _real_import

    class _OfficialModels:
        @staticmethod
        def get_model(model_name, classes_num, train_dataset):
            if model_name == "DRNAtt":
                if drn_att is None:
                    raise RuntimeError(
                        "DRNAtt kan niet geladen worden: de officiële "
                        "repository mist src/models/drnatt/drn/ en "
                        "src/models/drnatt/DANet/ (ook niet in de upstream "
                        "git-historie). Er is niets gedownload of "
                        f"gereconstrueerd. Ontbrekende import: {drn_att_error}"
                    )

                # demo.py: drn_att.DRNatt(n_class=classes_num, pretrained=True)
                return drn_att.DRNatt(n_class=classes_num, pretrained=False)

            if model_name == "AffNet":
                if affnet_module is None:
                    # This is a publication gap, not a configuration problem:
                    # src/models/affnet/affnetDR/ (the Mask R-CNN backbone) is
                    # in no commit, branch or tag of the upstream repository.
                    # Reimplementing it would change the architecture, so the
                    # worker refuses instead. Say so in one line a user can
                    # act on, and keep the technical detail for the log.
                    raise SystemExit(
                        "AffNet cannot be loaded: the official aff-seg "
                        "repository does not contain src/models/affnet/"
                        "affnetDR/ - the Mask R-CNN implementation is missing "
                        "from every commit and branch upstream. Nothing was "
                        "downloaded or rebuilt, because rebuilding it would "
                        "change the model. AffNet cannot be run or scored "
                        "until the authors publish that folder."
                    )

                # demo.py: load_affordancenet(num_classes=18,
                #                             num_affordances=classes_num)
                return affnet_module.load_affordancenet(
                    num_classes=18, num_affordances=classes_num
                )

            raise ValueError(f"Onbekend aff-seg model: {model_name}")

    return _OfficialModels, affnet_module


def _match_affnetdr_key_layout(model, state):
    """Rewrite affnetDR's FPN/RPN key names to this torchvision's layout.

    affnetDR wraps each FPN inner/layer block and the RPN head conv in an
    nn.Sequential, so its checkpoint stores "inner_blocks.0.weight" where
    torchvision 0.20 stores "inner_blocks.0.0.weight". Same convolution, same
    weights, different name. Nothing is invented: a key is only rewritten when
    the exact same tensor exists under the model's own name.
    """
    wanted = set(model.state_dict().keys())
    fixed = {}

    for key, value in state.items():
        if key in wanted:
            fixed[key] = value
            continue

        candidates = []

        if ".inner_blocks." in key or ".layer_blocks." in key:
            head, tail = key.rsplit(".", 1)
            candidates.append(f"{head}.0.{tail}")

        if key.startswith("rpn.head.conv."):
            candidates.append(key.replace("rpn.head.conv.", "rpn.head.conv.0.", 1))

        for candidate in candidates:
            if candidate in wanted:
                fixed[candidate] = value
                break
        else:
            fixed[key] = value

    return fixed


def load_model(args, repo: Path, checkpoint: Path, device):
    import torch

    demo, affnet_module = import_official_modules(repo)

    if args.model == "DRNAtt":
        # pretrained=False: the official DRN backbone must not be downloaded
        # implicitly. DRNatt() calls drn_d_22(pretrained=False) itself, so
        # this matches demo.get_model("DRNAtt", 8, "UMD").
        model = demo.get_model(
            model_name="DRNAtt",
            classes_num=NUM_CLASSES,
            train_dataset="UMD",
        )
    else:
        # The official loader requests pretrained COCO weights. Refuse to
        # trigger an implicit network download when those weights are absent.
        cache_dir = Path(torch.hub.get_dir()) / "checkpoints"
        expected_cache = cache_dir / (
            "maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth"
        )

        if not expected_cache.is_file():
            raise RuntimeError(
                "AffNet requires the official torchvision COCO backbone "
                "weights in the local Torch cache. No download was started. "
                f"Expected: {expected_cache}"
            )

        model = affnet_module.load_affordancenet(
            num_classes=18,
            num_affordances=NUM_CLASSES,
        )

    state = torch.load(checkpoint, map_location=device)
    if not isinstance(state, dict):
        raise RuntimeError("Checkpoint bevat geen state-dictionary.")

    # The released affnet_40.pth was trained with the affnetDR code of
    # HuchieWuchie (the source test_affordancenet_load.py itself points to),
    # which wraps the FPN and RPN heads in an nn.Sequential that current
    # torchvision does not have. The tensors are identical; only the key names
    # differ ("inner_blocks.0.weight" here vs "inner_blocks.0.0.weight" in
    # this torchvision). Remap the keys instead of touching the architecture,
    # then load strictly so any real mismatch still fails loudly.
    state = _match_affnetdr_key_layout(model, state)
    model.load_state_dict(state, strict=True)

    if args.model == "AffNet":
        # aff-seg's AffNet installation instructions require the AffNet-DR
        # transform to use min_size=480, max_size=640 for the released UMD
        # checkpoint. The vendored model keeps upstream Mask R-CNN defaults
        # (800/1333), so set the documented values explicitly rather than
        # relying on an undocumented local edit to mask_rcnn.py.
        model.transform.min_size = (480,)
        model.transform.max_size = 640

    model.to(device)
    model.eval()

    return model


def prepare_image(image_path: Path, device):
    import torch
    from torchvision import transforms

    image = Image.open(image_path).convert("RGB")
    rgb = np.asarray(image)

    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    tensor = preprocess(image).to(device)
    return image, rgb, tensor


def predict(model, model_name, tensor, threshold=0.5, countable=False):
    """Run the model. countable=True skips inference_mode for FLOP counting.

    FlopCounterMode records nothing inside inference_mode, so the counter
    needs the same forward pass run under no_grad instead. The computation
    and the input are identical; only the autograd bookkeeping differs.
    """
    import torch

    if countable:
        with torch.no_grad():
            return _predict_inner(model, model_name, tensor, threshold)

    with torch.inference_mode():
        return _predict_inner(model, model_name, tensor, threshold)


def _predict_inner(model, model_name, tensor, threshold=0.5):
    import torch

    if True:
        if model_name == "DRNAtt":
            logits = model(tensor.unsqueeze(0))
            probabilities = torch.softmax(logits, dim=1)
            prediction = torch.argmax(probabilities, dim=1)[0]
            prediction = prediction.detach().cpu().numpy().astype(np.uint8)
            return prediction

        # Official AffNet inference accepts a list of image tensors.
        outputs = model([tensor])

        if not outputs:
            raise RuntimeError("AffNet gaf geen output terug.")

        output = outputs[0]
        scores = output["scores"]
        selected = scores > float(threshold)

        if not bool(selected.any()):
            prediction = np.zeros(
                tuple(tensor.shape[-2:]),
                dtype=np.uint8,
            )
            return prediction

        masks = output["masks"][selected]

        # Preserve the official tester.py class-selection and combination
        # semantics.
        per_detection = torch.argmax(masks, dim=1)
        prediction = torch.max(per_detection, dim=0)[0]

        prediction = prediction.detach().cpu().numpy().astype(np.uint8)
        return prediction


def save_outputs(class_mask, rgb, mask_path, classes_path):
    class_mask = np.asarray(class_mask, dtype=np.uint8)

    if class_mask.ndim != 2:
        raise RuntimeError(
            f"Verwacht 2D class mask, ontvangen: {class_mask.shape}"
        )

    invalid = np.unique(class_mask)
    if np.any(invalid >= NUM_CLASSES):
        raise RuntimeError(
            f"Voorspelling bevat onbekende UMD klasse-ID's: {invalid.tolist()}"
        )

    binary = (class_mask > 0).astype(np.uint8) * 255

    mask_path.parent.mkdir(parents=True, exist_ok=True)
    classes_path.parent.mkdir(parents=True, exist_ok=True)

    Image.fromarray(binary, mode="L").save(mask_path)
    Image.fromarray(class_mask, mode="L").save(classes_path)

    # Simple diagnostic overlay; class IDs are preserved in the mask files.
    palette = np.array([
        [0, 0, 0],
        [230, 25, 75],
        [60, 180, 75],
        [255, 225, 25],
        [0, 130, 200],
        [245, 130, 48],
        [145, 30, 180],
        [70, 240, 240],
    ], dtype=np.uint8)

    colors = palette[class_mask]
    overlay = (
        0.55 * rgb.astype(np.float32)
        + 0.45 * colors.astype(np.float32)
    )
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    overlay_path = mask_path.with_name(
        mask_path.stem + "_overlay.png"
    )
    Image.fromarray(overlay, mode="RGB").save(overlay_path)

    return overlay_path


def main():
    import torch

    args = parse_args()

    if args.train_dataset.upper() != "UMD":
        raise ValueError(
            "Deze worker ondersteunt uitsluitend de officiële UMD-klassenset."
        )

    if args.no_norm or args.preproc not in ("auto", "imagenet"):
        raise ValueError(
            "De officiële aff-seg preprocessing vereist ImageNet-normalisatie."
        )

    if args.runs < 1 or args.warmup < 0:
        raise ValueError("Ongeldige runs/warmup-instellingen.")

    repo = Path(args.repo).resolve()
    checkpoint = Path(args.ckpt).resolve()

    if args.data_root:
        return run_dataset(args, repo, checkpoint)

    if not args.image or not args.out_mask or not args.out_json:
        raise SystemExit(
            "--image, --out-mask and --out-json are required for a single "
            "image (or pass --data-root for a whole split)."
        )

    image_path = Path(args.image).resolve()
    mask_path = Path(args.out_mask).resolve()
    json_path = Path(args.out_json).resolve()

    classes_path = (
        Path(args.out_classes).resolve()
        if args.out_classes
        else mask_path.with_name(mask_path.stem + "_classes.png")
    )

    for path, description in (
        (repo, "Repository"),
        (checkpoint, "Checkpoint"),
        (image_path, "Inputafbeelding"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{description} ontbreekt: {path}")

    if not repo.is_dir():
        raise NotADirectoryError(f"Repository is geen map: {repo}")

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA gevraagd maar niet beschikbaar.")

    start_load = time.perf_counter()
    model = load_model(args, repo, checkpoint, device)
    load_seconds = time.perf_counter() - start_load

    image, rgb, tensor = prepare_image(image_path, device)

    def inference():
        return predict(model, args.model, tensor, args.fg_threshold)

    # Meet met hetzelfde protocol als de andere workers: bench_utils.measure()
    # doet de warm-up, de getimede runs, de FLOPs en de VRAM-piek, en levert
    # de sleutels die de app leest (ms_mean, flops_g, vram_peak_mb, fps).
    from bench_utils import measure

    # count_flops() walks the model with FlopCounterMode, so it needs the
    # nn.Module itself. The worker's `model` is the wrapper returned by
    # load_affordancenet(); passing that counted nothing.
    def find_module(candidate):
        modules = [
            value for value in vars(candidate).values()
            if isinstance(value, torch.nn.Module)
        ]
        return max(
            modules,
            key=lambda module: sum(p.numel() for p in module.parameters()),
            default=(
                candidate if isinstance(candidate, torch.nn.Module) else None
            ),
        )

    def countable_inference():
        return predict(
            model, args.model, tensor, args.fg_threshold, countable=True
        )

    timing = measure(
        inference,
        device,
        runs=args.runs,
        warmup=args.warmup,
        model=find_module(model),
        inference_mode=True,
        flop_fn=countable_inference,
    )

    prediction = inference()

    if prediction is None:
        raise RuntimeError("Model heeft geen voorspelling geproduceerd.")

    if prediction.shape != (image.height, image.width):
        raise RuntimeError(
            "Modeloutput heeft onverwachte afmetingen: "
            f"{prediction.shape}; verwacht "
            f"{(image.height, image.width)}. "
            "Er wordt niet stilzwijgend herschaald."
        )

    overlay_path = save_outputs(
        prediction,
        rgb,
        mask_path,
        classes_path,
    )

    # measure() already did warm-up, the timed runs, FLOPs and the VRAM peak.
    values = np.asarray([timing["ms_mean"]], dtype=np.float64)

    gpu_name = timing.get("gpu_name") or (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else None
    )

    peak_vram_mb = timing.get("vram_peak_mb")

    result = {
        "status": "completed",
        "model": args.model,
        "repository": str(repo),
        "repository_source": "official aff-seg implementation",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "dataset": "UMD",
        "class_set": "UMD",
        "class_names": UMD_CLASSES,
        "input_image": str(image_path),
        "image_width": image.width,
        "image_height": image.height,
        # The official preprocessing keeps the original spatial resolution;
        # record it so the dashboard can report the actual model input size.
        "input_hw": [image.height, image.width],
        "precision": "FP32",
        "device": str(device),
        "gpu_name": gpu_name,
        "load_time_seconds": load_seconds,
        "runs": args.runs,
        "warmup": args.warmup,
        "ms_mean": timing.get("ms_mean"),
        "ms_median": timing.get("ms_median"),
        "ms_p50": timing.get("ms_p50"),
        "ms_std": timing.get("ms_std"),
        "ms_p95": timing.get("ms_p95"),
        "ms_p99": timing.get("ms_p99"),
        "latency_samples_ms": timing.get("latency_samples_ms"),
        "fps": timing.get("fps"),
        "flops_g": timing.get("flops_g"),
        "params_m": timing.get("params_m"),
        "vram_peak_mb": timing.get("vram_peak_mb"),
        "vram_reserved_mb": timing.get("vram_reserved_mb"),
        "outputs": {
            "binary_mask": str(mask_path),
            "class_mask": str(classes_path),
            "overlay": str(overlay_path),
        },
        "class_ids_present": [
            int(value) for value in np.unique(prediction)
        ],
        "evaluation": {
            "type": "single-image inference diagnostic",
            "official_dataset_evaluation": False,
        },
    }

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(result, indent=2, ensure_ascii=False))


def run_dataset(args, repo: Path, checkpoint: Path):
    """Score a UMD split with aff-seg-eval's own eval_toolkit.py."""
    import json
    import shutil
    import subprocess
    import sys

    import numpy as np

    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.out_dir or ".").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not data_root.is_dir():
        raise FileNotFoundError(data_root)

    objects = _umd_split_objects(data_root, args.split)

    if not objects:
        raise ValueError(f"The {args.split} split has no objects.")

    tools_dir = data_root / "tools"
    images = []

    for obj in objects:
        folder = tools_dir / obj

        if not folder.is_dir():
            continue

        for rgb in sorted(folder.glob("*_rgb.jpg")):
            stem = rgb.name.replace("_rgb.jpg", "")

            if (folder / f"{stem}_label.mat").is_file():
                images.append((obj, rgb, folder / f"{stem}_label.mat"))

    available_labelled_images = len(images)

    if args.max_images:
        # A short run must still cover the whole split: taking the first N
        # gave eight frames of one object, which says nothing about the rest
        # (scissors_02 alone made one short UMD sample look like a 4-class problem).
        limit = int(args.max_images)

        if limit < len(images):
            step = len(images) / limit
            images = [images[int(index * step)] for index in range(limit)]

    if not images:
        raise ValueError(
            f"No images with a label in the {args.split} split."
        )

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Full-dataset evaluation requires a CUDA GPU; refusing to fall back to CPU.")

    device = torch.device(
        "cuda"
    )
    model = load_model(args, repo, checkpoint, device)

    pred_dir = out_dir / "pred"
    ann_dir = out_dir / "ann"

    for folder in (pred_dir, ann_dir):
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)

    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    per_image, failures = [], []

    for index, (obj, rgb_path, label_path) in enumerate(images):
        try:
            image, rgb, tensor = prepare_image(rgb_path, device)

            with torch.inference_mode():
                prediction = predict(
                    model, args.model, tensor, args.fg_threshold
                )

            if hasattr(prediction, "detach"):
                prediction = prediction.detach().cpu().numpy()

            mask = np.asarray(prediction).astype(np.uint8)

            from PIL import Image as _Image

            if mask.shape != rgb.shape[:2]:
                mask = np.asarray(
                    _Image.fromarray(mask).resize(
                        (rgb.shape[1], rgb.shape[0]), _Image.NEAREST
                    )
                )

            name = f"{index:05d}_{obj}"
            _Image.fromarray(mask).save(samples_dir / f"{name}.png")
            _umd_label_to_png(label_path, ann_dir / f"{name}.png")

            # eval_toolkit compares prediction and annotation pixel for
            # pixel, so the prediction is resized to the label's size.
            with _Image.open(ann_dir / f"{name}.png") as ann:
                ann_size = ann.size

            _Image.fromarray(mask).resize(
                ann_size, _Image.NEAREST
            ).save(pred_dir / f"{name}.png")

            np.save(samples_dir / f"{name}.npy", mask)
            del prediction, tensor
            torch.cuda.empty_cache()

            per_image.append(
                {
                    "index": index,
                    "object": obj,
                    "image": str(rgb_path),
                    "input_image": str(rgb_path),
                    "ground_truth_mask": str(ann_dir / f"{name}.png"),
                    "mask": str(samples_dir / f"{name}.png"),
                    "classes": sorted(
                        int(v) for v in np.unique(mask) if v > 0
                    ),
                }
            )
        except Exception as error:  # noqa: BLE001
            failures.append(
                {"index": index, "object": obj,
                 "error": repr(error)[:300]}
            )

    # Which affordance classes this split really contains, from the labels.
    gt_class_ids = set()

    for label_png in ann_dir.glob("*.png"):
        with Image.open(label_png) as handle:
            gt_class_ids |= {
                int(value) for value in np.unique(np.asarray(handle))
            }

    # The official evaluator, run exactly as its own README shows.
    toolkit = repo.parent / "aff-seg-eval" / "src" / "eval_toolkit.py"

    if not toolkit.is_file():
        toolkit = repo / ".." / "aff-seg-eval" / "src" / "eval_toolkit.py"

    toolkit = toolkit.resolve()

    if not toolkit.is_file():
        raise FileNotFoundError(
            f"aff-seg-eval/src/eval_toolkit.py not found next to {repo}"
        )

    summary = {"n_images": len(per_image), "n_failed": len(failures)}
    task2_counts_csv = out_dir / "eval_task2_per_image.csv"

    for task, keys in ((1, ("Mean Fwbeta",)), (2, ("Mean P", "Mean R",
                                                   "Mean IoU"))):
        command = [
            sys.executable, str(toolkit),
            "--pred_dir", str(pred_dir),
            "--ann_dir", str(ann_dir),
            "--task", str(task),
            "--num_classes", str(NUM_CLASSES),
        ]
        if task == 2:
            command += [
                "--save_res", "True",
                "--dest_path", str(task2_counts_csv),
            ]
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        (out_dir / f"eval_task{task}.log").write_text(
            (completed.stdout or "") + "\n" + (completed.stderr or ""),
            encoding="utf-8",
        )

        for line in (completed.stdout or "").splitlines():
            for key in keys:
                if f"{key}:" not in line:
                    continue

                raw = line.split(f"{key}:")[1].split("|")[0].strip()

                try:
                    summary[key] = float(raw) / 100.0
                except ValueError:
                    continue

                # The evaluator averages over all seven UMD classes. A class
                # this split never contains scores -1 (precision) or nan
                # (recall, IoU), and including those drags the mean anywhere.
                # The mean below is taken over the classes that really occur
                # in the labels of this split.
                per_class = line.split("Class")[1].split("total:")[1]
                per_class = per_class.split("|")[0].split()

                if key == "Mean IoU":
                    # Preserve the official class-wise Jaccard values that the
                    # toolkit reports, normalized to [0, 1] like Mean IoU.
                    class_iou = {}
                    for offset, class_id in enumerate(range(1, NUM_CLASSES)):
                        class_name = UMD_AFFORDANCE_IDS[class_id]
                        try:
                            score = float(per_class[offset]) / 100.0
                        except (ValueError, IndexError):
                            score = None
                        class_iou[class_name] = (
                            score if score is not None and np.isfinite(score)
                            else None
                        )
                    summary["per_class_iou"] = class_iou

                present = sorted({
                    int(class_id) for class_id in gt_class_ids
                    if class_id > 0
                })
                valid = []

                for offset, class_id in enumerate(range(1, NUM_CLASSES)):
                    if class_id not in present or offset >= len(per_class):
                        continue

                    try:
                        number = float(per_class[offset])
                    except ValueError:
                        continue

                    if number >= 0:
                        valid.append(number)

                if key == "Mean Fwbeta":
                    # The Fwbeta line has no -1/nan entries: absent classes
                    # are 0 there, so the printed mean already covers them
                    # and a second column would only confuse.
                    summary["classes_present"] = len(present)
                    continue

                if len(present) == NUM_CLASSES - 1:
                    # Every class occurs, so the printed mean is already the
                    # honest one and a second column would only duplicate it.
                    summary["classes_scored"] = len(present)
                    continue

                summary[f"{key} (present classes)"] = (
                    sum(valid) / len(valid) / 100.0 if valid else None
                )
                summary["classes_present"] = len(present)
                summary["classes_scored"] = len(valid)

    if task2_counts_csv.is_file():
        # Keep full precision from the official evaluator's per-image counts;
        # its console summary is rounded to two decimal places.
        import csv

        totals = {
            class_id: {name: 0.0 for name in ("TP", "FP", "FN")}
            for class_id in range(1, NUM_CLASSES)
        }
        per_image_diagnostics = []
        with task2_counts_csv.open("r", newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                image_class_ious = []
                for class_id in totals:
                    for name in ("TP", "FP", "FN"):
                        totals[class_id][name] += float(row[f"{name}{class_id}"])
                    tp = float(row[f"TP{class_id}"])
                    fp = float(row[f"FP{class_id}"])
                    fn = float(row[f"FN{class_id}"])
                    if tp + fn > 0 and tp + fp + fn > 0:
                        image_class_ious.append(tp / (tp + fp + fn))
                per_image_diagnostics.append(
                    float(np.mean(image_class_ious)) if image_class_ious else None
                )

        if len(per_image_diagnostics) == len(per_image):
            for item, score in zip(per_image, per_image_diagnostics):
                item["per_image_mean_iou"] = score

        per_class_iou, per_class_precision, per_class_recall = {}, {}, {}
        for class_id, counts in totals.items():
            name = UMD_AFFORDANCE_IDS[class_id]
            tp, fp, fn = counts["TP"], counts["FP"], counts["FN"]
            per_class_iou[name] = tp / (tp + fp + fn) if tp + fp + fn else None
            per_class_precision[name] = tp / (tp + fp) if tp + fp else None
            per_class_recall[name] = tp / (tp + fn) if tp + fn else None

        summary["per_class_iou"] = per_class_iou
        summary["per_class_precision"] = per_class_precision
        summary["per_class_recall"] = per_class_recall
        present_names = [
            UMD_AFFORDANCE_IDS[class_id]
            for class_id in range(1, NUM_CLASSES)
            if class_id in gt_class_ids
        ]
        if present_names:
            for metric_name, class_scores in (
                ("Mean IoU", per_class_iou),
                ("Mean P", per_class_precision),
                ("Mean R", per_class_recall),
            ):
                values = [class_scores[name] for name in present_names
                          if class_scores[name] is not None]
                exact_mean = float(np.mean(values)) if values else None
                if len(present_names) == NUM_CLASSES - 1:
                    summary[metric_name] = exact_mean
                else:
                    summary[f"{metric_name} (present classes)"] = exact_mean

    per_class_iou_csv = None
    if summary.get("per_class_iou"):
        import csv

        per_class_iou_csv = out_dir / "per_class_iou.csv"
        with per_class_iou_csv.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Affordance", "Jaccard index / IoU (%)"])
            for class_name, score in summary["per_class_iou"].items():
                writer.writerow([
                    class_name,
                "" if score is None else round(score * 100.0, 4),
                ])

    full_paper_test = (
        args.split == "test"
        and not (args.max_images and len(images) < available_labelled_images)
    )
    result = {
        "status": "completed",
        "model": "AffNet",
        "model_variant": "AffNet (Aff-seg 2024)",
        "reference_paper": "Apicella et al., ECCV Workshops 2024",
        "paper_comparable": full_paper_test,
        "paper_comparability_note": (
            "Released AffNet checkpoint evaluated on the full official UMD "
            "category-split test set with aff-seg-eval; inference/evaluation "
            "reproduction, not retraining."
            if full_paper_test else
            "Uses the released AffNet (Aff-seg 2024) checkpoint, but this is "
            "a subset or alternate split rather than the paper's full UMD test set."
        ),
        "dataset": "UMD Part Affordance",
        "split": args.split,
        "evaluation_scope": (
            "deterministic_subset"
            if args.max_images and len(images) < available_labelled_images
            else "full_split"
        ),
        "evaluated_images": len(per_image),
        "available_labelled_images": available_labelled_images,
        "subset_selection": (
            "evenly spaced across sorted labelled frames"
            if args.max_images and len(images) < available_labelled_images
            else None
        ),
        "objects": objects,
        "protocol": "aff-seg-eval src/eval_toolkit.py (task 1 and 2)",
        "per_class_iou_csv": str(per_class_iou_csv) if per_class_iou_csv else None,
        "per_image_metric_counts_csv": (
            str(task2_counts_csv) if task2_counts_csv.is_file() else None
        ),
        "checkpoint": str(checkpoint),
        "inference_settings": {
            "precision": "FP32",
            "detection_score_threshold": float(args.fg_threshold),
            "resize_min_size": 480 if args.model == "AffNet" else None,
            "resize_max_size": 640 if args.model == "AffNet" else None,
            "mask_activation": (
                "softmax(dim=1), as required by the Aff-seg README"
                if args.model == "AffNet" else "softmax(dim=1)"
            ),
            "mask_label_combine": (
                "argmax per detection, then pixelwise max across detections (Aff-seg tester.py)"
                if args.model == "AffNet" else "argmax over semantic classes"
            ),
        },
        "summary": dict(summary, per_image=per_image),
        "failures": failures,
    }

    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )

    print(f"[INFO] split {args.split}: images {len(per_image)}, "
          f"failed {len(failures)}")
    print(f"[INFO] classes in this split: {summary.get('classes_present', 0)}"
          f" of {NUM_CLASSES - 1}, scored: "
          f"{summary.get('classes_scored', 0)}")

    for key in ("Mean P", "Mean R", "Mean IoU", "Mean Fwbeta"):
        for name in (key, f"{key} (present classes)"):
            if name in summary:
                print(f"[INFO] {name}: {summary[name]:.4f}")
    return 0




# ------------------------------------------------------------------
# Dataset mode: the official UMD splits, scored with aff-seg-eval's own
# src/eval_toolkit.py (task 1 = Fwbeta, task 2 = IoU / P / R).
# ------------------------------------------------------------------

UMD_AFFORDANCE_IDS = {
    1: "grasp", 2: "cut", 3: "scoop", 4: "contain",
    5: "pound", 6: "support", 7: "wrap-grasp",
}


def _umd_split_objects(data_root: Path, split: str):
    """The object folders the official split files mark for a split.

    category_split.txt: 1 = train, 2 = the official held-out test set.
    novel_split.txt:  1 = training tools, 2 = tools in novel categories.
    category_10_fold.txt: column per fold; a 1 means that tool is held out.
    """
    if split == "test":
        category_file = data_root / "category_split.txt"
        if not category_file.is_file():
            raise FileNotFoundError(
                f"category_split.txt not found: {category_file}"
            )
        objects = []
        for line in category_file.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "2":
                objects.append(parts[1])
        return objects

    novel = data_root / "novel_split.txt"

    if not novel.is_file():
        raise FileNotFoundError(f"novel_split.txt not found: {novel}")

    rows = [
        line.split()
        for line in novel.read_text().splitlines()
        if line.strip()
    ]

    if split in ("novel_split_1", "novel_split_2"):
        wanted = "1" if split == "novel_split_1" else "2"
        return [row[1] for row in rows if row[0] == wanted]

    if split.startswith("fold"):
        fold = int(split.replace("fold", ""))
        folds_file = data_root / "category_10_fold.txt"

        if not folds_file.is_file():
            raise FileNotFoundError(
                f"category_10_fold.txt not found: {folds_file}"
            )

        objects = []

        for line in folds_file.read_text().splitlines():
            if not line.strip():
                continue

            marks = line.split("folds:")[1].split("object:")[0].split()
            name = line.split("object:")[1].strip()

            if marks[fold] == "1":
                objects.append(name)

        return objects

    raise ValueError(
        f"Unknown UMD split '{split}'. Use test, novel_split_1, novel_split_2 or fold0..fold9."
    )


def _umd_label_to_png(label_mat: Path, out_png: Path):
    """UMD ships .mat labels; eval_toolkit.py reads PNG masks."""
    import numpy as np
    import scipy.io
    from PIL import Image

    data = scipy.io.loadmat(str(label_mat))
    keys = [k for k in data if not k.startswith("__")]
    values = np.asarray(data[keys[0]])

    if values.ndim == 3:
        values = values[:, :, 0]

    # UMD stores the affordance class id per pixel (0..7), not an intensity,
    # so the values are used as they are and never rescaled.
    values = np.rint(values).astype(np.uint8)
    Image.fromarray(values).save(out_png)
    return out_png


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"WORKER ERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise
