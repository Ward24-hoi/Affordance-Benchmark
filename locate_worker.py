"""Draait in de eigen venv van LOCATE.

Twee modes:
  1. enkele afbeelding (--image, --affordance, --out-mask, --out-json):
     1 afbeelding + 1 affordance -> heatmap, masker en benchmark-stats.
     Aangeroepen door models.run_locate().
Twee modes:
  1. enkele afbeelding (--image, --affordance, --out-mask, --out-json):
     1 afbeelding + 1 affordance -> heatmap, masker en benchmark-stats.
     Aangeroepen door models.run_locate().
  2. hele AGD20K-testset (--data-root, --out-dir): officieel protocol.
     Zelfde dataloader (data.datatest.TestData), modelaanroep, normalisatie
     (utils.util.normalize_map), GT-verwerking (uint8 /255, cv2.resize naar
     224) en metrics (utils.evaluation.cal_kl / cal_sim / cal_nss) als
     test.py van de LOCATE-repo.

Preprocessing, aanroep en postprocessing volgen test.py van de LOCATE-repo:
- Resize((224, 224)) + ImageNet-normalisatie (data/datatest.py)
- model.test_forward(ego, label)  -> 14x14 CAM
- normalize_map(cam, 224)         -> cv2-resize naar 224x224 + min-max
- metrics: utils.evaluation.cal_kl / cal_sim / cal_nss, GT op 224x224

De checkpoint bepaalt of het een Seen-model (36 affordances) of een
Unseen-model (25 affordances) is; dat wordt uit aff_fc.weight afgeleid.

Venv (README: Python 3.7, PyTorch 1.12.1, CUDA 11.6):
    pip install -r requirements.txt     (in de LOCATE-repo)
    pip install nvidia-ml-py            (optioneel, voor GPU-util)

Let op: Net() downloadt bij de eerste keer de DINO ViT-S/16-gewichten van
dl.fbaipublicfiles.com (daarna uit de torch-hub-cache). Daarna worden ze
door de LOCATE-checkpoint overschreven.
"""

# VOOR de sys.path-opschoning in main(), anders zijn deze modules niet te vinden.
from bench_utils import measure

import argparse
import json
import os
import sys
import traceback

CROP = 224

SEEN_AFF = [
    "beat", "boxing", "brush_with", "carry", "catch", "cut", "cut_with",
    "drag", "drink_with", "eat", "hit", "hold", "jump", "kick", "lie_on",
    "lift", "look_out", "open", "pack", "peel", "pick_up", "pour", "push",
    "ride", "sip", "sit_on", "stick", "stir", "swing", "take_photo",
    "talk_on", "text_on", "throw", "type_on", "wash", "write",
]

UNSEEN_AFF = [
    "carry", "catch", "cut", "cut_with", "drink_with", "eat", "hit",
    "hold", "jump", "kick", "lie_on", "open", "peel", "pick_up", "pour",
    "push", "ride", "sip", "sit_on", "stick", "swing", "take_photo",
    "throw", "type_on", "wash",
]

DIVIDE_BY_CLASSES = {36: "Seen", 25: "Unseen"}

_OUT_DIR = None


def main():
    global _OUT_DIR

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt", required=True)
    # enkele-afbeelding-mode
    ap.add_argument("--image", default=None)
    ap.add_argument("--affordance", default=None)
    ap.add_argument("--out-mask", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-heat", default=None)
    ap.add_argument(
        "--divide", default="auto", choices=["auto", "Seen", "Unseen"]
    )
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    # dataset-mode (officieel protocol, zie test.py)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()

    dataset_mode = bool(a.data_root)

    if dataset_mode:
        if not a.out_dir:
            ap.error("--out-dir is verplicht samen met --data-root")
    else:
        for needed in ("image", "affordance", "out_mask", "out_json"):
            if getattr(a, needed) is None:
                ap.error("--%s is verplicht" % needed.replace("_", "-"))

    ckpt = os.path.abspath(a.ckpt)
    # De map van dit script uit het zoekpad halen: daar staat de models.py
    # van de benchmark-app, die anders het pakket 'models' van de
    # LOCATE-repo overschaduwt.
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path = [p for p in sys.path if os.path.abspath(p or ".") != here]

    repo = os.path.abspath(a.repo)
    sys.path.insert(0, repo)
    os.chdir(repo)

    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms

    if not torch.cuda.is_available():
        raise RuntimeError(
            "LOCATE.test_forward gebruikt .cuda() en heeft een GPU nodig."
        )

    from models import locate as locate_module
    from utils.util import normalize_map

    # --------------------------------------------------------
    # Checkpoint: Seen (36) of Unseen (25) afleiden uit aff_fc
    # --------------------------------------------------------

    state = torch.load(ckpt, map_location="cpu")

    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    state = {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state.items()
    }

    if "aff_fc.weight" not in state:
        raise RuntimeError(
            "Checkpoint mist 'aff_fc.weight': geen LOCATE-checkpoint?"
        )

    n_classes = int(state["aff_fc.weight"].shape[0])
    detected = DIVIDE_BY_CLASSES.get(n_classes)

    if detected is None:
        raise RuntimeError(
            f"Onverwacht aantal affordance-klassen in checkpoint: "
            f"{n_classes} (verwacht 36 of 25)."
        )

    if a.divide != "auto" and a.divide != detected:
        raise RuntimeError(
            f"--divide {a.divide} past niet bij de checkpoint "
            f"({n_classes} klassen = {detected})."
        )

    divide = detected
    aff_list = SEEN_AFF if divide == "Seen" else UNSEEN_AFF

    # --------------------------------------------------------
    # Officiële DINO-loader: lokale cache gebruiken, niet downloaden
    # --------------------------------------------------------

    dino_weights = os.path.join(
        torch.hub.get_dir(),
        "checkpoints",
        "dino_deitsmall16_pretrain.pth",
    )
    if not os.path.isfile(dino_weights):
        raise FileNotFoundError(
            f"Officiële DINO-gewichten ontbreken: {dino_weights}"
        )

    original_loader = locate_module.load_pretrained_weights

    def load_cached_dino(model_part, pretrained_weights,
                         checkpoint_key, model_name, patch_size):
        if model_name != "vit_small" or patch_size != 16:
            raise RuntimeError(
                f"Onverwachte LOCATE-DINO-configuratie: "
                f"{model_name}, patch {patch_size}"
            )
        return original_loader(
            model_part,
            dino_weights,
            checkpoint_key,
            model_name,
            patch_size,
        )

    locate_module.load_pretrained_weights = load_cached_dino
    try:
        model = locate_module.Net(aff_classes=n_classes).cuda()
    finally:
        locate_module.load_pretrained_weights = original_loader

    model.eval()

    # Het volledige officiële LOCATE-checkpoint moet exact overeenkomen.
    model.load_state_dict(state, strict=True)

    transform = transforms.Compose([
        transforms.Resize((CROP, CROP)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
        ),
    ])

    labels = {}

    def label_for(aff):
        if aff not in labels:
            labels[aff] = torch.tensor([aff_list.index(aff)]).long().cuda()
        return labels[aff]

    def infer(x, aff):
        cam = model.test_forward(x, label_for(aff))
        cam = np.array(cam.squeeze().data.cpu())
        return normalize_map(cam, CROP)

    # ========================================================
    # MODE 2: hele testset (officieel protocol)
    #
    # Zelfde dataloader, modelaanroep, normalisatie en metrics als test.py:
    #   data.datatest.TestData -> image, label, mask_path
    #   model.test_forward(image.cuda(), label.long().cuda()) -> 14x14 CAM
    #   utils.util.normalize_map -> 224x224, min-max
    #   GT: uint8-masker uit testset/GT, /255, cv2.resize naar 224x224
    #   utils.evaluation.cal_kl / cal_sim / cal_nss
    # ========================================================

    if dataset_mode:
        import time

        import cv2

        from data.datatest import TestData
        from utils.evaluation import cal_kl, cal_sim, cal_nss

        testset = TestData(
            image_root=os.path.join(a.data_root, divide, "testset", "egocentric"),
            crop_size=CROP,
            divide=divide,
            mask_root=os.path.join(a.data_root, divide, "testset", "GT"),
        )

        # The dataset run writes its proof pictures under the run folder.
        _OUT_DIR = os.path.abspath(a.out_dir)
        os.makedirs(_OUT_DIR, exist_ok=True)

        n_total = len(testset)
        dataset_probe = [False, False]
        limit = int(a.max_images) if a.max_images else n_total

        # Dataset metrics use every selected image. Timing warm-ups are only
        # meaningful for single-image performance runs and must not remove
        # real examples from the official evaluation split.
        stop = min(limit, n_total)
        print(f"[INFO] dataset: {n_total} images, evaluating {stop}")
        visual_count = min(5, stop)
        visual_indices = set(
            np.linspace(0, stop - 1, visual_count, dtype=int).tolist()
        ) if visual_count else set()

        per_image, failures = [], []
        start = time.perf_counter()

        for index in range(stop):
            try:
                # LOCATE's TestData.__getitem__ splits image paths on "/",
                # which Windows paths do not contain, so it cannot return a
                # label or mask path. Use the dataset's own transform and
                # class list, and rebuild the GT path from the same layout.
                if index == 0 and not dataset_probe[0]:
                    try:
                        testset[0]
                        dataset_probe[0] = True
                    except (ValueError, IndexError):
                        dataset_probe[0] = False
                        dataset_probe[1] = True
                        print("[INFO] TestData.__getitem__ unusable on Windows; "
                              "samples are read with the dataset's own transforms.")

                if dataset_probe[0]:
                    image, label, mask_path = testset[index]
                else:
                    relative = os.path.relpath(
                        testset.image_list[index], testset.image_root
                    ).split(os.sep)

                    image = testset.load_img(testset.image_list[index])
                    # The dataset's __getitem__ returns a tensor label; keep
                    # the same type so the model call below stays identical.
                    label = torch.tensor(
                        testset.aff_list.index(relative[-3])
                    )
                    # testset.mask_root can be None when the official
                    # TestData decides the masks live elsewhere; fall back to
                    # the same layout under the root we passed in.
                    mask_root = testset.mask_root or os.path.join(
                        a.data_root, divide, "testset", "GT"
                    )
                    mask_path = os.path.join(
                        mask_root, *relative[:-1],
                        os.path.splitext(relative[-1])[0] + ".png",
                    )

                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                t0 = time.perf_counter()
                with torch.inference_mode():
                    cam = model.test_forward(
                        image.unsqueeze(0).cuda(),
                        label.long().unsqueeze(0).cuda(),
                    )
                heat = normalize_map(np.array(cam.squeeze().data.cpu()), CROP)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                latency_ms = (time.perf_counter() - t0) * 1000.0

                gt = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if gt is None:
                    raise FileNotFoundError(f"GT niet gevonden: {mask_path}")
                gt = gt / 255.0
                gt = cv2.resize(gt, (CROP, CROP))

                # The proof pictures for a dataset run: which image this
                # was, and where its prediction landed.
                heat_path = None
                if index in visual_indices:
                    sample_dir = os.path.join(_OUT_DIR, "samples")
                    os.makedirs(sample_dir, exist_ok=True)
                    stem = os.path.splitext(os.path.basename(
                        testset.image_list[index]))[0]
                    heat_path = os.path.join(
                        sample_dir, f"{index:05d}_{stem}.npy"
                    )
                    np.save(heat_path, heat.astype(np.float32))

                per_image.append({
                    "image": mask_path,
                    "ground_truth_heatmap": mask_path,
                    "input_image": testset.image_list[index],
                    "heatmap": heat_path,
                    "latency_ms": latency_ms,
                    "kld": float(cal_kl(heat, gt)),
                    "sim": float(cal_sim(heat, gt)),
                    "nss": float(cal_nss(heat, gt)),
                })

            except Exception as error:
                import traceback as _tb
                detail = _tb.format_exc().strip().splitlines()[-3:]
                failures.append(
                    f"{index}: {type(error).__name__}: {error} | "
                    + " <- ".join(line.strip() for line in detail)
                )

        if not per_image:
            # De worker wordt als subprocess gestart; de volledige melding
            # gaat mee naar de log en het out-dir, niet alleen de eerste regel.
            import traceback

            first_error = failures[0] if failures else "geen samples"
            traceback.print_exc()
            raise RuntimeError(
                f"Geen enkele afbeelding geëvalueerd ({len(failures)} fouten). "
                f"Eerste fout: {first_error}"
            )

        summary = {
            "per_image": per_image,
            "kld": float(np.mean([r["kld"] for r in per_image])),
            "sim": float(np.mean([r["sim"] for r in per_image])),
            "nss": float(np.mean([r["nss"] for r in per_image])),
            "latency_ms": float(np.mean([r["latency_ms"] for r in per_image])),
            "n_images": len(per_image),
            "n_failed": len(failures),
        }

        result = {
            "status": "completed",
            "model": "LOCATE",
            "dataset": "AGD20K",
            "protocol": "official test.py (data.datatest.TestData)",
            "metrics": "official utils.evaluation.cal_kl / cal_sim / cal_nss",
            "metric_family": "official",
            "divide": divide,
            "num_classes": n_classes,
            "checkpoint": ckpt,
            "input_hw": [CROP, CROP],
            "gt_resized_to": [CROP, CROP],
            "precision": "fp32",
            "torch": torch.__version__,
            "summary": summary,
            "failures": failures[:20],
        }

        os.makedirs(a.out_dir, exist_ok=True)
        with open(os.path.join(a.out_dir, "result.json"), "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)

        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    # ========================================================
    # MODE 1: enkele afbeelding
    # ========================================================

    image_path = os.path.abspath(a.image)
    out_mask = os.path.abspath(a.out_mask)
    out_json = os.path.abspath(a.out_json)
    out_heat = os.path.abspath(a.out_heat) if a.out_heat else None

    # The worker runs with cwd inside the repository, so a relative output
    # path landed in the repo instead of the run folder. Create the folder
    # the caller asked for, and fail with a clear message if it cannot.
    for path in (out_mask, out_json, out_heat):
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)

    if a.affordance not in aff_list:
        raise ValueError(
            f"Affordance '{a.affordance}' bestaat niet in {divide}. "
            f"Keuze: {aff_list}"
        )

    image = Image.open(image_path).convert("RGB")
    x = transform(image).unsqueeze(0).cuda()

    # --------------------------------------------------------
    # Benchmark: tensor op GPU -> genormaliseerde heatmap op CPU
    # --------------------------------------------------------

    def pipeline():
        return infer(x, a.affordance)

    stats = measure(
        pipeline,
        torch.device("cuda"),
        runs=a.runs,
        warmup=a.warmup,
        model=model,
    )

    heat = pipeline().astype(np.float32)

    # --------------------------------------------------------
    # Uitvoer
    # --------------------------------------------------------

    mask = (heat > a.threshold).astype(np.uint8) * 255
    Image.fromarray(mask).save(out_mask)

    if out_heat:
        Image.fromarray((heat * 255).astype(np.uint8)).save(out_heat)

    stats.update({
        "model": "LOCATE",
        "divide": divide,
        "num_classes": n_classes,
        "affordance": a.affordance,
        "input_hw": [CROP, CROP],
        "precision": "fp32",
        "timing_scope": "preprocessed tensor -> normalized heatmap on CPU",
        "threshold": a.threshold,
    })

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(stats, f)


if __name__ == "__main__":

    try:
        main()

    except Exception:
        traceback.print_exc()

        sys.exit(1)
