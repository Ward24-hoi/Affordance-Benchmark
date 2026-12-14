"""Draait in de eigen venv van OOAL.

Twee modes:
  1. enkele afbeelding (--image, --affordance, --out-mask, --out-json):
     1 afbeelding + 1 affordance -> masker, heatmap + tijden.
     Aangeroepen door models.run_ooal().
  2. hele AGD20K-testset (--data-root, --out-dir): officieel protocol.
     Zelfde dataloader (data.agd20k_ego.TestData), modelaanroep,
     normalisatie (utils.util.normalize_map), GT-verwerking (uint8 /255,
     cv2.resize naar 224) en metrics (utils.evaluation.cal_kl / cal_sim /
     cal_nss) als test.py van de OOAL-repo. Schrijft result.json met
     summary + per-afbeelding-latencies naar --out-dir.

Preprocessing en aanroep volgen test.py / data/agd20k_ego.py van de OOAL-repo.

Meetgrens (gelijk aan locate_worker.py): genormaliseerde invoertensor op GPU
-> genormaliseerde heatmap 224x224 op CPU (incl. cv2-resize en min-max).
"""

# VOOR de sys.path-opschoning in main(), anders zijn deze modules niet te vinden.
from bench_utils import measure

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback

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
    ap.add_argument("--divide", default="Seen", choices=["Seen", "Unseen"])
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    # dataset-mode (officieel protocol; vervangt de oude agd_eval-module)
    ap.add_argument("--data-root", default=None,
                    help="AGD20K root met <divide>/testset/{egocentric,GT}")
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()

    a.agd_root = a.data_root
    dataset_mode = bool(a.agd_root)

    if dataset_mode:
        if not a.out_dir:
            ap.error("--out-dir is verplicht samen met --agd-root")

        _OUT_DIR = os.path.abspath(a.out_dir)
        agd_root = os.path.abspath(a.agd_root)

        os.makedirs(_OUT_DIR, exist_ok=True)
        def write_progress(out_dir, **fields):
            """Voortgang voor de app; geen invloed op de evaluatie zelf."""
            with open(os.path.join(out_dir, "progress.json"), "w",
                      encoding="utf-8") as handle:
                json.dump({"model": "OOAL", **fields}, handle)

        write_progress(_OUT_DIR, status="starting", phase="loading model")
    else:
        for needed in ("image", "affordance", "out_mask", "out_json"):
            if getattr(a, needed) is None:
                ap.error("--%s is verplicht (zonder --agd-root)" % needed.replace("_", "-"))

    ckpt = os.path.abspath(a.ckpt)

    # Haal de map van dit script uit het zoekpad: daar staat de models.py van de
    # benchmark-app, die anders het pakket 'models' van de OOAL-repo overschaduwt.
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path = [p for p in sys.path if os.path.abspath(p or ".") != here]

    repo = os.path.abspath(a.repo)
    sys.path.insert(0, repo)
    os.chdir(repo)

    # Gebruik de certificaten van Windows (nodig bij antivirus/proxy die SSL onderschept)
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass

    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms

    # DINOv2 (main) gebruikt F.scaled_dot_product_attention, pas beschikbaar vanaf
    # torch 2.0. OOAL draait op torch 1.12.1, dus maak de functie zelf aan.
    # Let op: deze eigen versie gebruikt gewone matmul en is trager dan de
    # ingebouwde kernel; noteer de torch-versie bij je latency-cijfers.
    import math
    import torch.nn.functional as F
    if not hasattr(F, "scaled_dot_product_attention"):
        def _sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None):
            scale = scale if scale is not None else 1.0 / math.sqrt(q.size(-1))
            attn = (q @ k.transpose(-2, -1)) * scale
            if is_causal:
                causal = torch.ones(q.size(-2), k.size(-2), dtype=torch.bool, device=q.device).tril()
                attn = attn.masked_fill(~causal, float("-inf"))
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    attn = attn.masked_fill(~attn_mask, float("-inf"))
                else:
                    attn = attn + attn_mask
            attn = attn.softmax(dim=-1)
            if dropout_p > 0.0:
                attn = F.dropout(attn, p=dropout_p)
            return attn @ v

        F.scaled_dot_product_attention = _sdpa

    # models/clip/clip.py doet `from pkg_resources import packaging`, maar
    # gebruikt daarvan alleen `packaging.version.parse`. setuptools >= 81
    # levert pkg_resources niet meer mee; er wordt niets geïnstalleerd, de
    # (officiële) import wordt alleen doorverwezen naar het `packaging`-pakket
    # dat al aanwezig is.
    if importlib.util.find_spec("pkg_resources") is None:
        import packaging
        import packaging.version
        import types as _types

        _shim = _types.ModuleType("pkg_resources")
        _shim.packaging = packaging
        _shim.packaging.version = packaging.version
        sys.modules["pkg_resources"] = _shim

    from data.agd20k_ego import SEEN_AFF, UNSEEN_AFF
    from models.ooal import Net

    if not torch.cuda.is_available():
        raise RuntimeError("OOAL gebruikt .cuda() en heeft een GPU nodig (CUDA niet beschikbaar).")

    # The released checkpoint (OOAL/weights/ooal.pth, iter 5999) was trained
    # with all 36 AGD20K affordances and stores its prompt embeddings 68
    # tokens wide, which does not match the 77-token CLIP context of this
    # tokenizer; test.py hits the same size mismatch. Only the learned
    # context vectors (prompt_learner.ctx) are strict. The embedding buffers
    # are regenerated for the class names used in this run, exactly as
    # models/coop.py documents for its own token_prefix/token_suffix.
    BUFFER_KEYS = ("prompt_learner.token_prefix", "prompt_learner.token_suffix")
    class_names = SEEN_AFF if a.divide == "Seen" else UNSEEN_AFF

    if not dataset_mode and a.affordance not in class_names:
        raise ValueError(f"Onbekende affordance '{a.affordance}'. Keuze: {class_names}")

    crop_size = 224
    data_root = "./dataset/"

    # Zelfde argumenten als test.py, voor het geval Net ze uit args leest
    args = argparse.Namespace(
        data_root=data_root, model_file=ckpt, save_path="./save_preds",
        divide=a.divide, crop_size=crop_size, resize_size=256,
        test_batch_size=1, test_num_workers=0, gpu="0", viz=False,
        class_names=class_names,
        mask_root=os.path.join(data_root, a.divide, "testset", "GT"),
    )

    model = Net(args, 768, 512).cuda()
    model.eval()
    state_dict = torch.load(ckpt, map_location="cuda")["model_state_dict"]
    dropped = [key for key in BUFFER_KEYS if key in state_dict]

    for key in dropped:
        del state_dict[key]

    if dropped:
        print(f"[INFO] Regenerated from class names: {dropped}")

    load_info = model.load_state_dict(state_dict, strict=False)

    n_missing, n_unexpected = len(load_info.missing_keys), len(load_info.unexpected_keys)
    print(f"[INFO] Checkpoint geladen | missing: {n_missing} | unexpected: {n_unexpected}")
    if n_missing or n_unexpected:
        print("[WARN] Checkpoint past niet volledig op het model.")
        print("[WARN] Missing (eerste 5):", load_info.missing_keys[:5])
        print("[WARN] Unexpected (eerste 5):", load_info.unexpected_keys[:5])

    tf = transforms.Compose([
        transforms.Resize((crop_size, crop_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    def postprocess(pred):
        # normalize_map uit utils/util.py
        heat = np.array(pred.squeeze().data.cpu()).astype(np.float32)
        heat = cv2.resize(heat, dsize=(crop_size, crop_size))
        return (heat - heat.min()) / (heat.max() - heat.min() + 1e-10)

    gt_aff_cache = {}

    def gt_aff_for(aff):
        if aff not in gt_aff_cache:
            gt_aff_cache[aff] = torch.tensor([class_names.index(aff)])
        return gt_aff_cache[aff]

    def infer(x, aff):
        return postprocess(model(x, gt_aff=gt_aff_for(aff)))

    # ========================================================
    # MODE 2: hele testset (officieel protocol)
    #
    # Zelfde dataloader, modelaanroep, normalisatie en metrics als test.py:
    #   data.agd20k_ego.TestData  -> image, gt_aff, object, mask_path
    #   model(image.cuda(), gt_aff=gt_aff) -> 14x14 CAM
    #   utils.util.normalize_map  -> 224x224, min-max
    #   GT: uint8-masker uit testset/GT, /255, cv2.resize naar 224x224
    #   utils.evaluation.cal_kl / cal_sim / cal_nss
    # ========================================================

    if dataset_mode:
        from data.agd20k_ego import TestData
        from utils.evaluation import cal_kl, cal_sim, cal_nss
        from utils.util import normalize_map

        write_progress(_OUT_DIR, model="OOAL", status="running", phase="dataset")

        testset = TestData(
            data_root=a.data_root or os.path.join(repo, "dataset"),
            divide=a.divide,
            crop_size=crop_size,
        )

        n_total = len(testset)
        dataset_probe = [False, False]
        limit = int(a.max_images) if a.max_images else n_total
        visual_count = min(5, max(0, min(limit, n_total)))
        visual_indices = set(
            np.linspace(0, min(limit, n_total) - 1, visual_count, dtype=int).tolist()
        ) if visual_count else set()

        per_image = []
        failures = []

        start = time.perf_counter()

        for index in range(min(limit, n_total)):
            try:
                # The official TestData calls AFF_CLASS.index(aff_name) on the
                # "affordance" folder name, which here is the dataset root
                # because it splits the path on "/". That is a Windows-only
                # bug in __getitem__: probe it once, and otherwise take the
                # class from the same path components that build the sample
                # list. The transform and normalisation remain the dataset's.
                if index == 0 and not dataset_probe[0]:
                    try:
                        testset[0]
                        dataset_probe[0] = True
                    except (ValueError, IndexError):
                        dataset_probe[0] = False
                        dataset_probe[1] = True
                        print("[INFO] TestData.__getitem__ unusable on Windows; "
                              "samples are read with the same transforms.")

                if not dataset_probe[0]:
                    parts = os.path.relpath(
                        testset.image_list[index], testset.ego_path
                    ).split(os.sep)
                    image = testset.load_img(testset.image_list[index])
                    gt_aff = (SEEN_AFF if a.divide == "Seen" else UNSEEN_AFF).index(parts[-3])
                    _object = parts[-2]
                    mask_path = ""
                else:
                    image, gt_aff, _object, mask_path = testset[index]

                # TestData.__getitem__ splits the image path on "/", which
                # Windows paths do not contain, so the GT path comes back
                # unusable. The GT file is the same relative path under GT/
                # with a .png extension; test.py relies on the same layout.
                relative = os.path.relpath(
                    testset.image_list[index], testset.ego_path
                )
                parts = relative.split(os.sep)
                mask_path = os.path.join(
                    testset.mask_path, *parts[:-1],
                    os.path.splitext(parts[-1])[0] + ".png",
                )

                if index < a.warmup:
                    pass

                t0 = time.perf_counter()
                with torch.inference_mode():
                    ego_pred = model(
                        image.unsqueeze(0).cuda(),
                        gt_aff=torch.tensor([gt_aff]),
                    )
                ego_pred = np.array(ego_pred.squeeze().data.cpu())
                ego_pred = normalize_map(ego_pred, crop_size)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                latency_ms = (time.perf_counter() - t0) * 1000.0

                gt = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if gt is None:
                    raise FileNotFoundError(f"GT niet gevonden: {mask_path}")
                gt = gt / 255.0
                gt = cv2.resize(gt, (crop_size, crop_size))

                # The proof pictures: which image this was, and where its
                # prediction landed, so a sample can be shown afterwards
                # without re-running the model.
                heat_path = None
                if index in visual_indices:
                    sample_dir = os.path.join(_OUT_DIR, "samples")
                    os.makedirs(sample_dir, exist_ok=True)
                    stem = os.path.splitext(os.path.basename(
                        testset.image_list[index]))[0]
                    heat_path = os.path.join(
                        sample_dir, f"{index:05d}_{stem}.npy"
                    )
                    np.save(heat_path, ego_pred.astype(np.float32))
                image_path = testset.image_list[index]

                per_image.append({
                    "image": mask_path,
                    "ground_truth_heatmap": mask_path,
                    "input_image": image_path,
                    "heatmap": heat_path,
                    "latency_ms": latency_ms,
                    "kld": float(cal_kl(ego_pred, gt)),
                    "sim": float(cal_sim(ego_pred, gt)),
                    "nss": float(cal_nss(ego_pred, gt)),
                })

            except Exception as error:  # per afbeelding rapporteren
                failures.append(f"{index}: {type(error).__name__}: {error}")

        if not per_image:
            raise RuntimeError(
                "Geen enkele afbeelding geëvalueerd. "
                + (failures[0] if failures else "")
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
            "model": "OOAL",
            "dataset": "AGD20K",
            "protocol": "official test.py (data.agd20k_ego.TestData)",
            "metrics": "official utils.evaluation.cal_kl / cal_sim / cal_nss",
            "metric_family": "official",
            "divide": a.divide,
            "checkpoint": ckpt,
            "input_hw": [crop_size, crop_size],
            "gt_resized_to": [crop_size, crop_size],
            "precision": "fp32",
            "torch": torch.__version__,
            "missing_keys": n_missing,
            "unexpected_keys": n_unexpected,
            "summary": summary,
            "failures": failures[:20],
        }

        os.makedirs(_OUT_DIR, exist_ok=True)
        with open(os.path.join(_OUT_DIR, "result.json"), "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)

        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    # ========================================================
    # MODE 1: enkele afbeelding
    # ========================================================

    image_path = os.path.abspath(a.image)
    out_mask, out_json = os.path.abspath(a.out_mask), os.path.abspath(a.out_json)

    # cwd is the repository while this runs, so a relative output path used to
    # land there; make the run folder first.
    for path in (out_mask, out_json, os.path.abspath(a.out_heat) if a.out_heat else None):
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)

    image = Image.open(image_path).convert("RGB")
    x = tf(image).unsqueeze(0).cuda()

    def pipeline():
        return infer(x, a.affordance)

    # --------------------------------------------------------
    # Benchmark (warm-up, percentielen, VRAM, GPU-util, params)
    # --------------------------------------------------------

    timing = measure(
        pipeline,
        torch.device("cuda"),
        runs=a.runs,
        warmup=a.warmup,
        model=model,
        # Match the official test path and LOCATE's benchmark context. This
        # avoids timing OOAL with the less optimized no_grad context.
        inference_mode=True,
    )

    with torch.no_grad():
        heat = pipeline()

    mask = (heat > a.threshold).astype(np.uint8) * 255
    Image.fromarray(mask).save(out_mask)
    if a.out_heat:
        Image.fromarray((heat * 255).astype(np.uint8)).save(os.path.abspath(a.out_heat))

    result = timing
    result["model"] = "OOAL"
    result["divide"] = a.divide
    result["affordance"] = a.affordance
    result["input_hw"] = [crop_size, crop_size]
    result["precision"] = "fp32"
    result["threshold"] = a.threshold
    result["missing_keys"] = n_missing
    result["unexpected_keys"] = n_unexpected
    result["timing_scope"] = "tensor op GPU -> genormaliseerde heatmap op CPU"

    with open(out_json, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()

        if _OUT_DIR:
            try:
                with open(os.path.join(_OUT_DIR, "error.txt"), "w", encoding="utf-8") as handle:
                    handle.write(traceback.format_exc())
            except OSError:
                pass

        sys.exit(1)
