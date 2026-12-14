"""Uniforme aanroep van alle workers.

Elke worker is een dunne adapter rond een officiële repository. Dit bestand
weet als enige hoe een worker heet, in welke Python-omgeving hij hoort te
draaien en welke argumenten hij nodig heeft. De Gradio-app en de job-queue
praten alleen met dit bestand.

Wat hier NIET gebeurt: modellen laden, masks berekenen, metrics verzinnen.
Alles komt uit de worker, en die roept de officiële code aan.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT))

from orchestrator.model_registry import (  # noqa: E402
    METHODS,
    PROJECT_PYTHON,
    REFERENCE_ROOT,
    inspect_all,
    inspect_method,
)

OUTPUT_ROOT = PROJECT / "runs"
DATA_ROOT = PROJECT / "AGD20K" / "AGD20K"

# The flag each worker really has for its score threshold. AffKernel calls it
# --score-thr and AffNet --fg-threshold; the others --threshold.
THRESHOLD_FLAGS = {
    "affkernel": "--score-thr",
    "affnet": "--fg-threshold",
    "locate": "--threshold",
    "ooal": "--threshold",
    "uad": "--threshold",
    "affordx": "--threshold",
}

# Per worker: script, argumentnaam per veld. Alleen velden die de worker
# echt kent; wat er niet in staat wordt niet doorgegeven.
WORKER_SPECS = {
    "affkernel": {
        "script": "affkernel_worker.py",
        "repo_key": "repo",
        "ckpt_key": "ckpt",
        "config_key": "config",
        "extra": {},
    },
    "affnet": {
        "script": "aff_seg_worker.py",
        "repo_key": "repo",
        "ckpt_key": "ckpt",
        "config_key": None,
        "extra": {"--model": "AffNet", "--num-classes": "8"},
    },
    "locate": {
        "script": "locate_worker.py",
        "repo_key": "repo",
        "ckpt_key": "ckpt",
        "config_key": None,
        "extra": {},
    },
    "ooal": {
        "script": "ooal_worker.py",
        "repo_key": "repo",
        "ckpt_key": "ckpt",
        "config_key": None,
        "extra": {},
    },
    "uad": {
        "script": "uad_worker.py",
        "repo_key": "repo",
        "ckpt_key": "ckpt",
        "config_key": "config",
        "extra": {},
    },
    "affordx": {
        "script": "afford_x_worker.py",
        "repo_key": "repo",
        "ckpt_key": "ckpt",
        "config_key": "config",
        "extra": {},
    },
}

# The three categories the dashboard is organised by. They follow the
# protocol a model actually uses, not its age:
#   1 image-driven     -> fixed class set, image only, per-pixel/mask output
#   2 target-driven    -> explicit target (text label or exemplar), grounding
#   3 task-driven      -> implicit task context or discovery, no pixel labels
CATEGORIES = {
    "1 · Image-driven affordance prediction (closed set)": [
        "affnet", "affkernel",
    ],
    "2 · Explicit target-driven grounding": [
        "locate", "ooal",
    ],
    "3 · Implicit task-driven grounding": [
        "uad", "affordx",
    ],
}

MODEL_CATEGORY = {
    model: category
    for category, models in CATEGORIES.items()
    for model in models
}

# Which input a model needs next to the image?
#   label   -> een affordance-klasse uit de vaste klasselijst (IIT-AFF/UMD/AGD20K)
#   text    -> vrije tekst, het open-vocabulary protocol (UAD)
#   task    -> een taak uit COCO-Tasks, impliciete labels (Afford-X)
MODEL_INPUT = {
    # Category 1 is image-only by definition: a closed class set, no prompt.
    "affkernel": None,
    "affnet": None,
    # Category 2 takes an explicit target.
    "locate": "label",
    "ooal": "label",
    # Category 3 takes implicit task context.
    "uad": "text",
    "affordx": "task",
}

# Same thing in words, for the interface.
INPUT_DESCRIPTION = {
    None: "the image only (fixed class set, nothing else to type)",
    "label": "an affordance class from this model's own class list",
    "text": "free text, e.g. \"region to carry the skis\"",
    "task": "one of the 14 COCO-Tasks tasks",
}

# The 14 COCO-Tasks, exactly as the Afford-X worker itself lists them when it
# rejects an unknown one. The list here used to be a different one, so every
# task the app offered was rejected by the model.
COCO_TASKS = [
    "step on",
    "sit comfortably on",
    "place flowers in",
    "get potatoes out of fire with",
    "water plant with",
    "get lemon out of tea with",
    "dig hole with",
    "open bottle of beer with",
    "open parcel with",
    "serve wine with",
    "pour sugar with",
    "smear butter with",
    "extinguish fire with",
    "pound carpet with",
]

# Alleen deze splits zijn zinvol per model (zelfde protocol = vergelijkbaar).
# Each model gets exactly the datasets it was trained and evaluated on.
# There is no free choice: AffKernel is IIT-AFF, AffNet is UMD,
# LOCATE/OOAL are AGD20K, UAD is AGD20K Unseen, Afford-X is COCO-Tasks.
# CHOC-AFF is dropped: AffNet is the UMD variant.
# The splits each model's dataset actually has on disk, with the real names.
# Seen/Unseen are AGD20K protocol names (UAD uses its Unseen set because it
# takes the affordance as an instruction). UMD is named by its source files:
# category_split for the standard test and novel_split for generalisation.
SPLIT_NAMES = {
    "affkernel": ["test"],                 # IIT-AFF: test.txt (train_and_val.txt, val.txt)
    "affnet": ["test"],                    # UMD: category_split.txt, official held-out test objects
    "locate": ["Seen", "Unseen"],          # AGD20K, the only real Seen/Unseen pair
    "ooal": ["Seen", "Unseen"],
    "uad": ["Unseen"],                     # instruction-conditioned: Unseen only
    "affordx": ["test"],                   # COCO-Tasks: val2017 on disk
}

DATASET_SPLITS = {
    # Only the held-out test list is a valid evaluation split for the released
    # AffKernel checkpoint; the local train/val lists overlap its training data.
    "affkernel": ["iit_aff_test"],
    "affnet": [
        "umd_test", "umd_novel_split_1", "umd_novel_split_2",
    ],
    "locate": ["agd20k_seen", "agd20k_unseen"],
    "ooal": ["agd20k_seen", "agd20k_unseen"],
    "uad": ["agd20k_unseen"],
    "affordx": ["coco_tasks"],
}

# Dataset roots on this machine, checked in this order.
# Which workers can run a whole dataset (they accept --data-root and
# --out-dir). The other workers are single-image only; handing them --divide
# or --data-root made them fail on unknown arguments, which is why
# "Score the whole dataset" never worked for them.
#
# Dataset runs use each repository's evaluator. Afford-X delegates to its
# main.py --eval path, which evaluates COCO-Tasks annotations and aggregates
# the official bbox/mask mAP@0.5 across tasks.
DATASET_CAPABLE = {"locate", "ooal", "affkernel", "affnet", "uad", "affordx"}

# The folder each model's dataset lives in, relative to the project.
def _first_existing(*candidates, subdir="tools", minimum=50):
    """The first candidate that really holds the dataset.

    A partial copy in the project folder must not win over the complete
    release in Downloads: a folder only counts when it has the object
    subfolders. No path is written into a worker.
    """
    for candidate in candidates:
        folder = Path(candidate)

        if (folder / subdir).is_dir():
            entries = [
                entry for entry in (folder / subdir).iterdir()
                if entry.is_dir()
            ]

            if len(entries) >= minimum:
                return folder

    for candidate in candidates:
        if Path(candidate).exists():
            return Path(candidate)

    return Path(candidates[0])


def _agd20k_root():
    """Choose the most complete local AGD20K copy (Seen and Unseen)."""
    candidates = [
        Path.home() / "Downloads" / "AGD20K" / "AGD20K",
        PROJECT / "AGD20K" / "AGD20K",
    ]
    ranked = []
    for root in candidates:
        counts = []
        for split in ("Seen", "Unseen"):
            base = root / split / "testset"
            images = base / "egocentric"
            labels = base / "GT"
            if not images.is_dir() or not labels.is_dir():
                counts = []
                break
            counts.append((
                sum(1 for _ in images.rglob("*.jpg")),
                sum(1 for _ in labels.rglob("*.png")),
            ))
        if counts:
            # Require both test partitions to have actual image/mask pairs;
            # prefer the copy with the most complete evaluation data.
            total_pairs = sum(min(image_count, label_count)
                              for image_count, label_count in counts)
            if all(image_count and label_count for image_count, label_count in counts):
                ranked.append((total_pairs, root))
    return max(ranked, key=lambda item: item[0])[1] if ranked else candidates[-1]


DATASET_ROOT_BY_MODEL = {
    "affkernel": PROJECT / "IIT_Affordances_2017" / "IIT_Affordances_2017",
    "affnet": _first_existing(
        PROJECT / "part-affordance-dataset-tools" / "part-affordance-dataset",
        Path.home() / "Downloads" / "part-affordance-dataset-tools"
        / "part-affordance-dataset",
    ),
    "uad": _agd20k_root(),
    "locate": _agd20k_root(),
    "ooal": _agd20k_root(),
    "affordx": PROJECT / "datasets" / "COCO-Tasks",
}

DATASET_ROOTS = {
    "iit_aff": [
        PROJECT / "IIT_Affordances_2017" / "IIT_Affordances_2017",
    ],
    "umd_part_aff": [
        PROJECT / "part-affordance-dataset-tools" / "part-affordance-dataset",
        Path.home() / "Downloads" / "part-affordance-dataset-tools"
        / "part-affordance-dataset",
    ],
    "agd20k_seen": [DATA_ROOT],
    "agd20k_unseen": [DATA_ROOT],
    "coco_tasks": [
        PROJECT / "datasets" / "COCO-Tasks",
    ],
}


def python_for(model_key: str) -> str:
    """Python-omgeving van het model, zoals de registry die vastlegt."""
    info = inspect_method(model_key, include_provenance=False)
    return info.get("python") or str(PROJECT_PYTHON)


def availability() -> list[dict]:
    """Wat is er per model aanwezig: repo, checkpoint, config, env."""
    rows = []

    for key, info in inspect_all().items():
        rows.append(
            {
                "model": key,
                "name": info["name"],
                "repo_commit": (info.get("provenance") or {}).get(
                    "repository_commit"
                ),
                "repository": info.get("repo"),
                "worker": info.get("worker"),
                "worker_ok": info.get("worker_exists"),
                "python": info.get("python"),
                "checkpoint": info.get("checkpoint"),
                "checkpoint_ok": info.get("checkpoint_found"),
                "config": info.get("config"),
                "evaluator": info.get("evaluator"),
                "evaluator_ok": info.get("evaluator_found"),
                "datasets": DATASET_SPLITS.get(key, []),
                "notes": info.get("notes", []),
            }
        )

    return rows


def single_image_command(
    model_key: str,
    image: str | Path,
    out_dir: str | Path,
    runs: int = 20,
    warmup: int = 5,
    prompt: str | None = None,
    threshold: float | None = None,
) -> list[str]:
    """Bouwt het CLI-commando voor één afbeelding, met de officiële paden.

    prompt is wat het model naast de afbeelding nodig heeft: een
    affordance-label (label-modellen), vrije tekst (UAD) of een COCO-Taak
    (Afford-X). Zonder prompt gebruikt de worker zijn eigen standaard.
    """
    spec = WORKER_SPECS.get(model_key)

    if spec is None:
        raise KeyError(f"Onbekend model: {model_key}")

    info = inspect_method(model_key, include_provenance=False)

    if not info:
        raise KeyError(f"Model niet in de registry: {model_key}")

    if not info.get("checkpoint_found"):
        raise FileNotFoundError(
            f"{info['name']}: geen checkpoint geconfigureerd of gevonden."
        )

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    command = [
        info.get("python") or str(PROJECT_PYTHON),
        str(PROJECT / spec["script"]),
        "--repo", str(info["repo"]),
        "--ckpt", str(info["checkpoint"]),
        "--image", str(Path(image).resolve()),
        "--out-json", str(out_dir / "result.json"),
        "--runs", str(int(runs)),
        "--warmup", str(int(warmup)),
    ]

    if spec.get("config_key") and info.get("config"):
        if model_key == "affordx":
            # Afford-X reads its dataset config through the repository's own
            # argument parser, which the worker forwards with --af-args.
            command += [
                "--af-args", f"--dataset_config {info['config']}"
            ]
        else:
            command += ["--config", str(info["config"])]

    for flag, value in spec["extra"].items():
        # The threshold flag is added below from the caller's value; adding
        # it here too would pass it twice.
        if flag in THRESHOLD_FLAGS:
            continue

        command += [flag, value]

    if threshold is not None:
        flag = THRESHOLD_FLAGS.get(model_key)

        if flag:
            command += [flag, f"{float(threshold):.3f}"]

    kind = MODEL_INPUT.get(model_key)

    if prompt:
        if kind == "label":
            command += ["--affordance", str(prompt)]
        elif kind == "text":
            command += ["--task", str(prompt)]
        elif kind == "task":
            command += ["--task", str(prompt)]

    # Every model writes its prediction, and every model that produces a
    # dense score map also writes that map. Without these flags the workers
    # ran but nothing was drawn, which is why the visualisation tab was empty.
    mask_path = out_dir / "mask.png"
    heat_path = out_dir / "heatmap.png"

    # Every model here produces a hard mask, LOCATE and OOAL included: their
    # workers write the thresholded prediction to --out-mask and refuse to run
    # without it. Leaving them out of this list was why an uploaded image
    # failed with "locate_worker.py: error: --out-mask is verplicht".
    if model_key in (
        "affkernel", "affnet", "uad", "affordx", "locate", "ooal",
    ):
        command += ["--out-mask", str(mask_path)]

    # Every model that predicts several affordance classes writes a second
    # mask with the class id per pixel, so the classes can be shown in colour
    # instead of only being readable in the JSON.
    if model_key in ("affkernel", "affnet", "affordx"):
        command += ["--out-classes", str(out_dir / "mask_classes.png")]

    if model_key in ("locate", "ooal", "uad"):
        command += ["--out-heat", str(heat_path)]

    return command


def dataset_command(
    model_key: str,
    split: str,
    out_dir: str | Path,
    max_images: int | None = None,
    warmup: int = 0,
    chunk_count: int | None = None,
    chunk_index: int | None = None,
) -> list[str]:
    """Bouwt het CLI-commando voor een officiële dataset-evaluatie."""
    spec = WORKER_SPECS.get(model_key)

    if spec is None:
        raise KeyError(f"Onbekend model: {model_key}")

    if split not in DATASET_SPLITS.get(model_key, []):
        raise ValueError(
            f"{model_key} heeft geen protocol voor {split}; "
            f"beschikbaar: {DATASET_SPLITS.get(model_key, [])}"
        )

    info = inspect_method(model_key, include_provenance=False)
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if model_key not in DATASET_CAPABLE:
        raise ValueError(
            f"{model_key} has no dataset mode yet: its worker only runs one "
            f"image at a time. Scoring the whole dataset needs a dataset mode "
            f"in that worker first."
        )

    if model_key == "affordx":
        checkpoint = info.get("checkpoint") if info.get("checkpoint_found") else None
        config = info.get("config")
        if not checkpoint:
            raise FileNotFoundError("Afford-X COCO-Tasks checkpoint is unavailable.")
        if not config:
            raise FileNotFoundError("Afford-X COCO-Tasks dataset config is unavailable.")

        # The released COCO-Tasks test annotations describe COCO 2014
        # validation images. Keep the repository config untouched and create a
        # run-local copy with this machine's official image/annotation paths.
        coco_root = Path.home() / "Downloads" / "val2014"
        coco_images = coco_root / "val2014"
        annotations = PROJECT / "datasets" / "COCO-Tasks" / "annotations"
        if not coco_images.is_dir():
            raise FileNotFoundError(
                f"COCO-Tasks val2014 images are missing: {coco_images}"
            )
        if not annotations.is_dir() or not all(
            (annotations / f"task_{task}_test.json").is_file()
            for task in range(1, 15)
        ):
            raise FileNotFoundError(
                f"COCO-Tasks task test annotations are incomplete: {annotations}"
            )
        with open(config, "r", encoding="utf-8") as source:
            run_config = json.load(source)

        # A full COCO-Tasks run is prohibitively long on the 4 GB laptop GPU.
        # Use a deterministic, evenly spaced sample from every official task;
        # the worker still calls the repository's own model and COCO evaluator.
        # Pass max_images=0 to explicitly request the full protocol.
        subset_per_task = 50 if max_images is None else int(max_images)
        annotation_root = annotations
        manifest = {}
        if subset_per_task > 0:
            annotation_root = out_dir / "task_subset_annotations"
            annotation_root.mkdir(parents=True, exist_ok=True)
            for task in range(1, 15):
                source_path = annotations / f"task_{task}_test.json"
                task_data = json.loads(source_path.read_text(encoding="utf-8"))
                all_images = task_data.get("images", [])
                if not all_images:
                    raise ValueError(f"COCO-Tasks task {task} has no images.")
                count = min(subset_per_task, len(all_images))
                if count == len(all_images):
                    selected = all_images
                elif count == 1:
                    selected = [all_images[len(all_images) // 2]]
                else:
                    indices = [
                        round(i * (len(all_images) - 1) / (count - 1))
                        for i in range(count)
                    ]
                    selected = [all_images[index] for index in indices]
                selected_ids = {image["id"] for image in selected}
                missing = [
                    image["file_name"] for image in selected
                    if not (coco_images / image["file_name"]).is_file()
                ]
                if missing:
                    raise FileNotFoundError(
                        f"COCO-Tasks task {task} is missing sampled image: {missing[0]}"
                    )
                task_data["images"] = selected
                task_data["annotations"] = [
                    annotation for annotation in task_data.get("annotations", [])
                    if annotation.get("image_id") in selected_ids
                ]
                (annotation_root / f"task_{task}_test.json").write_text(
                    json.dumps(task_data), encoding="utf-8"
                )
                manifest[str(task)] = [
                    image["file_name"] for image in selected
                ]
            (out_dir / "subset_manifest.json").write_text(
                json.dumps({
                    "selection": "evenly spaced in official annotation order",
                    "images_per_task": subset_per_task,
                    "tasks": manifest,
                }, indent=2),
                encoding="utf-8",
            )

        run_config["coco_path"] = str(coco_root)
        run_config["refexp_ann_path"] = str(annotation_root)
        run_config["catid2name_path"] = str(
            Path(info["repo"]) / "data" / "id2name.json"
        )
        scope = f"subset{subset_per_task}" if subset_per_task > 0 else "full"
        run_config_path = out_dir / f"tdod_coco_tasks_val2014_{scope}.json"
        run_config_path.write_text(
            json.dumps(run_config, indent=2), encoding="utf-8"
        )

        command = [
            info.get("python") or str(PROJECT_PYTHON),
            str(PROJECT / spec["script"]),
            "--repo", str(info["repo"]),
            "--ckpt", str(checkpoint),
            "--out-json", str(out_dir / "result.json"),
            "--official-eval",
            "--af-args", f'--dataset_config "{run_config_path}"',
        ]
        if subset_per_task > 0:
            command += ["--subset-per-task", str(subset_per_task)]
        return command

    command = [
        info.get("python") or str(PROJECT_PYTHON),
        str(PROJECT / spec["script"]),
        "--repo", str(info.get("repo")),
        "--data-root", str(DATASET_ROOT_BY_MODEL.get(model_key, DATA_ROOT)),
        "--out-dir", str(out_dir),
    ]

# Only AGD20K has Seen/Unseen. IIT-AFF and UMD have an ordinary split, and
    # sending them --divide is what made the worker reject the whole command.
    if model_key in ("locate", "ooal"):
        command += [
            "--divide",
            "Seen" if split == "agd20k_seen" else "Unseen",
        ]
    elif model_key == "uad":
        command += [
            "--split",
            "unseen" if split.endswith("unseen") else "seen",
        ]
    elif model_key == "affkernel":
        command += ["--split", split.rsplit("_", 1)[-1]]

        if chunk_count:
            command += [
                "--chunk-count", str(int(chunk_count)),
                "--chunk-index", str(int(chunk_index or 0)),
            ]
    elif model_key == "affnet":
        # UMD protocol keys map to their official file-defined split names.
        command += ["--split", split.split("_", 1)[1]]

    split_checkpoints = info.get("dataset_checkpoints") or {}
    if split in split_checkpoints:
        checkpoint = split_checkpoints[split]
        if not checkpoint:
            raise FileNotFoundError(
                f"{info['name']} checkpoint for split {split} is not available."
            )
    else:
        checkpoint = info.get("checkpoint") if info.get("checkpoint_found") else None

    if checkpoint:
        command += ["--ckpt", str(checkpoint)]

    if spec.get("config_key") and info.get("config"):
        if model_key == "affordx":
            # Afford-X reads its dataset config through the repository's own
            # argument parser, which the worker forwards with --af-args.
            command += [
                "--af-args", f"--dataset_config {info['config']}"
            ]
        else:
            config_path = info["config"]
            if model_key == "uad":
                # Official AGD20K evaluation must use the released OpenAI
                # embedding checkpoint/config pair. Keep single-image/demo
                # runs on the local MiniLM pair selected by the registry.
                repo = Path(info["repo"])
                config_path = repo / "configs" / "eval_agd.yaml"
                checkpoint_path = repo / "checkpoints" / "eval_agd.pth"
                if not config_path.is_file() or not checkpoint_path.is_file():
                    raise FileNotFoundError(
                        "Official UAD evaluation requires configs/eval_agd.yaml "
                        "and checkpoints/eval_agd.pth in the UAD repository."
                    )
                # Replace the registry's local checkpoint argument with the
                # official evaluation checkpoint; do not mix encoder families.
                command[command.index("--ckpt") + 1] = str(checkpoint_path)
            command += ["--config", str(config_path)]

    for flag, value in spec["extra"].items():
        if flag == "--num-classes":
            continue
        command += [flag, value]

    if max_images:
        command += ["--max-images", str(int(max_images))]

    if warmup and model_key in ("locate", "ooal", "uad"):
        command += ["--warmup", str(int(warmup))]

    return command


METRIC_DISPLAY = {
    "KLD": f"KLD ({chr(8595)})",
    "SIM": f"SIM ({chr(8593)})",
    "NSS": f"NSS ({chr(8593)})",
    "NSS@0.5": f"NSS-0.5 ({chr(8593)})",
    "Mean P": "Mean precision",
    "Mean R": "Mean recall",
    "Mean IoU": "Mean IoU",
    "Fwbeta": "F-beta",
    "Fbeta_w (b2=0.3)": "F-beta (beta^2=0.3)",
    "Fbeta_w (b2=1.0)": "F-beta (beta^2=1.0)",
    "mAP_box@0.5": "mAP box@0.5",
    "mAP_mask@0.5": "mAP mask@0.5",
}

METRIC_DIRECTIONS = {
    "KLD": "lower",
    "SIM": "higher",
    "NSS": "higher",
    "NSS@0.5": "higher",
    "Mean P": "higher",
    "Mean R": "higher",
    "Mean IoU": "higher",
    "Fwbeta": "higher",
    "Fbeta_w (b2=0.3)": "higher",
    "Fbeta_w (b2=1.0)": "higher",
    "mAP_box@0.5": "higher",
    "mAP_mask@0.5": "higher",
}

# Fixed display domains give every spoke the same normalized radius. Raw
# metric values remain in the Results table and radar legend. NSS is not
# mathematically bounded; this is a visualization range, with values outside
# it clipped in the radar only.
METRIC_DISPLAY_RANGES = {
    "KLD": (0.0, 4.0),
    "SIM": (0.0, 1.0),
    "NSS": (-1.0, 4.0),
    "NSS@0.5": (-1.0, 4.0),
}


def display_name(name: str) -> str:
    """The mathematical form of a metric name, for tables and charts."""
    return METRIC_DISPLAY.get(name, name)


def metric_quality(name: str, value: float) -> float:
    """Map an official score to a bounded, higher-is-better display radius."""
    base = name.split("(")[0].strip()
    low, high = METRIC_DISPLAY_RANGES.get(base, (0.0, 1.0))
    scaled = max(0.0, min(1.0, (float(value) - low) / (high - low)))
    return 1.0 - scaled if METRIC_DIRECTIONS.get(base) == "lower" else scaled


def metric_names(model_key: str) -> list[str]:
    """The metrics this model's own repository actually prints.

    Nothing is added that the repository does not report:

      affkernel   src/data/iit/iit_eval.py prints
                  "mean F_beta^w for Affordance Masks" (beta^2 = 0.3) and
                  tools/decompose_fbw_gap.py prints the beta^2 = 1 value.
      affnet      aff-seg-eval src/eval_toolkit.py prints Class IoU / P / R /
                  Fwbeta per class plus their means (task 2 = IoU, task 1 =
                  Fwbeta).
      locate      utils/evaluation.py cal_kl / cal_sim / cal_nss, printed by
      ooal        the repository's own test.py.
      affordx     main.py --eval prints task-averaged mAP@0.5 for boxes and
                  masks, matching the paper's reported metric family.
      uad         src/eval_agd.py prints "KL:", "SIM:", "NSS:" and "NSS_05:"
                  on the AGD20K Unseen split.
    """
    if model_key == "affkernel":
        # beta²=1 is the paper's primary cross-paper score, beta²=0.3 is the
        # reported AffordanceNet-lineage comparison. AP is not a paper metric.
        return [
            "Fbeta_w (b2=1.0)",
            "Fbeta_w (b2=0.3)",
        ]

    if model_key == "uad":
        # src/eval_agd.py prints, verbatim:
        #   "KL: x, SIM: y, NSS: z, NSS_05: w"
        # All four are printed numbers, so all four are listed.
        return ["KLD", "SIM", "NSS", "NSS@0.5"]

    if model_key == "affnet":
        # aff-seg-eval src/eval_toolkit.py prints, verbatim:
        #   "Class P total: ... | Mean P: x"            (task 2)
        #   "Class R total: ... | Mean R: y"            (task 2)
        #   "Class IoU total: ... | Mean IoU: z"        (task 2)
        #   "Class Fwbeta total: ... | Mean Fwbeta: w"  (task 1)
        # The paper-level measures used in this benchmark are IoU and
        # weighted F-beta. The evaluator's P/R diagnostics can contain -1 or
        # NaN for missing classes, so they are not presented as scores.
        return ["Mean IoU", "Fwbeta"]

    if model_key in ("locate", "ooal"):
        return ["KLD", "SIM", "NSS"]

    if model_key == "affordx":
        return ["mAP_box@0.5", "mAP_mask@0.5"]

    return []


def labels_for(model_key: str, split: str | None = None) -> list[str]:
    """De klassen waaruit dit model kan kiezen, uit de officiële repo.

    De lijsten worden niet hier bedacht: ze komen uit de repository die het
    model definieert (AGD20K in data/agd20k_ego.py, UMD in de aff-seg
    class file, IIT-AFF in de IIT-datasetmap).
    """
    kind = MODEL_INPUT.get(model_key)

    if kind == "task":
        return list(COCO_TASKS)

    if kind == "text":
        # UAD is open-vocabulary: elk vrij tekstveld is geldig.
        return []

    if model_key in ("locate", "ooal"):
        return _agd20k_classes(split or "Unseen")

    if model_key == "affnet":
        return _umd_classes()

    if model_key == "affkernel":
        return _iit_classes()

    return []


def _agd20k_classes(divide: str) -> list[str]:
    """Affordance-lijst van AGD20K, gelezen uit de officiële repo."""
    repo = REFERENCE_ROOT / "OOAL" / "data" / "agd20k_ego.py"

    if not repo.is_file():
        return []

    import re

    name = "SEEN_AFF" if divide == "Seen" else "UNSEEN_AFF"
    text = repo.read_text(encoding="utf-8")
    match = re.search(rf"^{name}\s*=\s*\[(.*?)\]", text, re.S | re.M)

    if not match:
        return []

    return re.findall(r"[\"']([^\"']+)[\"']", match.group(1))


def _umd_classes() -> list[str]:
    """UMD Part Affordance klassen uit de aff-seg class file."""
    for candidate in (
        REFERENCE_ROOT / "aff-seg" / "src" / "split" / "umd_classes.txt",
        PROJECT / "aff-seg" / "src" / "split" / "umd_classes.txt",
    ):
        if candidate.is_file():
            return [
                line.strip()
                for line in candidate.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

    return [
        "grasp", "cut", "scoop", "contain", "pound", "support",
        "wrap-grasp", "display",
    ]


def _iit_classes() -> list[str]:
    """IIT-AFF affordance classes, read from the official repo."""
    import re

    source = REFERENCE_ROOT / "affkernel" / "src" / "data" / "iit" / "iit_dataset.py"

    if source.is_file():
        text = source.read_text(encoding="utf-8")
        match = re.search(
            r"affordance_classes\s*=\s*\[(.*?)\]", text, re.S
        )

        if match:
            names = re.findall(r"[\"']([^\"']+)[\"']", match.group(1))

            # "__background__" is not a prediction a user can ask for.
            return [name for name in names if not name.startswith("__")]

    return []


def read_result(out_dir: str | Path) -> dict | None:
    """Leest het resultaat-JSON van een run, als het bestaat."""
    path = Path(out_dir) / "result.json"

    if not path.is_file():
        return None

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def hardware_snapshot() -> dict:
    """Actuele CPU-, RAM-, GPU- en VRAM-stand (diagnostiek, geen score)."""
    snapshot = {
        "cpu_percent": None,
        "ram_used_gb": None,
        "ram_total_gb": None,
        "gpu_name": None,
        "gpu_util_percent": None,
        "vram_used_mb": None,
        "vram_total_mb": None,
    }

    try:
        import psutil

        snapshot["cpu_percent"] = psutil.cpu_percent(interval=0.2)
        memory = psutil.virtual_memory()
        snapshot["ram_used_gb"] = round(
            (memory.total - memory.available) / 1024**3, 2
        )
        snapshot["ram_total_gb"] = round(memory.total / 1024**3, 2)
    except ImportError:
        pass

    try:
        import torch

        if torch.cuda.is_available():
            snapshot["gpu_name"] = torch.cuda.get_device_name()
            snapshot["vram_used_mb"] = round(
                torch.cuda.memory_allocated() / 1024**2, 1
            )
            snapshot["vram_total_mb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1024**2, 1
            )

            try:
                import pynvml

                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                rates = pynvml.nvmlDeviceGetUtilizationRates(handle)
                used = pynvml.nvmlDeviceGetMemoryInfo(handle)
                snapshot["gpu_util_percent"] = rates.gpu
                snapshot["vram_used_mb"] = round(used.used / 1024**2, 1)
            except Exception:
                pass
    except ImportError:
        pass

    return snapshot


def _cli() -> int:
    """Kleine CLI zodat een run ook zonder Gradio te starten is."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--image")
    parser.add_argument("--split")
    parser.add_argument("--out-dir")
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--print-command", action="store_true")
    args = parser.parse_args()

    if args.list:
        print(json.dumps(availability(), indent=2))
        return 0

    if not args.model:
        parser.error("geef --model (of --list)")

    out_dir = args.out_dir or OUTPUT_ROOT / args.model

    if args.split:
        command = dataset_command(
            args.model, args.split, out_dir, args.max_images
        )
    else:
        if not args.image:
            parser.error("geef --image of --split")

        command = single_image_command(
            args.model, args.image, out_dir, args.runs, args.warmup
        )

    print(" ".join(command))

    if args.print_command:
        return 0

    return subprocess.call(command, cwd=str(PROJECT))


if __name__ == "__main__":
    raise SystemExit(_cli())
