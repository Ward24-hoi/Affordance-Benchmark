from __future__ import annotations

from pathlib import Path
from typing import Any


PROJECT = Path(__file__).resolve().parents[1]
REFERENCE_ROOT = Path(r"C:\Users\wardk\github-references\affordance")
DOWNLOADS = Path(r"C:\Users\wardk\Downloads")


def repository_provenance(repo: Path | None):
    """Repositoryversie en -hash, plus checkpointhash, voor de rapportage."""
    import hashlib
    import subprocess

    info = {
        "repository": str(repo) if repo else None,
        "repository_commit": None,
        "repository_dirty": None,
        "repository_remote": None,
    }

    if repo and Path(repo).is_dir():
        try:
            info["repository_commit"] = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=20,
            ).stdout.strip() or None

            info["repository_remote"] = subprocess.run(
                ["git", "-C", str(repo), "remote", "get-url", "origin"],
                capture_output=True, text=True, timeout=20,
            ).stdout.strip() or None

            status = subprocess.run(
                ["git", "-C", str(repo), "status", "--porcelain"],
                capture_output=True, text=True, timeout=20,
            ).stdout.strip()

            info["repository_dirty"] = bool(status)
        except (OSError, subprocess.SubprocessError):
            pass

    return info


def file_sha256(path: Path | None, chunk=1024 * 1024):
    import hashlib

    if not path:
        return None

    path = Path(path)

    if not path.is_file():
        return None

    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)

    return digest.hexdigest()


def first_existing(paths):
    for value in paths:
        path = Path(value)
        if path.exists():
            return path.resolve()
    return Path(paths[0]).resolve() if paths else None


def resolve_existing(paths):
    for value in paths:
        path = Path(value)
        if path.exists():
            return path.resolve()
    return None


def method(
    name: str,
    repo_candidates: list[Path],
    worker: str,
    datasets: list[str],
    class_set: str,
    checkpoint_candidates: list[Path],
    python_candidates: list[Path] | None = None,
    evaluator_candidates: list[Path] | None = None,
    config_candidates: list[Path] | None = None,
    notes: list[str] | None = None,
):
    repo = first_existing(repo_candidates)

    return {
        "name": name,
        "active": True,
        "repo": str(repo) if repo else None,
        "worker": str(PROJECT / worker),
        "python_candidates": [str(p) for p in (python_candidates or [])],
        "datasets": datasets,
        "class_set": class_set,
        "checkpoint_candidates": [str(p) for p in checkpoint_candidates],
        "config_candidates": [str(p) for p in (config_candidates or [])],
        "evaluator_candidates": [str(p) for p in (evaluator_candidates or [])],
        "notes": notes or [],
    }


AFF_SEG = PROJECT / "aff-seg"
AFF_SEG_EVAL = PROJECT / "aff-seg-eval"
AGD = PROJECT / "AGD20K" / "AGD20K"
IIT = PROJECT / "IIT_Affordances_2017" / "IIT_Affordances_2017"
UMD = DOWNLOADS / "part-affordance-dataset-tools" / "part-affordance-dataset"

PROJECT_PYTHON = PROJECT / ".venv" / "Scripts" / "python.exe"
LOCATE_PYTHON = PROJECT / "LOCATE" / ".venv" / "Scripts" / "python.exe"

METHODS: dict[str, dict[str, Any]] = {}

# ------------------------------------------------------------
# AffKernel - native IIT-AFF IDs
# ------------------------------------------------------------

AFFKERNEL_REPO = REFERENCE_ROOT / "affkernel"

METHODS["affkernel"] = method(
    name="AffKernel",
    repo_candidates=[AFFKERNEL_REPO],
    worker="affkernel_worker.py",
    datasets=["iit_aff"],
    class_set="IIT-AFF",
    checkpoint_candidates=[
        DOWNLOADS / "affkernel" / "weights" /
        "affkernel_iit_r50vd_stride2_deepsup_seed42.pth",
        AFFKERNEL_REPO / "checkpoints" / "best.pth",
        AFFKERNEL_REPO / "weights" / "best.pth",
    ],
    # Geen bestaande compatibele venv vastgesteld.
    python_candidates=[PROJECT_PYTHON],
    config_candidates=[
        AFFKERNEL_REPO / "configs" / "rtdetr" /
        "rtdetr_r50vd_6x_iit_v3_stride2_deepsup.yml",
    ],
    evaluator_candidates=[
        AFFKERNEL_REPO / "tools" / "rescore_fbw_beta.py",
        AFFKERNEL_REPO / "tools" / "decompose_fbw_gap.py",
        AFFKERNEL_REPO / "tools" / "bench_latency_size.py",
    ],
    notes=[
        "The repository does not ship a runnable inference script: tools/infer.py is the closest entry point and its package initialiser does not import cleanly. It is loaded as a plain file instead; the model code is untouched.",
        "The transform pipeline pins an older torchvision API that current releases no longer expose, so the datapoint wrapper is bypassed for the inference call. The preprocessing values are the repository's own.",
        "The score threshold is the repository's own inference default (0.5); it is exposed as a flag so masks stay comparable across models.",
        "ADDED: per-class confidence is written to the JSON, because the repository's Fw-beta evaluator needs it and its inference script does not emit it.",
        "The repository prints Fw-beta at beta2 = 0.3 and 1.0; both are reported, nothing else.",
    ],
)

# ------------------------------------------------------------
# AffNet - UMD
# ------------------------------------------------------------

METHODS["affnet"] = method(
    name="AffNet",
    repo_candidates=[AFF_SEG],
    worker="aff_seg_worker.py",
    datasets=["umd_part_affordance"],
    class_set="UMD",
    checkpoint_candidates=[
        AFF_SEG / "weights" / "UMD_AffNet" / "UMD_AffNet" / "affnet_40.pth",
    ],
    python_candidates=[PROJECT_PYTHON],
    evaluator_candidates=[AFF_SEG_EVAL / "src" / "eval_toolkit.py"],
    notes=[
        "UMD class set only; the class ids are the repository's own.",
        "The repository's eval_toolkit.py is the metric reference: Mean IoU (task 2) and Mean Fwbeta (task 1).",
        "The repository publishes no model code for its own loader: the Mask R-CNN implementation it imports is in no commit or branch. It comes from the separate affnetDR project that the loader's header cites, and is placed where the official import expects it. Nothing was reimplemented.",
        "The released checkpoint stores its FPN and RPN tensors under the older affnetDR naming, which wraps those blocks in nn.Sequential: inner_blocks.0.weight where current torchvision expects inner_blocks.0.0.weight. Only those keys are rewritten, only where the identical tensor exists, and the load is strict so a real mismatch fails loudly.",
        "The repository's evaluation script needs annotations as images in a folder next to the predictions; the released UMD annotations are .mat files, so they must be converted before the official script can read them.",
        "No dataset-mode driver ships with the repository: its inference script handles one image at a time, so a loop over the split has to be supplied.",
    ],
)

# ------------------------------------------------------------
# LOCATE - separate Seen and Unseen checkpoints
# ------------------------------------------------------------

LOCATE_REPO = REFERENCE_ROOT / "LOCATE"
LOCATE_PROJECT_REPO = PROJECT / "LOCATE"

METHODS["locate"] = method(
    name="LOCATE",
    repo_candidates=[LOCATE_REPO, LOCATE_PROJECT_REPO],
    worker="locate_worker.py",
    datasets=["agd20k_seen", "agd20k_unseen"],
    class_set="AGD20K",
    checkpoint_candidates=[
        PROJECT / "LOCATE" / "weights" / "best_seen.pth",
        DOWNLOADS / "best_seen.pth",
    ],
    python_candidates=[LOCATE_PYTHON],
    evaluator_candidates=[
        LOCATE_REPO / "test.py",
        LOCATE_PROJECT_REPO / "test.py",
    ],
    notes=[
        "Seen and Unseen use separate checkpoints and separate runs; the split is read from the checkpoint, not assumed.",
        "The repository's dataset loader builds file paths in a way that only works on Linux, so on Windows it yields no usable samples. The worker probes it once and otherwise derives the class from the folder structure, so the official protocol still runs unchanged.",
        "The official code expects the affordance label as a tensor and raises on a plain integer, so the label is passed as one.",
        "Output paths are made absolute and their folders created, because the repository runs with its own directory as working directory and relative paths would land inside the repository.",
        "The repository's own cal_kld / cal_sim / cal_nss are used unchanged for the metrics; nothing is reimplemented.",
        "The repository ships no dataset driver for evaluation in one command: its test script is the protocol, and a loop over the split supplies the per-image inputs.",
    ],
)

# Explicit checkpoint mapping; never silently reuse Seen for Unseen.
METHODS["locate"]["checkpoints_by_dataset"] = {
    "agd20k_seen": [
        str(PROJECT / "LOCATE" / "weights" / "best_seen.pth"),
        str(DOWNLOADS / "best_seen.pth"),
    ],
    "agd20k_unseen": [
        str(DOWNLOADS / "best_unseen.pth"),
        str(PROJECT / "LOCATE" / "weights" / "best_unseen.pth"),
    ],
}

# ------------------------------------------------------------
# OOAL - no verified checkpoint or dedicated environment yet
# ------------------------------------------------------------

OOAL_REPO = REFERENCE_ROOT / "OOAL"

METHODS["ooal"] = method(
    name="OOAL",
    repo_candidates=[OOAL_REPO, PROJECT / "OOAL"],
    worker="ooal_worker.py",
    datasets=["agd20k_seen", "agd20k_unseen"],
    class_set="AGD20K",
    checkpoint_candidates=[
        OOAL_REPO / "checkpoints" / "best.pth",
        OOAL_REPO / "weights" / "best.pth",
        PROJECT / "OOAL" / "checkpoints" / "best.pth",
    ],
    python_candidates=[PROJECT_PYTHON],
    evaluator_candidates=[
        OOAL_REPO / "test.py",
        PROJECT / "OOAL" / "test.py",
    ],
    notes=[
        "The repository publishes no checkpoint of its own; the released weights come from the project page and are not interchangeable with LOCATE's.",
        "The repository's dataset loader has the same Linux-only path handling as LOCATE; the worker derives the class from the folder structure instead of trusting the returned paths.",
        "The warm-up count was read from a namespace that does not carry it, which raised before any inference happened; it is read from the parsed arguments instead.",
        "Output folders are created and made absolute for the same working-directory reason as LOCATE.",
        "The official cal_kl / cal_sim / cal_nss are used unchanged; nothing is reimplemented.",
        "The official test protocol needs an AGD20K root plus a divide (Seen or Unseen) and an output directory; that is the whole dataset mode.",
    ],
)

# ------------------------------------------------------------
# UAD - AGD20K Unseen
# ------------------------------------------------------------

UAD_REPO = REFERENCE_ROOT / "unsup-affordance"

METHODS["uad"] = method(
    name="UAD",
    repo_candidates=[UAD_REPO],
    worker="uad_worker.py",
    datasets=["agd20k_unseen"],
    class_set="AGD20K",
    checkpoint_candidates=[
        UAD_REPO / "checkpoints" / "eval_agd.pth",
        PROJECT / "eval_agd.pth",
    ],
    python_candidates=[PROJECT_PYTHON],
    # st_emb first: it is the checkpoint/config pair that runs with no API
    # key. eval_agd.yaml pairs with a checkpoint whose text encoder is OpenAI
    # text-embedding-3-large, which needs OPENAI_API_KEY and crashed with
    # KeyError: 'OPENAI_API_KEY' on every run. Both pairs are the authors'
    # own; only the order changed.
    config_candidates=[
        UAD_REPO / "configs" / "st_emb.yaml",
        UAD_REPO / "configs" / "eval_agd.yaml",
    ],
    evaluator_candidates=[
        UAD_REPO / "src" / "eval_agd.py",
    ],
    notes=[
        "Configured for AGD20K Unseen only, which is the split the repository evaluates.",
        "The repository ships two checkpoint and config pairs that must not be mixed: the pair with OpenAI text embeddings needs a paid API key and cannot run offline, the other pairs with a local sentence-transformer. The local pair is the default, so UAD runs with no key at all.",
        "The official evaluator builds its instruction as 'region to <action> the <object>' with 5 disambiguations, and reports NSS at threshold 0.1 plus the NSS-0.5 variant from its appendix.",
        "An optional dependency the repository imports at module level is only stubbed when it is genuinely absent; stubbing it unconditionally broke the import where it was installed.",
        "The repository ships no dataset-level evaluation script, so only single-image runs exist and no accuracy metric is reported for it.",
    ],
)

# Checkpoint <-> config <-> embedding, expliciet; nooit stilzwijgend mixen.
# OOAL ships one checkpoint per split, in Downloads/ooal-models/.
METHODS["ooal"]["checkpoints_by_dataset"] = {
    "agd20k_seen": [str(DOWNLOADS / "ooal-models" / "seen_best")],
    "agd20k_unseen": [str(DOWNLOADS / "ooal-models" / "unseen_best")],
}
METHODS["ooal"]["checkpoint_candidates"] = [
    str(DOWNLOADS / "ooal-models" / "unseen_best"),
    str(DOWNLOADS / "ooal-models" / "seen_best"),
]

# The default pair is st_emb.yaml + st_emb.pth: the two go together and need
# no API key. The candidate order must match, or inspect_all() picks the
# eval_agd checkpoint for the st_emb config and the language embedding is the
# wrong one.
METHODS["uad"]["checkpoint_candidates"] = [
    UAD_REPO / "checkpoints" / "st_emb.pth",
    UAD_REPO / "checkpoints" / "eval_agd.pth",
]

METHODS["uad"]["checkpoints_by_config"] = {
    "configs/eval_agd.yaml": [str(UAD_REPO / "checkpoints" / "eval_agd.pth")],
    "configs/st_emb.yaml": [str(UAD_REPO / "checkpoints" / "st_emb.pth")],
    "configs/oai_emb.yaml": [str(UAD_REPO / "checkpoints" / "oai_emb.pth")],
}

METHODS["affordx"] = method(
    name="Afford-X",
    worker="afford_x_worker.py",
    repo_candidates=[
        REFERENCE_ROOT / "Afford-X",
        Path(r"C:\Users\wardk\.cline\data\workspaces\chat\Afford-X"),
    ],
    checkpoint_candidates=[
        DOWNLOADS / "COCO-Tasks.pth",
        Path(r"C:\Users\wardk\.cline\data\workspaces\chat\Afford-X\weights\COCO-Tasks.pth"),
    ],
    python_candidates=[PROJECT_PYTHON],
    config_candidates=[
        REFERENCE_ROOT / "Afford-X" / "configs" / "tdod.json",
    ],
    evaluator_candidates=[
        REFERENCE_ROOT / "Afford-X" / "myeval_mask.py",
    ],
    datasets=["coco_tasks"],
    class_set="COCO-Tasks",
    notes=[
        "Afford-X is a task-conditioned reasoner, not a per-pixel affordance segmenter: it takes an image plus one of the 14 COCO-Tasks and predicts noun, verb and object.",
        "The released checkpoint is the mask variant, so the mask head has to be named explicitly; the repository does not infer it from the weights.",
        "The repository assumes a distributed process group exists; a single-image run has none, so a file-based store is supplied instead of touching the model code.",
        "The repository splits its forwarded flag string in a way that eats backslashes, so on Windows a dataset config path arrives mangled and is reported missing. The flags are split by the worker so paths stay intact.",
        "The score threshold defaults to a neutral 0.5 here instead of the repository's 0.7; setting 0.7 reproduces the repository's own behaviour.",
        "The repository's AP evaluation needs COCO annotation files, which the released COCO-Tasks image set does not include, so no dataset score is produced.",
    ],
)

# ------------------------------------------------------------
# Datasets
# ------------------------------------------------------------

DATASETS = {
    "iit_aff": {
        "name": "IIT-AFF",
        "class_set": "IIT-AFF",
    },
    "umd_part_affordance": {
        "name": "UMD Part-Affordance",
        "class_set": "UMD",
    },
    "agd20k_seen": {
        "name": "AGD20K Seen",
        "split": "Seen",
    },
    "agd20k_unseen": {
        "name": "AGD20K Unseen",
        "split": "Unseen",
    },
}

# Future extension only; not runnable or part of active benchmarks.
FUTURE_METHODS = {
    "afford_x": {
        "name": "Afford-X",
        "repo": str(REFERENCE_ROOT / "Afford-X-Project"),
        "worker": str(PROJECT / "afford_x_worker.py"),
        "notes": ["Reserved for a future integration."],
    }
}


def inspect_method(key: str, include_provenance: bool = True):
    if key not in METHODS:
        raise KeyError(f"Unknown active method: {key}")

    config = METHODS[key]
    repo = Path(config["repo"]) if config["repo"] else None
    worker = Path(config["worker"])

    python = resolve_existing(config["python_candidates"])
    checkpoint = resolve_existing(config["checkpoint_candidates"])
    config_file = resolve_existing(config["config_candidates"])
    evaluator = resolve_existing(config["evaluator_candidates"])

    dataset_checkpoints = {}
    for dataset, candidates in config.get("checkpoints_by_dataset", {}).items():
        found = resolve_existing(candidates)
        dataset_checkpoints[dataset] = str(found) if found else None

    provenance = repository_provenance(repo) if include_provenance else {}
    if include_provenance:
        provenance["checkpoint_sha256"] = file_sha256(checkpoint)

    return {
        "key": key,
        "name": config["name"],
        "provenance": provenance,
        "active": config["active"],
        "repo_exists": bool(repo and repo.is_dir()),
        "repo": str(repo) if repo else None,
        "worker_exists": worker.is_file(),
        "worker": str(worker),
        "python_found": python is not None,
        "python": str(python) if python else None,
        "checkpoint_found": checkpoint is not None,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "config_found": config_file is not None,
        "config": str(config_file) if config_file else None,
        "evaluator_found": evaluator is not None,
        "evaluator": str(evaluator) if evaluator else None,
        "dataset_checkpoints": dataset_checkpoints,
        "datasets": config["datasets"],
        "class_set": config["class_set"],
        "notes": config["notes"],
    }


def inspect_all():
    return {key: inspect_method(key) for key in METHODS}


def print_report():
    report = inspect_all()

    print("\n========== ACTIVE MODEL REGISTRY ==========\n")

    for key, item in report.items():
        print(f"{item['name']} ({key})")
        print(f"  Repository : {'OK' if item['repo_exists'] else 'MISSING'}")
        print(f"  Worker     : {'OK' if item['worker_exists'] else 'MISSING'}")
        print(f"  Python     : {item['python'] or 'NOT CONFIGURED'}")
        print(f"  Checkpoint : {item['checkpoint'] or 'NOT FOUND'}")
        print(f"  Config     : {item['config'] or 'NOT CONFIGURED'}")
        print(f"  Evaluator  : {item['evaluator'] or 'NOT FOUND'}")

        if item["dataset_checkpoints"]:
            for dataset, checkpoint in item["dataset_checkpoints"].items():
                print(f"  {dataset:18}: {checkpoint or 'NOT FOUND'}")

        print(f"  Datasets   : {', '.join(item['datasets'])}")
        print(f"  Classes    : {item['class_set']}")
        print()

    print("========== FUTURE METHODS ==========")
    print("Afford-X: inactive; reserved for future integration.")

    return report


if __name__ == "__main__":
    print_report()
