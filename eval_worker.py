"""Draait in de eigen venv van aff-seg-eval.

Twee modes:
  1. een paar maskerbestanden (--pred, --ann): IoU en Fwbeta voor 1 afbeelding,
     gebruikt door models.evaluate() voor de per-beelddiagnostiek.
  2. een dataset (--pred-dir, --ann-dir): de officiële aff-seg-eval-methode
     src/eval_toolkit.py, ongewijzigd aangeroepen (task 1 = Fwbeta,
     task 2 = Masked IoU, achtergrond = klasse 0 telt niet mee). Dit is de
     officiële benchmarkmetric; mode 1 is alleen diagnostiek.
"""
import argparse
import json
import os
import sys
import traceback


def run_dataset(a):
    """Officiële dataset-evaluatie: src/eval_toolkit.py draaien zoals bedoeld.

    De toolkit wordt als subprocess gestart met dezelfde interpreter (de
    venv van aff-seg-eval), zodat zijn eigen argumentparser, zijn eigen
    datastructuur en zijn eigen print/CSV-uitvoer de bron van waarheid zijn.
    """
    import re
    import shutil
    import subprocess
    import tempfile

    repo = os.path.abspath(a.repo)
    toolkit = os.path.join(repo, "src", "eval_toolkit.py")

    if not os.path.isfile(toolkit):
        raise FileNotFoundError(f"eval_toolkit.py niet gevonden: {toolkit}")

    out_json = os.path.abspath(a.out_json)
    results = {}

    # De toolkit importeert `utils.utils` en leest zijn configuratie via
    # relatieve paden, dus hij hoort vanuit de repo-root te draaien. Een
    # tweede run in dezelfde map zou daar een utils/-map van de repo
    # overschrijven; daarom krijgt elke run een eigen tijdelijke kopie van
    # src/ (ongeveer 100 kB). De repository zelf wordt niet aangeraakt.
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = os.path.join(tmp, "aff-seg-eval")
        shutil.copytree(os.path.join(repo, "src"),
                        os.path.join(run_dir, "src"))
        return _run_toolkit_tasks(
            a, os.path.join(run_dir, "src", "eval_toolkit.py"),
            run_dir, out_json, results, re, subprocess,
        )


def _run_toolkit_tasks(a, toolkit, run_dir, out_json, results, re, subprocess):
    for task, name in ((2, "masked_iou"), (1, "fwbeta")):
        proc = subprocess.run(
            [
                sys.executable,
                toolkit,
                "--pred_dir", os.path.abspath(a.pred_dir),
                "--ann_dir", os.path.abspath(a.ann_dir),
                "--task", str(task),
                "--num_classes", str(int(a.num_classes)),
            ],
            cwd=run_dir,
            capture_output=True,
            text=True,
            timeout=6 * 3600,
        )

        if proc.returncode != 0:
            raise RuntimeError(
                f"eval_toolkit task {task} faalde:\n"
                + "\n".join((proc.stderr or proc.stdout).splitlines()[-15:])
            )

        lines = [line for line in proc.stdout.splitlines()
                 if "Mean" in line or "Class" in line]

        results[name] = {
            "task": task,
            "stdout": lines,
        }

        # Per-class numbers, exactly as the toolkit prints them: one line
        # "Class IoU total: 88.10 71.03 ... | Mean IoU: 74.55". The order is
        # the toolkit's own class order, which is what the radar axes use.
        per_class = {}

        for label, key in (
            ("IoU", "iou"), ("P", "precision"), ("R", "recall"),
            ("Fwbeta", "fwbeta"),
        ):
            match = re.search(
                rf"Class {label} total: ([0-9.\- ]+)", proc.stdout
            )

            if match:
                values = [
                    float(token) / 100.0
                    for token in match.group(1).split()
                    if token not in ("-", "")
                ]
                per_class[key] = values

        results[name]["per_class"] = per_class

        if name == "masked_iou":
            match = re.search(r"Mean IoU: ([0-9.]+)", proc.stdout)
            results[name]["mean_iou"] = float(match.group(1)) / 100.0 if match else None
            match = re.search(r"Mean P: ([0-9.]+)", proc.stdout)
            results[name]["mean_precision"] = float(match.group(1)) / 100.0 if match else None
            match = re.search(r"Mean R: ([0-9.]+)", proc.stdout)
            results[name]["mean_recall"] = float(match.group(1)) / 100.0 if match else None
        else:
            match = re.search(r"Mean Fwbeta: ([0-9.]+)", proc.stdout)
            results[name]["mean_fwbeta"] = float(match.group(1)) / 100.0 if match else None

    results["metric_family"] = "official"
    results["source"] = "aff-seg-eval src/eval_toolkit.py"

    with open(out_json, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print(json.dumps(results, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--pred", default=None)
    ap.add_argument("--ann", default=None)
    ap.add_argument("--pred-dir", default=None)
    ap.add_argument("--ann-dir", default=None)
    ap.add_argument("--num-classes", type=int, required=True)
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()

    if a.pred_dir or a.ann_dir:
        return run_dataset(a)

    if not (a.pred and a.ann):
        ap.error("geef --pred/--ann of --pred-dir/--ann-dir")

    pred_path, ann_path = os.path.abspath(a.pred), os.path.abspath(a.ann)
    out_json = os.path.abspath(a.out_json)

    # scriptmap uit het zoekpad halen, repo/src erin zetten (daar staat utils/)
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path = [p for p in sys.path if os.path.abspath(p or ".") != here]
    sys.path.insert(0, os.path.join(os.path.abspath(a.repo), "src"))

    import cv2
    import numpy as np
    from utils.utils import weighted_f_beta_score

    pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
    ann = cv2.imread(ann_path, cv2.IMREAD_GRAYSCALE)
    if pred.shape != ann.shape:
        pred = cv2.resize(pred, (ann.shape[1], ann.shape[0]), interpolation=cv2.INTER_NEAREST)

    classes = {}
    for c in range(1, a.num_classes):
        p = pred == c
        g = ann == c
        tp = int(np.sum(p & g))
        fp = int(np.sum(p & ~g))
        fn = int(np.sum(~p & g))

        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else None
        prec = tp / (tp + fp) if (tp + fp) > 0 else None
        rec = tp / (tp + fn) if (tp + fn) > 0 else None

        fw = None
        if g.any():  # zoals de toolkit: alleen klassen die in de annotatie voorkomen
            out = weighted_f_beta_score(g.astype(float), p.astype(float))
            fw = float(out[-1])  # laatste waarde = Q = Fwbeta

        classes[str(c)] = {"iou": iou, "precision": prec, "recall": rec, "fwbeta": fw,
                           "tp": tp, "fp": fp, "fn": fn}

    ious = [v["iou"] for v in classes.values() if v["iou"] is not None]
    fws = [v["fwbeta"] for v in classes.values() if v["fwbeta"] is not None]

    with open(out_json, "w") as f:
        json.dump({
            "classes": classes,
            "mean_iou": float(np.mean(ious)) if ious else None,
            "mean_fwbeta": float(np.mean(fws)) if fws else None,
        }, f)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)