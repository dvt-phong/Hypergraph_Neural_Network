# M5_base against the baselines, on the same test enrollments, from the saved predictions (no model is run):
#   python src/hgsdp_v2/compare_baselines.py
#   python src/hgsdp_v2/compare_baselines.py --models KNN DT LR --main M5_base
#   python src/hgsdp_v2/compare_baselines.py --main M5_base_causal --tag causal --datasets xuetangx     (task 9)
#   python src/hgsdp_v2/compare_baselines.py --models GRU XGBoost --main M5_base --tag learner --datasets xuetangx #       --out outputs/hgsdp_v2/learner_split --baseline-dir outputs/baselines_learner                       (task 8)
# Inputs:
#   M5_base   outputs/hgsdp_v2/predictions/<dataset>/M5_base_seed<s>.npz (node, y_true, prob; node = row of X)
#   baseline  XuetangX outputs/baselines/<M>/seed<s>_test.csv, OULAD outputs/oulad/baselines/<M>/seed<s>_test.csv
#             (split, enroll_id, label, prob), written by baseline/ML/*.py, baseline/DL/sequence.py and the run
#             scripts of CFIN / MST-GCN
# Each baseline file is aligned with M5_base through enroll_id (row of X → enroll_id of x59 / x55 of the seed);
# the run stops if the enrollments or the labels differ. Metrics are computed again for every model in the same way
# (AUC, AUPR, P / R / F1 of the dropout class at 0.5, within-course AUC).
# Output (outputs/hgsdp_v2/tables):
#   baselines[_<tag>].csv               STT, model, dataset, seeds, mean ± std (n − 1) over the seeds
#   baselines[_<tag>]_significance.csv  main vs each baseline: DeLong per seed + paired t-test over the 5 seeds
# Missing baselines are listed and left out (CA-TFHN: outputs/baselines/CA-TFHN from baseline/CA-TFHN/run_catfhn.sh;
# XGBoost_C4: baseline/ML/XGBoost.py --context c4).

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

import settings
from metrics import all_metrics
from summarize import course_index, mean_std, predictions, write

ROOT = Path(__file__).resolve().parents[2]
BASELINES = ("KNN", "DT", "AdaBoost", "SVM", "LR", "GBDT", "XGBoost",
             "LSTM", "GRU", "CNN", "CNN-RNN", "CFIN", "MST-GCN", "CA-TFHN", "XGBoost_C4")
BASELINE_DIR = {"xuetangx": ROOT / "outputs" / "baselines", "oulad": ROOT / "outputs" / "oulad" / "baselines"}
METRICS = ("auc", "aupr", "precision", "recall", "f1", "within_course_auc")
ENROLL = {}


def enroll_ids(dataset, seed):
    if (dataset, seed) not in ENROLL:
        info = settings.DATASETS[dataset]
        with np.load(info["dir"] / info["file"].format(seed=seed)) as bundle:
            ENROLL[dataset, seed] = bundle["enroll_id"].copy()
    return ENROLL[dataset, seed]


# Test predictions of a baseline in the node order of the main model, or None when the file does not exist.
def baseline_predictions(dataset, model, seed, node, labels):
    path = BASELINE_DIR[dataset] / model / f"seed{seed}_test.csv"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    prob = {int(r["enroll_id"]): float(r["prob"]) for r in rows}
    label = {int(r["enroll_id"]): int(float(r["label"])) for r in rows}
    wanted = enroll_ids(dataset, seed)[node]
    if len(prob) != len(rows) or set(prob) != set(wanted.tolist()):
        raise SystemExit(f"{path}: {len(rows):,} rows, not the {len(wanted):,} test enrollments of the main model")
    ordered_labels = np.array([label[e] for e in wanted])
    if not np.array_equal(ordered_labels, labels.astype(int)):
        raise SystemExit(f"{path}: labels differ from the main model")
    ordered = np.array([prob[e] for e in wanted], dtype=float)
    if np.isnan(ordered).any():
        raise SystemExit(f"{path}: NaN prob")
    return ordered


def collect(out, dataset, main, models):
    """{model: {"seeds": [...], "auc": [...], ...}, "_pairs": {model: [(labels, p_main, p_model)]}}"""
    found = {m: {"seeds": []} for m in [main] + models}
    pairs = {m: [] for m in models}
    for seed in settings.SEEDS:
        prediction = predictions(out, dataset, main, seed)
        if prediction is None:
            print(f"{dataset}: no {main} seed {seed}, skipped")
            continue
        node, labels, prob_main = prediction
        courses = course_index(dataset, seed)[node]
        for model, prob in [(main, prob_main)] + [(m, baseline_predictions(dataset, m, seed, node, labels)) for m in models]:
            if prob is None:
                continue
            found[model]["seeds"].append(seed)
            for name, value in all_metrics(labels, prob, courses).items():
                found[model].setdefault(name, []).append(value)
            if model != main:
                pairs[model].append((labels, prob_main, prob))
    return found, pairs


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="M5_base vs the baselines on the same test enrollments.")
    parser.add_argument("--out", default=str(settings.OUTPUTS))
    parser.add_argument("--main", default="M5_base")
    parser.add_argument("--models", nargs="+", default=list(BASELINES))
    parser.add_argument("--datasets", nargs="+", default=list(settings.DATASETS), choices=list(settings.DATASETS))
    parser.add_argument("--tag", default="", help="suffix of the output files (empty: baselines.csv)")
    parser.add_argument("--baseline-dir", help="folder with <model>/seed<s>_test.csv for every dataset given "
                                               "(default: outputs/baselines, OULAD outputs/oulad/baselines)")
    arguments = parser.parse_args()
    out = Path(arguments.out)
    if arguments.baseline_dir:
        for name in arguments.datasets:
            BASELINE_DIR[name] = Path(arguments.baseline_dir)
    suffix = f"_{arguments.tag}" if arguments.tag else ""

    table, significance = [], []
    for dataset in arguments.datasets:
        found, pairs = collect(out, dataset, arguments.main, arguments.models)
        for number, model in enumerate(list(arguments.models) + [arguments.main], start=1):
            result = found[model]
            row = {"STT": number, "model": model, "dataset": dataset, "seeds": len(result["seeds"])}
            for name in METRICS:
                row[name] = mean_std(result.get(name, []))
            table.append(row)
            if not result["seeds"]:
                print(f"{dataset}: no predictions of {model} in {BASELINE_DIR[dataset] / model}")
        from scipy import stats

        from stats import delong  # src/hgsdp_one_group/stats.py
        for model in arguments.models:
            if len(pairs[model]) != len(settings.SEEDS):
                continue
            auc_a, auc_b = [], []
            for seed, (labels, p_main, p_model) in zip(settings.SEEDS, pairs[model]):
                a, b, z, p = delong(labels, p_main, p_model)
                auc_a.append(a)
                auc_b.append(b)
                significance.append({"dataset": dataset, "model_a": arguments.main, "model_b": model, "seed": seed,
                                     "auc_a": f"{a:.4f}", "auc_b": f"{b:.4f}", "delta_auc": f"{a - b:+.4f}",
                                     "z": f"{z:.3f}", "p": f"{p:.2e}", "test": "DeLong"})
            t, p = stats.ttest_rel(auc_a, auc_b)
            delta = np.asarray(auc_a) - np.asarray(auc_b)
            significance.append({"dataset": dataset, "model_a": arguments.main, "model_b": model, "seed": "all",
                                 "auc_a": f"{np.mean(auc_a):.4f}", "auc_b": f"{np.mean(auc_b):.4f}",
                                 "delta_auc": f"{delta.mean():+.4f} ± {delta.std(ddof=1):.4f}",
                                 "z": f"t={t:.3f}", "p": f"{p:.2e}", "test": "paired t-test (5 seeds)"})

    columns = ["STT", "model", "dataset", "seeds", *METRICS]
    write(out / "tables" / f"baselines{suffix}.csv", table, columns)
    write(out / "tables" / f"baselines{suffix}_significance.csv", significance,
          ["dataset", "model_a", "model_b", "seed", "auc_a", "auc_b", "delta_auc", "z", "p", "test"])
    for dataset in arguments.datasets:
        print(f"\n{dataset}: STT | model | seeds | AUC | Precision | Recall | F1")
        for row in table:
            if row["dataset"] == dataset:
                print(" | ".join(str(row[c]) for c in ("STT", "model", "seeds", "auc", "precision", "recall", "f1")))
