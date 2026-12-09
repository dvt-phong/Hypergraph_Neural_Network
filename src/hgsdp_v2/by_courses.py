# AUC by the number of courses of the learner (task 10 of 2026-12-09), from the saved test predictions (no model is
# run). Groups: the learner of the enrollment has 1, 2–3 or ≥ 4 enrollments in the dataset (all splits, as the
# learner context of M5_base sees them). Explains where the learner context helps: XuetangX 94.5% of the enrollments
# belong to learners with ≥ 2 courses, OULAD 22.5%.
#   python src/hgsdp_v2/by_courses.py
#   python src/hgsdp_v2/by_courses.py --models M5_base M0 GRU --reference M0 --datasets xuetangx
# Models: v2 models (outputs/hgsdp_v2/predictions) or baselines (names of compare_baselines.BASELINES).
# Output: outputs/hgsdp_v2/tables/by_courses.csv, one row per (dataset, group, model): n, dropout rate,
# AUC and within-course AUC mean ± std over the seeds, and Δ AUC against the reference model with the paired t-test
# over the 5 seeds (the group is the same set of test enrollments for both models).

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import settings
from compare_baselines import BASELINES, baseline_predictions
from metrics import within_course_auc
from summarize import course_index, mean_std, predictions, write

GROUPS = (("1", 1, 1), ("2-3", 2, 3), (">=4", 4, 10 ** 9))
DEFAULT_MODELS = ("M5_base", "M0", "M5_base_causal", "M5_base_noP", "GRU", "XGBoost")


def courses_of_learner(dataset, seed):
    info = settings.DATASETS[dataset]
    with np.load(info["dir"] / info["file"].format(seed=seed)) as bundle:
        user = np.unique(bundle["user_id"], return_inverse=True)[1]
    return np.bincount(user)[user]                                       # per row of X


# {model: {seed: prob}} on the test nodes of the reference model, and the nodes and labels of every seed
def collect(out, dataset, models, reference):
    nodes, probs = {}, {m: {} for m in models}
    for seed in settings.SEEDS:
        found = predictions(out, dataset, reference, seed)
        if found is None:
            continue
        node, labels, _ = found
        nodes[seed] = (node, labels)
        for model in models:
            if model in BASELINES:
                prob = baseline_predictions(dataset, model, seed, node, labels)
            else:
                other = predictions(out, dataset, model, seed)
                prob = None
                if other is not None:
                    if not (np.array_equal(other[0], node) and np.array_equal(other[1], labels)):
                        raise SystemExit(f"{dataset} seed {seed}: {model} and {reference} have different test nodes")
                    prob = other[2]
            if prob is not None:
                probs[model][seed] = prob
    return nodes, probs


def rows_of(out, dataset, models, reference):
    from scipy import stats

    nodes, probs = collect(out, dataset, models, reference)
    rows = []
    for name, low, high in GROUPS:
        for model in models:
            aucs, within, deltas, sizes, rates = [], [], [], [], []
            for seed, (node, labels) in nodes.items():
                if seed not in probs[model]:
                    continue
                count = courses_of_learner(dataset, seed)[node]
                inside = (count >= low) & (count <= high)
                y = labels[inside]
                if inside.sum() == 0 or y.min() == y.max():
                    continue
                p = probs[model][seed][inside]
                aucs.append(roc_auc_score(y, p))
                within.append(within_course_auc(y, p, course_index(dataset, seed)[node][inside]))
                sizes.append(int(inside.sum()))
                rates.append(float(y.mean()))
                if seed in probs[reference]:
                    deltas.append(aucs[-1] - roc_auc_score(y, probs[reference][seed][inside]))
            if not aucs:
                continue
            row = {"dataset": dataset, "group": name, "model": model, "seeds": len(aucs),
                   "n_test": f"{np.mean(sizes):.0f}", "dropout_rate": f"{np.mean(rates):.4f}",
                   "auc": mean_std(aucs), "within_course_auc": mean_std(within),
                   "reference": reference, "delta_auc": "", "p_ttest": ""}
            if model != reference and len(deltas) == len(settings.SEEDS):
                row["delta_auc"] = f"{np.mean(deltas):+.4f} ± {np.std(deltas, ddof=1):.4f}"
                row["p_ttest"] = f"{stats.ttest_1samp(deltas, 0.0).pvalue:.2e}"
            rows.append(row)
    return rows


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="AUC by the number of courses of the learner.")
    parser.add_argument("--out", default=str(settings.OUTPUTS))
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--reference", default="M0", help="Δ AUC = model − reference, inside every group")
    parser.add_argument("--datasets", nargs="+", default=list(settings.DATASETS), choices=list(settings.DATASETS))
    arguments = parser.parse_args()
    out = Path(arguments.out)
    models = list(dict.fromkeys(list(arguments.models) + [arguments.reference]))
    rows = []
    for dataset in arguments.datasets:
        rows += rows_of(out, dataset, models, arguments.reference)
    columns = ("dataset", "group", "model", "seeds", "n_test", "dropout_rate", "auc", "within_course_auc",
               "reference", "delta_auc", "p_ttest")
    write(out / "tables" / "by_courses.csv", rows, columns)
    for row in rows:
        print(" | ".join(str(row[c]) for c in columns))
