# Significance of the AUC differences, from the saved test predictions (no model is run):
#   - DeLong test (fast version, Sun & Xu 2014) per seed, on the same test nodes, two-sided;
#   - paired t-test over the 5 seed AUCs, two-sided.
# The per-seed p-values are reported one by one, never pooled (the seeds' test sets overlap).
#   python src/hgsdp_one_group/stats.py                                   (full vs wo_hgnn, full vs wo_mlp)
#   python src/hgsdp_one_group/stats.py --pairs full:wo_hgnn full:full_hgnn1
# Output: <out>/tables/table3_significance.csv

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

import config


# Test predictions of one run, sorted by node id.
def read_predictions(out, dataset, config_name, seed):
    with np.load(out / "predictions" / dataset / f"{config_name}_seed{seed}.npz") as bundle:
        order = np.argsort(bundle["node"])
        return bundle["node"][order], bundle["y_true"][order], bundle["prob"][order]


# AUCs of two models on the same nodes and the DeLong z and p of AUC_a − AUC_b.
# DeLong, DeLong & Clarke-Pearson (1988); midrank computation of Sun & Xu (2014).
def delong(labels, prob_a, prob_b):
    positive = labels == 1
    m, n = int(positive.sum()), int((~positive).sum())
    aucs = []
    v10 = []    # structural components of the positives
    v01 = []    # structural components of the negatives
    for prob in (prob_a, prob_b):
        rank_all = stats.rankdata(prob)                                  # midranks among all nodes
        rank_positive = stats.rankdata(prob[positive])                   # midranks among positives
        rank_negative = stats.rankdata(prob[~positive])                  # midranks among negatives
        aucs.append((rank_all[positive].sum() - m * (m + 1) / 2) / (m * n))
        v10.append((rank_all[positive] - rank_positive) / n)             # share of negatives below
        v01.append(1.0 - (rank_all[~positive] - rank_negative) / m)      # share of positives above
    covariance = np.cov(np.vstack(v10)) / m + np.cov(np.vstack(v01)) / n
    variance = covariance[0, 0] + covariance[1, 1] - 2 * covariance[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(variance)
    return float(aucs[0]), float(aucs[1]), float(z), float(2 * stats.norm.sf(abs(z)))


def compare(out, dataset, model_a, model_b):
    rows = []
    auc_a = []
    auc_b = []
    for seed in config.SEEDS:
        node_a, labels_a, prob_a = read_predictions(out, dataset, model_a, seed)
        node_b, labels_b, prob_b = read_predictions(out, dataset, model_b, seed)
        if not (np.array_equal(node_a, node_b) and np.array_equal(labels_a, labels_b)):
            raise SystemExit(f"{dataset} seed {seed}: {model_a} and {model_b} have different test nodes")
        a, b, z, p = delong(labels_a, prob_a, prob_b)
        auc_a.append(a)
        auc_b.append(b)
        rows.append({"dataset": dataset, "model_a": model_a, "model_b": model_b, "seed": seed,
                     "auc_a": f"{a:.4f}", "auc_b": f"{b:.4f}", "delta_auc": f"{a - b:+.4f}",
                     "z": f"{z:.3f}", "p": f"{p:.2e}", "test": "DeLong"})
    t, p = stats.ttest_rel(auc_a, auc_b)
    delta = np.asarray(auc_a) - np.asarray(auc_b)
    rows.append({"dataset": dataset, "model_a": model_a, "model_b": model_b, "seed": "all",
                 "auc_a": f"{np.mean(auc_a):.4f}", "auc_b": f"{np.mean(auc_b):.4f}",
                 "delta_auc": f"{delta.mean():+.4f} ± {delta.std(ddof=1):.4f}",
                 "z": f"t={t:.3f}", "p": f"{p:.2e}", "test": "paired t-test (5 seeds)"})
    return rows


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="DeLong and paired t-tests on the saved test predictions.")
    parser.add_argument("--pairs", nargs="+", default=["full:wo_hgnn", "full:wo_mlp"],
                        help="model_a:model_b, config names")
    parser.add_argument("--datasets", nargs="+", default=list(config.DATASETS))
    parser.add_argument("--group", choices=config.GROUPS, default="course")
    parser.add_argument("--out", help="default: the output folder of the group")
    arguments = parser.parse_args()
    out = Path(arguments.out) if arguments.out else config.output_dir(arguments.group)

    rows = []
    for dataset in arguments.datasets:
        for pair in arguments.pairs:
            model_a, model_b = pair.split(":")
            rows += compare(out, dataset, model_a, model_b)
    path = out / "tables" / "table3_significance.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ("dataset", "model_a", "model_b", "seed", "auc_a", "auc_b", "delta_auc", "z", "p", "test")
    with open(path, "w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(", ".join(str(row[name]) for name in columns))
    print(f"Wrote {path}")
