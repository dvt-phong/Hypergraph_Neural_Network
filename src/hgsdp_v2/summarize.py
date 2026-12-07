# Tables of the v2 experiments, from the saved test predictions (no model is run). Every metric is computed
# again from predictions/<dataset>/<file>_seed<s>.npz, so M0 (run by src/hgsdp_one_group/train.py, files "full")
# gets AUPR, within-course AUC and n_unique_prob as the other models.
#   python src/hgsdp_v2/summarize.py
#   python src/hgsdp_v2/summarize.py --out /tmp/hgsdp_v2_smoke         (smoke test: the seeds that exist)
# Output:
#   <out>/tables/main.csv          model × dataset: mean ± std (n − 1) over the seeds found
#   <out>/tables/significance.csv  DeLong per seed + paired t-test over the 5 seeds, pairs with all 5 seeds

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

import settings
from metrics import all_metrics

MODELS = ("M0", "M1", "C1", "C2", "M5_base")
PAIRS = ("M1:M0", "M5_base:M0", "M0:C1", "M0:C2", "M5_base:C1", "M5_base:C2")
METRICS = ("auc", "aupr", "precision", "recall", "f1", "within_course_auc", "n_unique_prob")


def course_index(dataset, seed):
    info = settings.DATASETS[dataset]
    with np.load(info["dir"] / info["file"].format(seed=seed)) as bundle:
        return np.unique(bundle["course_id"], return_inverse=True)[1]


# Test predictions of one run sorted by node, or None when it has not run.
def predictions(out, dataset, model, seed):
    path = out / "predictions" / dataset / f"{settings.file_name(model)}_seed{seed}.npz"
    if not path.exists():
        return None
    with np.load(path) as bundle:
        order = np.argsort(bundle["node"])
        return bundle["node"][order], bundle["y_true"][order], bundle["prob"][order]


def run_json(out, dataset, model, seed):
    path = out / "runs" / dataset / f"{settings.file_name(model)}_seed{seed}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def mean_std(values):
    values = np.asarray(values, dtype=float)
    if len(values) == 1:
        return f"{values[0]:.4f}"
    return f"{values.mean():.4f} ± {values.std(ddof=1):.4f}"


def main_rows(out):
    rows = []
    for dataset in settings.DATASETS:
        for model in MODELS:
            per_seed, val_auc, minutes, commits, seeds = [], [], [], set(), []
            for seed in settings.SEEDS:
                found = predictions(out, dataset, model, seed)
                if found is None:
                    continue
                node, labels, prob = found
                per_seed.append(all_metrics(labels, prob, course_index(dataset, seed)[node]))
                result = run_json(out, dataset, model, seed)
                val_auc.append(result.get("val_auc", np.nan))
                minutes.append(result.get("minutes", np.nan))
                commits.add(result.get("git_commit", "?"))
                seeds.append(seed)
            if not per_seed:
                continue
            row = {"dataset": dataset, "model": model, "seeds": len(seeds)}
            for name in METRICS:
                values = [m[name] for m in per_seed]
                if name == "n_unique_prob":
                    row[name] = str(values[0]) if len(set(values)) == 1 else \
                        f"{np.mean(values):.1f} ± {np.std(values, ddof=1):.1f}"
                else:
                    row[name] = mean_std(values)
            row.update({"val_auc": mean_std(val_auc), "minutes": f"{np.nanmean(minutes):.1f}",
                        "git_commit": " ".join(sorted(commits))})
            rows.append(row)
    return rows


def significance_rows(out):
    from scipy import stats

    from stats import delong  # src/hgsdp_one_group/stats.py, unchanged (scipy only needed here)

    rows = []
    for dataset in settings.DATASETS:
        for pair in PAIRS:
            model_a, model_b = pair.split(":")
            found = [(predictions(out, dataset, model_a, s), predictions(out, dataset, model_b, s)) for s in settings.SEEDS]
            if any(a is None or b is None for a, b in found):
                continue                                                 # not all 5 seeds of both models yet
            auc_a, auc_b = [], []
            for seed, ((node_a, labels_a, prob_a), (node_b, labels_b, prob_b)) in zip(settings.SEEDS, found):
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


def write(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Tables of the v2 experiments from the saved predictions.")
    parser.add_argument("--out", default=str(settings.OUTPUTS))
    out = Path(parser.parse_args().out)

    rows = main_rows(out)
    columns = ("dataset", "model", "seeds") + METRICS + ("val_auc", "minutes", "git_commit")
    write(out / "tables" / "main.csv", rows, columns)
    for row in rows:
        print(" | ".join(str(row[c]) for c in columns))
    significance = significance_rows(out)
    write(out / "tables" / "significance.csv", significance,
          ("dataset", "model_a", "model_b", "seed", "auc_a", "auc_b", "delta_auc", "z", "p", "test"))
    for row in significance:
        if row["seed"] == "all":
            print(f"{row['dataset']} {row['model_a']} vs {row['model_b']}: Δ {row['delta_auc']}, {row['z']}, p {row['p']}")
