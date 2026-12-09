# Tables of the v2 experiments, from the saved test predictions (no model is run). Every metric is computed
# again from predictions/<dataset>/<file>_seed<s>.npz, so M0 (run by src/hgsdp_one_group/train.py, files "full")
# gets AUPR, within-course AUC and n_unique_prob as the other models. A model with some seeds only is shown with
# the seeds found (column seeds); significance needs all 5 seeds of both models.
#   python src/hgsdp_v2/summarize.py
#   python src/hgsdp_v2/summarize.py --out /tmp/hgsdp_v2_smoke         (smoke test: the seeds that exist)
# Output (<out>/tables):
#   main.csv          model × dataset: mean ± std (n − 1) over the seeds
#   significance.csv  DeLong per seed + paired t-test over the 5 seeds (pairs of section 5 of the plan;
#                     "best" = the model among M0–M5 with the highest mean validation AUC)
#   sensitivity.csv   batches 3 and 7: one row per (model, hyperparameter, value)
#   ablation.csv      batch 6: each ablation of M5_base against M5_base (significance in significance.csv)
#   robustness.csv    batch 4: learner split vs enrollment split, causal vs full learner context

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

import settings
from metrics import all_metrics

MAIN_MODELS = ("M0", "M1", "M2", "M3", "M4", "M5_base", "M5", "C1", "C2", "C3",
               "C4", "C4_nox", "M5_relu", "M5_base_causal", "C3_causal") + tuple(settings.ABLATION) +               ("M5_base_rwC", "M5_base_rwU", "M5_base_long", "C4_long", "C4_std_long")             # batch 8
CANDIDATES = ("M0", "M1", "M2", "M3", "M4", "M5_base", "M5")             # for "best"
PAIRS = ("M1:M0", "M2:M1", "M3:M1", "M4:M2", "M5_base:M0", "M5_base:C3", "M5:M5_base", "M5:M0", "M5:C3",
         "best:C1", "best:C2",
         # batch 5
         "C4:M5_base", "C4_nox:C3", "C4:C4_nox", "M5_relu:M5_base",
         "M5_base_causal:M0", "M5_base_causal:C3_causal", "M5_base_causal:M5_base", "C3_causal:C3") +         tuple(f"M5_base:{m}" for m in settings.ABLATION) +         ("M5_base:M5_base_rwC", "M5_base:M5_base_rwU", "C4_long:M5_base_long", "M5_base_long:M5_base",
         "C4_std_long:C4_long")                                                                      # batch 8
# How to read a pair (column note of significance.csv).
NOTES = {
    "C4:M5_base": "same function class; report the mean difference against the seed std, not p",
    "C4_nox:C3": "same inputs, different head (hidden layers and dropout position)",
    "C4:C4_nox": "contribution of the block x̃ (course means of the other courses)",
    "M5_relu:M5_base": "nonlinear vs linear encoder",
    "M5_base_causal:M0": "causal context vs no learner context",
    "M5_base_causal:C3_causal": "causal vs causal: hypergraph vs hand-built features with the same information",
    "M5_base_causal:M5_base": "cost of leaving future courses out",
    "C3_causal:C3": "cost of leaving future courses out (baseline)",
    **{f"M5_base:{m}": f"ablation {text}" for m, text in settings.ABLATION.items()},
    "M5_base:M5_base_rwC": "real vs rewired courses: > 0 means the course structure carries information",
    "M5_base:M5_base_rwU": "real vs rewired learners: > 0 means the learner structure carries information",
    "C4_long:M5_base_long": "same function class, both run to convergence (5000 epochs)",
    "M5_base_long:M5_base": "did M5_base stop too early at 1000 epochs",
    "C4_std_long:C4_long": "task 11: std_e worth M7 only if Δ ≥ +0.002 and significant",
}
METRICS = ("auc", "aupr", "precision", "recall", "f1", "within_course_auc", "n_unique_prob")
COURSE_INDEX = {}


def course_index(dataset, seed):
    if (dataset, seed) not in COURSE_INDEX:
        info = settings.DATASETS[dataset]
        with np.load(info["dir"] / info["file"].format(seed=seed)) as bundle:
            COURSE_INDEX[dataset, seed] = np.unique(bundle["course_id"], return_inverse=True)[1]
    return COURSE_INDEX[dataset, seed]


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
    if len(values) == 0 or np.all(np.isnan(values)):
        return ""
    if len(values) == 1:
        return f"{values[0]:.4f}"
    return f"{np.nanmean(values):.4f} ± {np.nanstd(values, ddof=1):.4f}"


# Metrics of every seed found: {"seeds": [...], metric: [values], "val_auc": [...], ...}, or None.
def seed_metrics(out, dataset, model):
    found = {"seeds": [], "val_auc": [], "minutes": [], "commits": set(), "b_std_k": []}
    for seed in settings.SEEDS:
        prediction = predictions(out, dataset, model, seed)
        if prediction is None:
            continue
        node, labels, prob = prediction
        for name, value in all_metrics(labels, prob, course_index(dataset, seed)[node]).items():
            found.setdefault(name, []).append(value)
        result = run_json(out, dataset, model, seed)
        found["seeds"].append(seed)
        found["val_auc"].append(result.get("val_auc", np.nan))
        found["minutes"].append(result.get("minutes", np.nan))
        found["b_std_k"].append(result.get("test_b_std_k", np.nan))
        found["commits"].add(result.get("git_commit", "?"))
    return found if found["seeds"] else None


def main_rows(out, models):
    rows = []
    for dataset in settings.DATASETS:
        for model in models:
            found = seed_metrics(out, dataset, model)
            if found is None:
                continue
            row = {"dataset": dataset, "model": model, "seeds": len(found["seeds"])}
            for name in METRICS:
                values = found[name]
                if name == "n_unique_prob":
                    row[name] = str(values[0]) if len(set(values)) == 1 else \
                        f"{np.mean(values):.1f} ± {np.std(values, ddof=1):.1f}"
                else:
                    row[name] = mean_std(values)
            row.update({"val_auc": mean_std(found["val_auc"]), "b_std_k": mean_std(found["b_std_k"]),
                        "minutes": f"{np.nanmean(found['minutes']):.1f}",
                        "git_commit": " ".join(sorted(found["commits"]))})
            rows.append(row)
    return rows


def complete(out, dataset, model):
    return all(predictions(out, dataset, model, seed) is not None for seed in settings.SEEDS)


# Model among the candidates with all 5 seeds and the highest mean validation AUC (test is not looked at).
def best_model(out, dataset):
    scores = {}
    for model in CANDIDATES:
        if complete(out, dataset, model):
            scores[model] = np.mean([run_json(out, dataset, model, seed).get("val_auc", np.nan) for seed in settings.SEEDS])
    return max(scores, key=scores.get) if scores else None


def significance_rows(out):
    from scipy import stats

    from stats import delong  # src/hgsdp_one_group/stats.py, unchanged (scipy only needed here)

    rows = []
    for dataset in settings.DATASETS:
        best = best_model(out, dataset)
        for pair in PAIRS:
            model_a, model_b = pair.split(":")
            if model_a == "best":
                model_a = best
            if model_a is None or model_a == model_b or not (complete(out, dataset, model_a) and complete(out, dataset, model_b)):
                continue
            auc_a, auc_b = [], []
            for seed in settings.SEEDS:
                node_a, labels_a, prob_a = predictions(out, dataset, model_a, seed)
                node_b, labels_b, prob_b = predictions(out, dataset, model_b, seed)
                if not (np.array_equal(node_a, node_b) and np.array_equal(labels_a, labels_b)):
                    raise SystemExit(f"{dataset} seed {seed}: {model_a} and {model_b} have different test nodes")
                a, b, z, p = delong(labels_a, prob_a, prob_b)
                auc_a.append(a)
                auc_b.append(b)
                rows.append({"dataset": dataset, "pair": pair, "note": NOTES.get(pair, ""), "model_a": model_a,
                             "model_b": model_b, "seed": seed,
                             "auc_a": f"{a:.4f}", "auc_b": f"{b:.4f}", "delta_auc": f"{a - b:+.4f}",
                             "z": f"{z:.3f}", "p": f"{p:.2e}", "test": "DeLong"})
            t, p = stats.ttest_rel(auc_a, auc_b)
            delta = np.asarray(auc_a) - np.asarray(auc_b)
            rows.append({"dataset": dataset, "pair": pair, "note": NOTES.get(pair, ""), "model_a": model_a,
                         "model_b": model_b, "seed": "all",
                         "auc_a": f"{np.mean(auc_a):.4f}", "auc_b": f"{np.mean(auc_b):.4f}",
                         "delta_auc": f"{delta.mean():+.4f} ± {delta.std(ddof=1):.4f}",
                         "z": f"t={t:.3f}", "p": f"{p:.2e}", "test": "paired t-test (5 seeds)"})
    return rows


def sensitivity_rows(out):
    rows = []
    for dataset in settings.DATASETS:
        for (model, name), values in settings.SENSITIVITY.items():
            for value in values:
                variant = settings.sensitivity_model(model, name, value)
                found = seed_metrics(out, dataset, variant)
                if found is None:
                    continue
                rows.append({"dataset": dataset, "model": model, "hyperparameter": name, "value": value,
                             "run": variant, "seeds": len(found["seeds"]), "val_auc": mean_std(found["val_auc"]),
                             "test_auc": mean_std(found["auc"]), "test_aupr": mean_std(found["aupr"]),
                             "within_course_auc": mean_std(found["within_course_auc"]),
                             "b_std_k": mean_std(found["b_std_k"])})
    return rows


# Batch 6: each ablation of M5_base against M5_base (delta = ablation − M5_base, negative = the part helps), then
# the variants of settings.ABLATION_EXTRA already run in other batches (causal, ReLU, attention + SupCon, rewiring).
def ablation_rows(out):
    rows = []
    for dataset in settings.DATASETS:
        full = seed_metrics(out, dataset, "M5_base")
        for model, text in dict(settings.ABLATION, **settings.ABLATION_EXTRA).items():
            found = seed_metrics(out, dataset, model)
            if found is None:
                continue
            row = {"dataset": dataset, "model": model, "ablation": text, "seeds": len(found["seeds"]),
                   "test_auc": mean_std(found["auc"]), "test_aupr": mean_std(found["aupr"]),
                   "f1": mean_std(found["f1"]), "within_course_auc": mean_std(found["within_course_auc"]),
                   "val_auc": mean_std(found["val_auc"]), "delta_auc": "", "delta_aupr": ""}
            if full:
                row["delta_auc"] = f"{np.mean(found['auc']) - np.mean(full['auc']):+.4f}"
                row["delta_aupr"] = f"{np.mean(found['aupr']) - np.mean(full['aupr']):+.4f}"
            rows.append(row)
    return rows


# Batch 4. Learner split: each model of BATCH_4_LEARNER on <out>/learner_split against the same model on the
# enrollment split (M0v2 against M0). Causal: M5_base_causal against M5_base, M5_causal against M5.
def robustness_rows(out):
    rows = []
    learner_out = out / settings.LEARNER_SPLIT
    learner_models = dict.fromkeys(settings.BATCH_4_LEARNER + settings.BATCH_8_LEARNER)
    checks = [("learner split", "M0" if m == "M0v2" else m, out, m, learner_out) for m in learner_models]
    checks += [("causal context", m.replace("_causal", ""), out, m, out) for m in settings.CAUSAL_MODELS]
    for dataset in settings.DATASETS:
        for check, base, base_out, variant, variant_out in checks:
            found_base = seed_metrics(base_out, dataset, base)
            found_variant = seed_metrics(variant_out, dataset, variant)
            if found_variant is None:
                continue
            row = {"dataset": dataset, "check": check, "model": base, "variant": variant,
                   "seeds_variant": len(found_variant["seeds"]),
                   "auc_standard": mean_std(found_base["auc"]) if found_base else "",
                   "auc_variant": mean_std(found_variant["auc"]),
                   "within_standard": mean_std(found_base["within_course_auc"]) if found_base else "",
                   "within_variant": mean_std(found_variant["within_course_auc"]), "delta_auc": ""}
            if found_base:
                row["delta_auc"] = f"{np.mean(found_variant['auc']) - np.mean(found_base['auc']):+.4f}"
            rows.append(row)
    return rows


def write(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path} ({len(rows)} rows)")


def show(rows, columns):
    for row in rows:
        print(" | ".join(str(row[c]) for c in columns))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Tables of the v2 experiments from the saved predictions.")
    parser.add_argument("--out", default=str(settings.OUTPUTS))
    parser.add_argument("--all-models", action="store_true",
                        help="main.csv with every model that has predictions (smoke test), not only the main ones")
    arguments = parser.parse_args()
    out = Path(arguments.out)
    tables = out / "tables"

    models = list(MAIN_MODELS)
    if arguments.all_models:
        models += [m for m in settings.MODELS if m not in MAIN_MODELS]
    rows = main_rows(out, models)
    columns = ("dataset", "model", "seeds") + METRICS + ("val_auc", "b_std_k", "minutes", "git_commit")
    write(tables / "main.csv", rows, columns)
    show(rows, columns)

    significance = significance_rows(out)
    write(tables / "significance.csv", significance,
          ("dataset", "pair", "model_a", "model_b", "seed", "auc_a", "auc_b", "delta_auc", "z", "p", "test", "note"))
    for row in significance:
        if row["seed"] == "all":
            print(f"{row['dataset']} {row['model_a']} vs {row['model_b']}: Δ {row['delta_auc']}, {row['z']}, p {row['p']}")

    sensitivity = sensitivity_rows(out)
    if sensitivity:
        columns = ("dataset", "model", "hyperparameter", "value", "run", "seeds", "val_auc", "test_auc", "test_aupr",
                   "within_course_auc", "b_std_k")
        write(tables / "sensitivity.csv", sensitivity, columns)
        show(sensitivity, columns)

    ablation = ablation_rows(out)
    if ablation:
        columns = ("dataset", "model", "ablation", "seeds", "test_auc", "delta_auc", "test_aupr", "delta_aupr", "f1",
                   "within_course_auc", "val_auc")
        write(tables / "ablation.csv", ablation, columns)
        show(ablation, columns)

    robustness = robustness_rows(out)
    if robustness:
        columns = ("dataset", "check", "model", "variant", "seeds_variant", "auc_standard", "auc_variant",
                   "delta_auc", "within_standard", "within_variant")
        write(tables / "robustness.csv", robustness, columns)
        show(robustness, columns)
