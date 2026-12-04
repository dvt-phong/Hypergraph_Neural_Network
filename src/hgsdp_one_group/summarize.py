# Gather the run JSON files into tables (mean ± std over the seeds, std with n − 1):
#   <out>/tables/table1_ablation.csv      full, wo_hgnn, wo_mlp: test AUC, precision, recall, F1
#   <out>/tables/table2_sensitivity.csv   one row per hyperparameter value: validation and test AUC
#   <out>/tables/table4_acm.csv           MLP(X), full (= ACM w/o H) and every ACM config run so far
#   <out>/tables/table6_acm_b_sensitivity.csv   sensitivity of acm_b (T, layers, d, dropout)
# A config with some seeds missing stops the script; a config with no run yet is skipped.
#   python src/hgsdp_one_group/summarize.py

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

import config


# Runs of every (dataset, config): {(dataset, config): {seed: result}}.
def read_runs(out):
    runs = {}
    for path in sorted((out / "runs").glob("*/*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        runs.setdefault((result["dataset"], result["config"]), {})[result["seed"]] = result
    return runs


# Results of the 5 seeds of one (dataset, config); None if it has not run; error if seeds are missing.
def seed_results(runs, dataset, config_name):
    found = runs.get((dataset, config_name))
    if not found:
        return None
    missing = [seed for seed in config.SEEDS if seed not in found]
    if missing:
        raise SystemExit(f"{dataset} {config_name}: seeds {missing} are missing")
    return [found[seed] for seed in config.SEEDS]


def mean_std(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1))


def text(values):
    mean, std = mean_std(values)
    return f"{mean:.4f} ± {std:.4f}"


def write_table(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as output:    # BOM: Excel shows "±"
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path} ({len(rows)} rows)")


MAIN_COLUMNS = ("dataset", "config", "seeds", "auc", "precision", "recall", "f1", "train_auc", "best_epoch")
SENSITIVITY_COLUMNS = ("dataset", "hyperparameter", "value", "default", "config", "seeds", "val_auc", "test_auc")


# Test AUC, precision, recall, F1 and train AUC (gap to the test AUC = overfitting) of some configs.
def table1(runs, configs=config.GROUP_A, quiet=False):
    rows = []
    for dataset in config.DATASETS:
        for config_name in configs:
            results = seed_results(runs, dataset, config_name)
            if results is None:
                if not quiet:
                    print(f"skip {dataset} {config_name}: no run yet")
                continue
            row = {"dataset": dataset, "config": config_name, "seeds": len(results)}
            for name in ("auc", "precision", "recall", "f1"):
                row[name] = text([result[f"test_{name}"] for result in results])
            if all("train_auc" in result for result in results):       # runs before it was saved: ""
                row["train_auc"] = text([result["train_auc"] for result in results])
            epoch_mean, epoch_std = mean_std([result["best_epoch"] for result in results])
            row["best_epoch"] = f"{epoch_mean:.1f} ± {epoch_std:.1f}"
            rows.append(row)
    return rows


# One row per value of every hyperparameter: validation and test AUC (the base config for its own value).
def table2(runs, sensitivity=config.SENSITIVITY, base="full", group=config.GROUP_B):
    base_settings = config.settings_of(base)
    rows = []
    for dataset in config.DATASETS:
        for name, values in sensitivity.items():
            for value in values:
                config_name = config.sensitivity_config(name, value, base, group)
                results = seed_results(runs, dataset, config_name)
                if results is None:
                    if config_name != base:                              # the base is in another table
                        print(f"skip {dataset} {config_name}: no run yet")
                    continue
                rows.append({"dataset": dataset, "hyperparameter": name, "value": value,
                             "default": value == base_settings[name], "config": config_name,
                             "seeds": len(results),
                             "val_auc": text([result["val_auc"] for result in results]),
                             "test_auc": text([result["test_auc"] for result in results])})
    return rows


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Tables 1 and 2 from the run JSON files.")
    parser.add_argument("--group", choices=config.GROUPS, default="course")
    parser.add_argument("--out", help="default: the output folder of the group")
    arguments = parser.parse_args()
    out = Path(arguments.out) if arguments.out else config.output_dir(arguments.group)
    runs = read_runs(out)
    run_names = {name for _, name in runs}
    write_table(out / "tables" / "table1_ablation.csv", MAIN_COLUMNS, table1(runs))
    write_table(out / "tables" / "table2_sensitivity.csv", SENSITIVITY_COLUMNS, table2(runs))
    acm_configs = (config.GROUP_ACM_DIAG + config.GROUP_ACM + ("acm_b",) + config.GROUP_ACM_B_ABL
                   + ("acm_b_aux",))
    if run_names & set(acm_configs):
        # reference rows: MLP(X) (= wo_hgnn), full (= ACM w/o H), then every ACM config run so far
        write_table(out / "tables" / "table4_acm.csv", MAIN_COLUMNS,
                    table1(runs, ("wo_hgnn", "full") + acm_configs, quiet=True))
    if run_names & set(config.GROUP_ACM_B_SENS):
        write_table(out / "tables" / "table6_acm_b_sensitivity.csv", SENSITIVITY_COLUMNS,
                    table2(runs, config.SENSITIVITY_ACM_B, "acm_b", config.GROUP_ACM_B_SENS))
