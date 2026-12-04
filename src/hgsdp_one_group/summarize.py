# Gather the run JSON files into tables (mean ± std over the seeds, std with n − 1):
#   <out>/tables/table1_ablation.csv      full, wo_hgnn, wo_mlp: test AUC, precision, recall, F1
#   <out>/tables/table2_sensitivity.csv   one row per hyperparameter value: validation and test AUC
#   <out>/tables/table4_acm.csv           full (= ACM w/o H) and the ACM version A configs run so far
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


def table1(runs, configs=config.GROUP_A):
    rows = []
    for dataset in config.DATASETS:
        for config_name in configs:
            results = seed_results(runs, dataset, config_name)
            if results is None:
                print(f"skip {dataset} {config_name}: no run yet")
                continue
            row = {"dataset": dataset, "config": config_name, "seeds": len(results)}
            for name in ("auc", "precision", "recall", "f1"):
                row[name] = text([result[f"test_{name}"] for result in results])
            epoch_mean, epoch_std = mean_std([result["best_epoch"] for result in results])
            row["best_epoch"] = f"{epoch_mean:.1f} ± {epoch_std:.1f}"
            rows.append(row)
    return rows


def table2(runs):
    rows = []
    for dataset in config.DATASETS:
        for name, values in config.SENSITIVITY.items():
            for value in values:
                config_name = config.sensitivity_config(name, value)
                results = seed_results(runs, dataset, config_name)
                if results is None:
                    if config_name != "full":                            # "full" is reported by table 1
                        print(f"skip {dataset} {config_name}: no run yet")
                    continue
                rows.append({"dataset": dataset, "hyperparameter": name, "value": value,
                             "default": value == config.DEFAULT[name], "config": config_name,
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
    write_table(out / "tables" / "table1_ablation.csv",
                ("dataset", "config", "seeds", "auc", "precision", "recall", "f1", "best_epoch"), table1(runs))
    write_table(out / "tables" / "table2_sensitivity.csv",
                ("dataset", "hyperparameter", "value", "default", "config", "seeds", "val_auc", "test_auc"),
                table2(runs))
    if any(name in config.GROUP_ACM for _, name in runs):
        write_table(out / "tables" / "table4_acm.csv",
                    ("dataset", "config", "seeds", "auc", "precision", "recall", "f1", "best_epoch"),
                    table1(runs, ("full",) + config.GROUP_ACM))
