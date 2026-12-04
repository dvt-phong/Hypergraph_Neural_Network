# Analysis of the channel weights α of HG-SDP-ACM (version B), from the saved test predictions:
# for every dataset, layer and channel (L low-pass, H high-pass, I identity), the mean α over the test
# nodes, over the dropouts (y = 1) and over the completers (y = 0), and dropout − completer.
# Each number is the mean ± std over the 5 seeds of the per-seed mean.
#   python src/hgsdp_one_group/alpha.py                       (acm_b)
#   python src/hgsdp_one_group/alpha.py --configs acm_b acm_b_t1
# Output: <out>/tables/table7_alpha.csv

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

import config


def text(values):
    values = np.asarray(values, dtype=float)
    return f"{values.mean():.4f} ± {values.std(ddof=1):.4f}"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Mean channel weights α of HG-SDP-ACM on the test nodes.")
    parser.add_argument("--configs", nargs="+", default=["acm_b"])
    parser.add_argument("--group", choices=config.GROUPS, default="course")
    parser.add_argument("--out", help="default: the output folder of the group")
    arguments = parser.parse_args()
    out = Path(arguments.out) if arguments.out else config.output_dir(arguments.group)

    rows = []
    for dataset in config.DATASETS:
        for config_name in arguments.configs:
            paths = [out / "predictions" / dataset / f"{config_name}_seed{seed}.npz" for seed in config.SEEDS]
            if not all(path.exists() for path in paths):
                continue                                                 # not all 5 seeds run yet
            per_seed = []                                                # [seed] -> (all, dropout, completer)
            for path in paths:
                with np.load(path) as bundle:
                    if "alpha" not in bundle:
                        raise SystemExit(f"{path} has no α (not an acm_b run)")
                    alpha, labels, channels = bundle["alpha"], bundle["y_true"], "".join(bundle["channels"])
                per_seed.append((alpha.mean(axis=1), alpha[:, labels == 1].mean(axis=1),
                                 alpha[:, labels == 0].mean(axis=1)))    # each [layers, channels]
            layers = per_seed[0][0].shape[0]
            for layer in range(layers):
                for k, channel in enumerate(channels):
                    every, dropout, completer = ([seed[i][layer, k] for seed in per_seed] for i in range(3))
                    rows.append({"dataset": dataset, "config": config_name, "layer": layer + 1,
                                 "channel": channel, "alpha": text(every), "alpha_dropout": text(dropout),
                                 "alpha_completer": text(completer),
                                 "dropout_minus_completer": text(np.subtract(dropout, completer))})
    path = out / "tables" / "table7_alpha.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ("dataset", "config", "layer", "channel", "alpha", "alpha_dropout", "alpha_completer",
               "dropout_minus_completer")
    with open(path, "w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path} ({len(rows)} rows)")
