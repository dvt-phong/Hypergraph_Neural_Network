# AUC inside every course, from the saved test predictions (no model is run). A model that only
# ranks the courses gets 0.5 here; a gain inside the courses is what a high-pass channel should give.
# Courses with fewer than 30 test nodes or with one class only are skipped; the mean over courses is
# weighted by the number of test nodes.
#   python src/hgsdp_one_group/within_course.py                       (full, wo_hgnn, acm_a, acm_b: those run)
#   python src/hgsdp_one_group/within_course.py --configs full acm_a
# Output: <out>/tables/table5_within_course.csv

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import config

MIN_TEST_NODES = 30


# Overall test AUC, weighted mean of the within-course AUCs and the number of courses scored.
def within_course(path, course_id):
    with np.load(path) as bundle:
        labels, probabilities = bundle["y_true"], bundle["prob"]
        courses = course_id[bundle["node"]]
    aucs = []
    weights = []
    for course in np.unique(courses):
        inside = courses == course
        if inside.sum() >= MIN_TEST_NODES and 0 < labels[inside].mean() < 1:
            aucs.append(roc_auc_score(labels[inside], probabilities[inside]))
            weights.append(inside.sum())
    return roc_auc_score(labels, probabilities), float(np.average(aucs, weights=weights)), len(aucs)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="AUC inside every course, from the saved test predictions.")
    parser.add_argument("--configs", nargs="+", default=["full", "wo_hgnn", "acm_a", "acm_b"])
    parser.add_argument("--group", choices=config.GROUPS, default="course")
    parser.add_argument("--out", help="default: the output folder of the group")
    arguments = parser.parse_args()
    out = Path(arguments.out) if arguments.out else config.output_dir(arguments.group)

    rows = []
    for dataset, info in config.DATASETS.items():
        for config_name in arguments.configs:
            paths = [out / "predictions" / dataset / f"{config_name}_seed{seed}.npz" for seed in config.SEEDS]
            if not all(path.exists() for path in paths):
                continue                                                 # not all 5 seeds run yet
            scores = []
            for seed, path in zip(config.SEEDS, paths):
                with np.load(info["dir"] / info["file"].format(seed=seed)) as bundle:
                    course_id = bundle["course_id"]
                scores.append(within_course(path, course_id))
            scores = np.asarray(scores)
            rows.append({"dataset": dataset, "config": config_name, "seeds": len(scores),
                         "courses": int(scores[0, 2]),
                         "auc": f"{scores[:, 0].mean():.4f} ± {scores[:, 0].std(ddof=1):.4f}",
                         "within_course_auc": f"{scores[:, 1].mean():.4f} ± {scores[:, 1].std(ddof=1):.4f}"})
    path = out / "tables" / "table5_within_course.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ("dataset", "config", "seeds", "courses", "auc", "within_course_auc")
    with open(path, "w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path} ({len(rows)} rows)")
