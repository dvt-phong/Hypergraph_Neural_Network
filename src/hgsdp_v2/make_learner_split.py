# Learner split as feature files for the baselines (task 8 of 2026-12-09): the same folds as
# `train.py --split learner` (features.learner_split: StratifiedGroupKFold by learner, folds 0–5 train, 6 validation,
# 7–9 test, X z-scored again on the new train rows), written in the format of x59_s<seed>.npz, so
# baseline/ML/XGBoost.py and baseline/DL/sequence.py run unchanged with --x-dir <this folder>.
#   python src/hgsdp_v2/make_learner_split.py                       XuetangX -> data/processed/simple_learner
#   python src/hgsdp_v2/make_learner_split.py --dataset oulad       OULAD    -> data/processed/oulad_learner
# Rows stay in the order of the original file, so a row index (node) means the same enrollment in both.

import argparse
from pathlib import Path

import numpy as np

import settings
from features import load_v2

TARGET = {"xuetangx": settings.ROOT / "data" / "processed" / "simple_learner",
          "oulad": settings.ROOT / "data" / "processed" / "oulad_learner"}


def write(dataset, seed):
    data = load_v2(dataset, seed, "learner")
    info = settings.DATASETS[dataset]
    with np.load(info["dir"] / info["file"].format(seed=seed)) as bundle:
        arrays = {name: bundle[name] for name in bundle.files}
    split = np.empty(len(data["labels"]), dtype=arrays["split"].dtype)
    for name in ("train", "validation", "test"):
        split[data[f"{name}_index"]] = name
    if not np.array_equal(arrays["label"].astype(np.float32), data["labels"]):
        raise SystemExit("labels differ from the feature file")
    arrays["split"] = split
    arrays["X"] = data["features"].astype(arrays["X"].dtype)
    path = TARGET[dataset] / info["file"].format(seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    users = {name: set(arrays["user_id"][split == name].tolist()) for name in ("train", "validation", "test")}
    shared = len(users["train"] & users["test"])
    print(f"{path}: train/val/test = " + "/".join(f"{np.sum(split == n):,}" for n in ("train", "validation", "test"))
          + f", learners in train and test: {shared}, dropout rate test {arrays['label'][split == 'test'].mean():.4f}",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Learner-split feature files for the baselines.")
    parser.add_argument("--dataset", default="xuetangx", choices=list(settings.DATASETS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(settings.SEEDS))
    arguments = parser.parse_args()
    for seed in arguments.seeds:
        write(arguments.dataset, seed)
