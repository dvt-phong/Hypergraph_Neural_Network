# Baselines - KNN, Decision Tree, AdaBoost, GBDT (scikit-learn), in the format of LR.py / XGBoost.py:
#
#   python baseline/ML/sklearn_models.py --model KNN
#   python baseline/ML/sklearn_models.py --model GBDT --x-dir data/processed/oulad --x-name x55 \
#       --output-dir outputs/oulad/baselines/GBDT
#
# Input: X59 / X55 of the main model (x59_s{seed}.npz / x55_s{seed}.npz): same features (log + z-score on the
# train rows of the seed) and same train / validation / test as the main model for every seed.
# Every hyperparameter is chosen on validation AUC (grids below); validation and test are scored once with it.
#   KNN       k ∈ K_GRID, uniform vote of the k nearest train rows (Euclidean on the z-scored X);
#             p = share of dropouts among the k neighbours
#   DT        CART (Gini), max_depth ∈ DEPTH_GRID, min_samples_leaf = 20; p = share of dropouts in the leaf
#   AdaBoost  SAMME on decision stumps, learning rate ∈ ADA_RATES, number of stumps ≤ 500 chosen on validation
#   GBDT      gradient boosted trees (log loss), max_depth ∈ (3, 5), learning rate 0.1, subsample 0.8,
#             number of trees ≤ 500 chosen on validation
# Seed s: the split of seed s and the random state s.
# Output (as LR.py): <output-dir>/seed<s>_{validation,test}.csv (split, enroll_id, label, prob), results.csv.

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
X_DIR = ROOT / "data" / "processed" / "simple"
SPLITS = ("train", "validation", "test")
SEEDS = (1, 11, 111, 1111, 11111)
THRESHOLD = 0.5
METRICS = ("auc", "precision", "recall", "f1")
K_GRID = (5, 11, 25, 51, 101)
DEPTH_GRID = (4, 6, 8, 10, 12, 14)
ADA_RATES = (0.5, 1.0)
GBDT_DEPTHS = (3, 5)
MAX_STAGES = 500
RESULT_COLUMNS = (
    "time", "model", "seed", "params",
    "val_auc", "val_precision", "val_recall", "val_f1",
    "test_auc", "test_precision", "test_recall", "test_f1", "minutes",
)


def log(scope, message):
    print(f"[{time.strftime('%H:%M:%S')}][{scope}] {message}", flush=True)


def load_splits(x_dir, x_name, seed):
    data = np.load(Path(x_dir) / f"{x_name}_s{seed}.npz")
    splits = {}
    for name in SPLITS:
        rows = data["split"] == name
        splits[name] = {"x": data["X"][rows].astype(np.float32), "y": data["label"][rows].astype(np.int64),
                        "enroll_id": data["enroll_id"][rows]}
    return splits


def metrics(labels, probabilities):
    predicted = probabilities >= THRESHOLD
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predicted, labels=[1], zero_division=0)
    return {"auc": float(roc_auc_score(labels, probabilities)), "precision": float(precision[0]),
            "recall": float(recall[0]), "f1": float(f1[0])}


# --- every fit_* returns (params, predict) with predict(x) -> dropout probabilities of the chosen model ---

def fit_knn(train, validation, seed):
    index = NearestNeighbors(n_neighbors=max(K_GRID), n_jobs=-1).fit(train["x"])
    cache = {}

    def neighbour_labels(x, key):
        if key not in cache:
            cache[key] = train["y"][index.kneighbors(x, return_distance=False)]   # sorted by distance
        return cache[key]

    validation_labels = neighbour_labels(validation["x"], "validation")
    best = max(K_GRID, key=lambda k: roc_auc_score(validation["y"], validation_labels[:, :k].mean(axis=1)))
    for k in K_GRID:
        log("knn", f"seed {seed} k={k}: val_auc={roc_auc_score(validation['y'], validation_labels[:, :k].mean(axis=1)):.4f}")
    return {"k": best}, lambda x: neighbour_labels(x, id(x))[:, :best].mean(axis=1)


def fit_dt(train, validation, seed):
    best = (-1.0, None, None)
    for depth in DEPTH_GRID:
        model = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, random_state=seed).fit(train["x"], train["y"])
        auc = roc_auc_score(validation["y"], model.predict_proba(validation["x"])[:, 1])
        log("dt", f"seed {seed} max_depth={depth}: val_auc={auc:.4f}")
        if auc > best[0]:
            best = (auc, depth, model)
    model = best[2]
    return {"max_depth": best[1], "min_samples_leaf": 20}, lambda x: model.predict_proba(x)[:, 1]


# Number of stages with the best validation AUC (staged predictions, one fit per setting).
def best_stage(model, validation):
    aucs = [roc_auc_score(validation["y"], p[:, 1]) for p in model.staged_predict_proba(validation["x"])]
    stage = int(np.argmax(aucs)) + 1
    return stage, aucs[stage - 1]


def fit_staged(make, grid, name, train, validation, seed):
    best = (-1.0, None, None, None)
    for setting in grid:
        model = make(setting).fit(train["x"], train["y"])
        stage, auc = best_stage(model, validation)
        log(name, f"seed {seed} {setting}: val_auc={auc:.4f} at {stage} stages")
        if auc > best[0]:
            best = (auc, setting, stage, model)
    _, setting, stage, model = best

    def predict(x):
        for number, p in enumerate(model.staged_predict_proba(x), start=1):
            if number == stage:
                return p[:, 1]
    return dict(setting, stages=stage), predict


def fit_adaboost(train, validation, seed):
    def make(setting):
        return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), n_estimators=MAX_STAGES,
                                  learning_rate=setting["learning_rate"], algorithm="SAMME", random_state=seed)
    return fit_staged(make, [{"learning_rate": r} for r in ADA_RATES], "adaboost", train, validation, seed)


def fit_gbdt(train, validation, seed):
    def make(setting):
        return GradientBoostingClassifier(n_estimators=MAX_STAGES, learning_rate=0.1, max_depth=setting["max_depth"],
                                          subsample=0.8, random_state=seed)
    return fit_staged(make, [{"max_depth": d} for d in GBDT_DEPTHS], "gbdt", train, validation, seed)


FIT = {"KNN": fit_knn, "DT": fit_dt, "AdaBoost": fit_adaboost, "GBDT": fit_gbdt}


def write_predictions(path, split_name, data, probability):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("split", "enroll_id", "label", "prob"))
        for index in range(len(data["y"])):
            writer.writerow((split_name, int(data["enroll_id"][index]), int(data["y"][index]), f"{probability[index]:.8f}"))


def append_result(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=RESULT_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in row.items()})


def run_one_seed(model_name, seed, splits, output_dir):
    started = time.perf_counter()
    np.random.seed(seed)
    params, predict = FIT[model_name](splits["train"], splits["validation"], seed)
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": model_name, "seed": seed, "params": json.dumps(params)}
    for split_name, prefix in (("validation", "val"), ("test", "test")):
        data = splits[split_name]
        probability = predict(data["x"])
        scores = metrics(data["y"], probability)
        write_predictions(output_dir / f"seed{seed}_{split_name}.csv", split_name, data, probability)
        for name in METRICS:
            row[f"{prefix}_{name}"] = scores[name]
        log(split_name, f"{model_name} seed {seed} {params}: " + ", ".join(f"{n}={scores[n]:.4f}" for n in METRICS))
    row["minutes"] = (time.perf_counter() - started) / 60
    append_result(output_dir / "results.csv", row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KNN, DT, AdaBoost, GBDT on X59 / X55, chosen on validation AUC.")
    parser.add_argument("--model", required=True, choices=list(FIT))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--x-dir", default=X_DIR)
    parser.add_argument("--x-name", default="x59", help="x59 (XuetangX) or x55 (OULAD)")
    parser.add_argument("--output-dir", help="default: outputs/baselines/<model>")
    arguments = parser.parse_args()
    output_dir = Path(arguments.output_dir or ROOT / "outputs" / "baselines" / arguments.model)
    for seed in arguments.seeds:
        splits = load_splits(arguments.x_dir, arguments.x_name, seed)
        log("setup", f"{arguments.model} seed {seed}: {arguments.x_name}, "
                     + ", ".join(f"{n}={len(splits[n]['y']):,}" for n in SPLITS))
        run_one_seed(arguments.model, seed, splits, output_dir)
    log("done", f"results and predictions in {output_dir}")
