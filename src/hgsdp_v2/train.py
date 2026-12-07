# Train the v2 models (M1, C1, C2, M5_base) for one dataset, some models and seeds. Same training as
# src/hgsdp_one_group/train.py: full batch, Adam, BCE on the train enrollments, clip 5, the weights of the best
# validation AUC are scored once on validation and test.
#   python src/hgsdp_v2/train.py --dataset oulad --model M1 --seeds 1 --epochs 20 --out /tmp/hgsdp_v2_smoke
#   python src/hgsdp_v2/train.py --dataset xuetangx --model M1 C1 C2 M5_base
# Every run writes, overwriting an older run of the same dataset, model and seed:
#   <out>/runs/<dataset>/<model>_seed<s>.json         settings, best epoch, validation and test metrics, minutes,
#                                                      commit, env
#   <out>/predictions/<dataset>/<model>_seed<s>.npz   test: node, y_true, prob (M5_base also user, course)

import argparse
import copy
import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

import settings
from features import Hypergraph, load_v2
from metrics import all_metrics
from models import build_model


def log(scope, message):
    print(f"[{time.strftime('%H:%M:%S')}][{scope}] {message}", flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# Short commit id ("+dirty" when src/hgsdp_v2 or src/hgsdp_one_group has uncommitted changes), "" outside git.
def git_commit():
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=settings.ROOT,
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src/hgsdp_v2", "src/hgsdp_one_group"],
                               cwd=settings.ROOT, capture_output=True, text=True, check=True).stdout.strip()
        return commit + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return ""


def environment():
    return {"conda_env": os.environ.get("CONDA_DEFAULT_ENV", ""), "python": platform.python_version(),
            "torch": torch.__version__}


def predict(model, inputs, index):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(inputs)[index]).cpu().numpy()


# M5_base: q_e and p[v,−e] of a few enrollments against a direct computation (5 learners with ≥ 2 courses,
# 1 learner with one course). Stops the run if they differ.
def check_m5(model, inputs, data):
    model.eval()
    with torch.no_grad():
        h, q, p = model.context(inputs)
    pair = torch.cat([h, q], dim=1)
    user, course = data["user_index"], data["course_index"]
    count = np.bincount(user)[user]
    rng = np.random.default_rng(0)
    chosen = list(rng.choice(np.flatnonzero(count >= 2), 5, replace=False)) + list(np.flatnonzero(count == 1)[:1])
    for i in chosen:
        same_course = torch.as_tensor(np.flatnonzero(course == course[i]), device=h.device)
        if not torch.allclose(q[i], h[same_course].mean(0), atol=1e-5):
            raise SystemExit(f"check M5: q of enrollment {i} is not the mean of its course")
        same_user = np.flatnonzero(user == user[i])
        others = torch.as_tensor(same_user[same_user != i], device=h.device)
        expected = pair[others].mean(0) if len(others) else model.empty
        if not torch.allclose(p[i], expected, atol=1e-5):
            raise SystemExit(f"check M5: p of enrollment {i} differs from the mean over its other courses")
        log("check", f"M5 enrollment {i}: learner has {len(same_user)} course(s), q and p[v,-e] match "
                     f"(max |diff| p = {(p[i] - expected).abs().max().item():.2e})")


def run(dataset, model_name, seed, s, device, out):
    started = time.perf_counter()
    data = load_v2(dataset, seed)
    graph = Hypergraph("course", data).to(device)
    set_seed(seed)

    inputs = {"x": torch.as_tensor(data["features"], device=device), "graph": graph,
              "course": torch.as_tensor(data["course_index"], device=device),
              "user": torch.as_tensor(data["user_index"], device=device),
              "num_courses": data["num_courses"], "num_users": data["num_users"]}
    index, labels = {}, {}
    for split in ("train", "validation", "test"):
        index[split] = torch.as_tensor(data[f"{split}_index"], device=device)
        labels[split] = data["labels"][data[f"{split}_index"]]
    train_labels = torch.as_tensor(labels["train"], device=device)        # the loss sees only these labels

    model = build_model(inputs["x"].shape[1], s, data).to(device)
    if s["model"] == "m5_base":
        check_m5(model, inputs, data)
    optimizer = torch.optim.Adam(model.parameters(), lr=s["learning_rate"], weight_decay=s["weight_decay"])
    log("setup", f"{dataset} {model_name} seed {seed}: {len(data['labels']):,} enrollments, "
                 f"{data['num_users']:,} learners, {data['num_courses']} courses, "
                 f"train/val/test = {len(labels['train']):,}/{len(labels['validation']):,}/{len(labels['test']):,}, "
                 f"{sum(p.numel() for p in model.parameters()):,} parameters")

    best = {"auc": -1.0, "epoch": 0, "state": None}
    stale = 0
    epoch = 0
    for epoch in range(1, s["epochs"] + 1):
        model.train()
        optimizer.zero_grad()
        train_logits = model(inputs)[index["train"]]
        loss = F.binary_cross_entropy_with_logits(train_logits, train_labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), s["clip_norm"])
        optimizer.step()

        validation_auc = roc_auc_score(labels["validation"], predict(model, inputs, index["validation"]))
        if validation_auc > best["auc"]:
            best = {"auc": validation_auc, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
            stale = 0
        else:
            stale += 1
        if epoch % 50 == 0:
            train_auc = roc_auc_score(labels["train"], train_logits.detach().cpu().numpy())
            log("train", f"{dataset} {model_name} seed {seed} epoch {epoch}: loss={loss.item():.4f}, "
                         f"train_auc={train_auc:.4f}, val_auc={validation_auc:.4f} "
                         f"(best {best['auc']:.4f} at {best['epoch']})")
        if stale >= s["patience"]:
            log("train", f"{dataset} {model_name} seed {seed}: early stopping at epoch {epoch}")
            break

    model.load_state_dict(best["state"])
    courses = data["course_index"]
    scores = {}
    for split in ("validation", "test"):
        probabilities = predict(model, inputs, index[split])
        scores[split] = all_metrics(labels[split], probabilities, courses[data[f"{split}_index"]], s["threshold"])
    test_nodes = data["test_index"]
    extra = {}
    if s["model"] == "m5_base":
        extra = {"user": data["user_index"][test_nodes], "course": courses[test_nodes]}
    prediction_path = out / "predictions" / dataset / f"{model_name}_seed{seed}.npz"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(prediction_path, node=test_nodes, y_true=labels["test"], prob=probabilities, **extra)

    result = {"model": model_name, "dataset": dataset, "seed": seed, "settings": s,
              "best_epoch": best["epoch"], "epochs_run": epoch}
    for split, short in (("validation", "val"), ("test", "test")):
        for name, value in scores[split].items():
            result[f"{short}_{name}"] = value
    result.update({"minutes": (time.perf_counter() - started) / 60, "device": str(device),
                   "git_commit": git_commit(), "env": environment(), "features": data["path"],
                   "num_enrollments": len(data["labels"]), "num_users": data["num_users"],
                   "num_courses": data["num_courses"], "num_train": len(labels["train"]),
                   "num_validation": len(labels["validation"]), "num_test": len(labels["test"]),
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    result_path = out / "runs" / dataset / f"{model_name}_seed{seed}.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    log("test", f"{dataset} {model_name} seed {seed}: val_auc={result['val_auc']:.4f}, "
                f"test auc={result['test_auc']:.4f} aupr={result['test_aupr']:.4f} "
                f"f1={result['test_f1']:.4f} within={result['test_within_course_auc']:.4f} "
                f"n_unique_prob={result['test_n_unique_prob']}, best epoch {best['epoch']}, "
                f"{result['minutes']:.1f} min, commit {result['git_commit']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the HG-SDP v2 models.")
    parser.add_argument("--dataset", required=True, choices=list(settings.DATASETS))
    parser.add_argument("--model", nargs="+", required=True, help=f"from {list(settings.MODELS)}")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(settings.SEEDS))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", default=str(settings.OUTPUTS))
    parser.add_argument("--epochs", type=int, help="quick tests only (written to the JSON)")
    parser.add_argument("--patience", type=int, help="quick tests only (written to the JSON)")
    arguments = parser.parse_args()

    device = resolve_device(arguments.device)
    for model_name in arguments.model:
        s = settings.settings_of(model_name)
        if arguments.epochs is not None:
            s["epochs"] = arguments.epochs
        if arguments.patience is not None:
            s["patience"] = arguments.patience
        log("setup", f"device={device}, model={model_name}, settings={s}, env={environment()}")
        for seed in arguments.seeds:
            run(arguments.dataset, model_name, seed, s, device, Path(arguments.out))
