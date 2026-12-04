# Train HG-SDP with one hyperedge group (Course, Object or User) for one dataset, some configs and seeds.
#   python src/hgsdp_one_group/train.py --dataset xuetangx --config full wo_hgnn wo_mlp
#   python src/hgsdp_one_group/train.py --dataset oulad --config full --seeds 1 --epochs 20   (quick test)
#   python src/hgsdp_one_group/train.py --group object --dataset oulad --config full wo_mlp
# Every run writes, overwriting an older run of the same dataset, config and seed:
#   <out>/runs/<dataset>/<config>_seed<s>.json         settings and scores
#   <out>/predictions/<dataset>/<config>_seed<s>.npz   test node ids, labels and probabilities

import argparse
import copy
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from torch.nn import functional as F

import config
from data import Hypergraph, load
from model import build_model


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


# Short commit id of the code ("+dirty" when there are uncommitted changes), "" outside git.
def git_commit():
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT,
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src/hgsdp_one_group"],
                               cwd=config.ROOT, capture_output=True, text=True, check=True).stdout.strip()
        return commit + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return ""


# AUC, and precision, recall, F1 of the dropout class (label 1) at the threshold.
def metrics(labels, probabilities, threshold):
    predicted = probabilities >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predicted, labels=[1], zero_division=0)
    return {"auc": float(roc_auc_score(labels, probabilities)), "precision": float(precision[0]),
            "recall": float(recall[0]), "f1": float(f1[0])}


# Dropout probabilities of the chosen nodes, dropout off.
def predict(model, x, graph, index):
    model.eval()
    with torch.no_grad():
        probabilities = torch.sigmoid(model(x, graph)[index])
    return probabilities.cpu().numpy()


def run(group, dataset, config_name, seed, settings, device, out):
    started = time.perf_counter()
    data = load(dataset, seed)
    graph = Hypergraph(group, data).to(device)
    set_seed(seed)

    x = torch.as_tensor(data["features"], device=device)
    index = {}
    labels = {}
    for split in ("train", "validation", "test"):
        index[split] = torch.as_tensor(data[f"{split}_index"], device=device)
        labels[split] = data["labels"][data[f"{split}_index"]]
    train_labels = torch.as_tensor(labels["train"], device=device)        # the loss sees only these labels

    model = build_model(x.shape[1], settings).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"])
    log("setup", f"{dataset} {config_name} seed {seed}: {graph.num_nodes:,} nodes, "
                 f"{graph.num_edges:,} {group} hyperedges, {graph.num_memberships:,} memberships, "
                 f"{graph.num_isolated:,} nodes without hyperedge, "
                 f"train/val/test = {len(labels['train']):,}/{len(labels['validation']):,}/{len(labels['test']):,}")

    best = {"auc": -1.0, "epoch": 0, "state": None}
    stale = 0
    epoch = 0
    for epoch in range(1, settings["epochs"] + 1):
        # Full batch: forward over every node, BCE on the train nodes only.
        model.train()
        optimizer.zero_grad()
        train_logits = model(x, graph)[index["train"]]
        loss = F.binary_cross_entropy_with_logits(train_logits, train_labels)
        if settings.get("aux_lambda", 0.0) > 0:
            # L_total = L_main + λ·Σ_c BCE(σ(H_c^(L)·w_c'), y), train nodes only
            for aux_logits in model.aux_logits:
                loss = loss + settings["aux_lambda"] * F.binary_cross_entropy_with_logits(
                    aux_logits[index["train"]], train_labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip_norm"])
        optimizer.step()

        if epoch % settings["eval_every"] == 0:
            validation_auc = roc_auc_score(labels["validation"], predict(model, x, graph, index["validation"]))
            if validation_auc > best["auc"]:
                best = {"auc": validation_auc, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
                stale = 0
            else:
                stale += settings["eval_every"]
            if epoch % 50 == 0:
                # train AUC with dropout on (the training forward), to watch the train-validation gap
                train_auc = roc_auc_score(labels["train"], train_logits.detach().cpu().numpy())
                log("train", f"{dataset} {config_name} seed {seed} epoch {epoch}: loss={loss.item():.4f}, "
                             f"train_auc={train_auc:.4f}, val_auc={validation_auc:.4f} "
                             f"(best {best['auc']:.4f} at {best['epoch']})")
            if stale >= settings["patience"]:
                log("train", f"{dataset} {config_name} seed {seed}: early stopping at epoch {epoch}")
                break

    # Score validation and test once, with the weights of the best validation AUC.
    model.load_state_dict(best["state"])
    scores = {}
    for split in ("train", "validation", "test"):
        probabilities = predict(model, x, graph, index[split])
        scores[split] = metrics(labels[split], probabilities, settings["threshold"])
    # probabilities (and α of acm_b) are those of the last forward: the test nodes
    extra = {}
    if hasattr(model, "alphas"):
        # α_c of every layer for the test nodes: [layers, test nodes, channels]
        extra = {"alpha": model.alphas()[:, index["test"]].cpu().numpy(),
                 "channels": np.array(list(settings["channels"]))}
    prediction_path = out / "predictions" / dataset / f"{config_name}_seed{seed}.npz"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(prediction_path, node=data["test_index"], y_true=labels["test"],
                        prob=probabilities, **extra)

    result = {"group": group, "dataset": dataset, "config": config_name, "seed": seed, "settings": settings,
              "best_epoch": best["epoch"], "epochs_run": epoch,
              "train_auc": scores["train"]["auc"], "val_auc": scores["validation"]["auc"]}
    for name in scores["test"]:
        result[f"test_{name}"] = scores["test"][name]
    result.update({"minutes": (time.perf_counter() - started) / 60, "device": str(device),
                   "git_commit": git_commit(), "features": data["path"],
                   "num_nodes": graph.num_nodes, "num_edges": graph.num_edges,
                   "num_memberships": graph.num_memberships, "num_isolated": graph.num_isolated,
                   "num_train": len(labels["train"]), "num_validation": len(labels["validation"]),
                   "num_test": len(labels["test"]), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    result_path = out / "runs" / dataset / f"{config_name}_seed{seed}.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    log("test", f"{dataset} {config_name} seed {seed}: val_auc={result['val_auc']:.4f}, "
                f"test auc={result['test_auc']:.4f} p={result['test_precision']:.4f} "
                f"r={result['test_recall']:.4f} f1={result['test_f1']:.4f}, best epoch {best['epoch']}, "
                f"{result['minutes']:.1f} min")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train HG-SDP with one hyperedge group.")
    parser.add_argument("--group", choices=config.GROUPS, default="course")
    parser.add_argument("--dataset", required=True, choices=list(config.DATASETS))
    parser.add_argument("--config", nargs="+", default=["full"], help=f"from {list(config.CONFIGS)}")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(config.SEEDS))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", help="default: outputs/one_group (course), outputs/one_group_<group>")
    # Overrides, for quick tests only (they are written to the JSON).
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patience", type=int)
    arguments = parser.parse_args()

    device = resolve_device(arguments.device)
    out = Path(arguments.out) if arguments.out else config.output_dir(arguments.group)
    for config_name in arguments.config:
        settings = config.settings_of(config_name)
        if arguments.epochs is not None:
            settings["epochs"] = arguments.epochs
        if arguments.patience is not None:
            settings["patience"] = arguments.patience
        log("setup", f"device={device}, group={arguments.group}, config={config_name}, settings={settings}")
        for seed in arguments.seeds:
            run(arguments.group, arguments.dataset, config_name, seed, settings, device, out)
