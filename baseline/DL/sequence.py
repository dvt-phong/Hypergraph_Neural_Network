# Baselines - LSTM, GRU, CNN, CNN-RNN (PyTorch), in the format of baseline/ML/LR.py:
#
#   python baseline/DL/sequence.py --model LSTM
#   python baseline/DL/sequence.py --model CNN-RNN --x-dir data/processed/oulad --x-name x55 \
#       --output-dir outputs/oulad/baselines/CNN-RNN
#
# Input: X59 / X55 of the main model (same features, same train / validation / test for every seed), X only.
# Columns 0-34 of X are the daily activity of course days 0-34 (XuetangX events, OULAD clicks): they are read as a
# sequence of 35 steps with 1 channel. The other columns (totals, distinct objects, action / site counts) are a
# static vector, concatenated to the sequence summary before the head:
#   LSTM / GRU  1 recurrent layer, hidden 64; summary = last hidden state
#   CNN         Conv1d(1→32, k=3) ReLU, Conv1d(32→64, k=3) ReLU, global max pooling over time
#   CNN-RNN     Conv1d(1→32, k=3) ReLU, then LSTM(32→64); summary = last hidden state
#   head        [summary ‖ static] → Linear(·→64) → ReLU → Dropout(0.3) → Linear(64→1) → σ
# Training: Adam lr 1e-3, weight decay 1e-5, BCE, mini-batch 512, clip norm 5, at most 200 epochs, early stopping
# on validation AUC (patience 20), the weights of the best validation epoch score validation and test once.
# Seed s: the split of seed s, torch / numpy seed s.
# Output (as LR.py): <output-dir>/seed<s>_{validation,test}.csv (split, enroll_id, label, prob), results.csv.

import argparse
import copy
import csv
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
X_DIR = ROOT / "data" / "processed" / "simple"
SPLITS = ("train", "validation", "test")
SEEDS = (1, 11, 111, 1111, 11111)
THRESHOLD = 0.5
METRICS = ("auc", "precision", "recall", "f1")
DAYS = 35                                    # columns 0-34: activity of course days 0-34
HIDDEN = 64
DROPOUT = 0.3
LR = 1e-3
WEIGHT_DECAY = 1e-5
BATCH = 512
CLIP = 5.0
MAX_EPOCHS = 200
PATIENCE = 20
RESULT_COLUMNS = (
    "time", "model", "seed", "best_epoch", "epochs_run",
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
        splits[name] = {"x": data["X"][rows].astype(np.float32), "y": data["label"][rows].astype(np.float32),
                        "enroll_id": data["enroll_id"][rows]}
    return splits


def metrics(labels, probabilities):
    predicted = probabilities >= THRESHOLD
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predicted, labels=[1], zero_division=0)
    return {"auc": float(roc_auc_score(labels, probabilities)), "precision": float(precision[0]),
            "recall": float(recall[0]), "f1": float(f1[0])}


class SequenceModel(nn.Module):
    def __init__(self, kind, static_dim):
        super().__init__()
        self.kind = kind
        if kind == "LSTM":
            self.rnn = nn.LSTM(1, HIDDEN, batch_first=True)
        elif kind == "GRU":
            self.rnn = nn.GRU(1, HIDDEN, batch_first=True)
        elif kind == "CNN":
            self.conv = nn.Sequential(nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv1d(32, HIDDEN, 3, padding=1), nn.ReLU())
        elif kind == "CNN-RNN":
            self.conv = nn.Sequential(nn.Conv1d(1, 32, 3, padding=1), nn.ReLU())
            self.rnn = nn.LSTM(32, HIDDEN, batch_first=True)
        else:
            raise ValueError(kind)
        self.head = nn.Sequential(nn.Linear(HIDDEN + static_dim, HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(HIDDEN, 1))

    def forward(self, x):
        sequence, static = x[:, :DAYS].unsqueeze(-1), x[:, DAYS:]       # [B, 35, 1], [B, F − 35]
        if self.kind in ("LSTM", "GRU"):
            _, state = self.rnn(sequence)
            summary = (state[0] if self.kind == "LSTM" else state)[-1]   # last hidden state [B, 64]
        elif self.kind == "CNN":
            summary = self.conv(sequence.transpose(1, 2)).amax(dim=2)   # global max pooling over time
        else:
            features = self.conv(sequence.transpose(1, 2)).transpose(1, 2)   # [B, 35, 32]
            _, (hidden, _) = self.rnn(features)
            summary = hidden[-1]
        return self.head(torch.cat([summary, static], dim=1)).squeeze(1)


@torch.no_grad()
def predict(model, x, device):
    model.eval()
    out = []
    for start in range(0, len(x), 4096):
        out.append(torch.sigmoid(model(x[start:start + 4096].to(device))).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def train(kind, splits, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    x = {n: torch.from_numpy(splits[n]["x"]) for n in SPLITS}
    y_train = torch.from_numpy(splits["train"]["y"])
    model = SequenceModel(kind, x["train"].shape[1] - DAYS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_function = nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(seed)
    best_auc, best_epoch, best_state, epoch = -1.0, 0, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(y_train), generator=generator)
        for start in range(0, len(order), BATCH):
            rows = order[start:start + BATCH]
            optimizer.zero_grad()
            loss = loss_function(model(x["train"][rows].to(device)), y_train[rows].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            optimizer.step()
        auc = roc_auc_score(splits["validation"]["y"], predict(model, x["validation"], device))
        if auc > best_auc:
            best_auc, best_epoch, best_state = auc, epoch, copy.deepcopy(model.state_dict())
        if epoch % 10 == 0 or epoch == best_epoch:
            log(kind.lower(), f"seed {seed} epoch {epoch}: loss {loss.item():.4f}, val_auc {auc:.4f} (best {best_auc:.4f} @ {best_epoch})")
        if epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model, x, best_epoch, epoch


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


def run_one_seed(kind, seed, splits, output_dir, device):
    started = time.perf_counter()
    model, x, best_epoch, epochs_run = train(kind, splits, seed, device)
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": kind, "seed": seed,
           "best_epoch": best_epoch, "epochs_run": epochs_run}
    for split_name, prefix in (("validation", "val"), ("test", "test")):
        probability = predict(model, x[split_name], device)
        scores = metrics(splits[split_name]["y"], probability)
        write_predictions(output_dir / f"seed{seed}_{split_name}.csv", split_name, splits[split_name], probability)
        for name in METRICS:
            row[f"{prefix}_{name}"] = scores[name]
        log(split_name, f"{kind} seed {seed} (epoch {best_epoch}): " + ", ".join(f"{n}={scores[n]:.4f}" for n in METRICS))
    row["minutes"] = (time.perf_counter() - started) / 60
    append_result(output_dir / "results.csv", row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LSTM, GRU, CNN, CNN-RNN on X59 / X55 (daily columns as a sequence).")
    parser.add_argument("--model", required=True, choices=("LSTM", "GRU", "CNN", "CNN-RNN"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--x-dir", default=X_DIR)
    parser.add_argument("--x-name", default="x59", help="x59 (XuetangX) or x55 (OULAD)")
    parser.add_argument("--output-dir", help="default: outputs/baselines/<model>")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, help="override MAX_EPOCHS (smoke test)")
    arguments = parser.parse_args()
    if arguments.epochs:
        MAX_EPOCHS = arguments.epochs
    device = torch.device("cuda" if arguments.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if arguments.device == "auto" else arguments.device))
    output_dir = Path(arguments.output_dir or ROOT / "outputs" / "baselines" / arguments.model)
    for seed in arguments.seeds:
        splits = load_splits(arguments.x_dir, arguments.x_name, seed)
        log("setup", f"{arguments.model} seed {seed}: {arguments.x_name}, device {device}, "
                     + ", ".join(f"{n}={len(splits[n]['y']):,}" for n in SPLITS))
        run_one_seed(arguments.model, seed, splits, output_dir, device)
    log("done", f"results and predictions in {output_dir}")
