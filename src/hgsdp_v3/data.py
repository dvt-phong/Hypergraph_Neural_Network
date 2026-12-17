import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

DATASET = "xuetangx"                # "xuetangx" hoặc "oulad", dùng chung cho mọi file
SEEDS = [1, 11, 111, 1111, 11111]

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
FILES = {
    "xuetangx": ROOT / "data/processed/simple/x59_s{seed}.npz",
    "oulad": ROOT / "data/processed/oulad/x55_s{seed}.npz",
}
OUTPUT = ROOT / "outputs/hgsdp_v3" / DATASET


def load_data(seed):
    file = np.load(str(FILES[DATASET]).format(seed=seed))

    # X = (log(1 + count) − μ_train) / σ_train, đã tính sẵn trong file, [N, D]
    x = torch.tensor(file["X"], dtype=torch.float32)

    # y = 1 nếu bỏ học, y = 0 nếu không, [N]
    y = torch.tensor(file["label"], dtype=torch.float32)

    # course[i] = số thứ tự khóa học của lượt đăng ký i, [N]
    course = torch.tensor(np.unique(file["course_id"], return_inverse=True)[1])

    # user[i] = số thứ tự người học của lượt đăng ký i, [N]
    user = torch.tensor(np.unique(file["user_id"], return_inverse=True)[1])

    # vị trí các dòng train (60%), validation (10%), test (30%)
    split = file["split"]
    train = torch.tensor(np.flatnonzero(split == "train"))
    val = torch.tensor(np.flatnonzero(split == "validation"))
    test = torch.tensor(np.flatnonzero(split == "test"))

    return x, y, course, user, train, val, test


def course_start():
    # thứ tự bắt đầu của từng khóa, đánh số khóa như load_data; số lớn hơn = bắt đầu sau, bằng nhau = cùng lúc, [số khóa]
    courses = np.unique(np.load(str(FILES[DATASET]).format(seed=SEEDS[0]))["course_id"])
    if DATASET == "xuetangx":
        # ngày bắt đầu trong course_info.csv, vd 2016-11-16; course_id trùng thì lấy dòng cuối như prepare_xuetangx.py
        with open(RAW / "xuetangx/course_info.csv", encoding="utf-8") as file:
            start = {row["course_id"]: row["start"][:10] for row in csv.DictReader(file)}
        keys = [start[c] for c in courses]
    else:
        # OULAD: kỳ trong tên khóa, vd AAA_2013J = năm 2013, B bắt đầu tháng 2, J tháng 10
        keys = [(int(c[-5:-1]), {"B": 2, "J": 10}[c[-1]]) for c in courses]
    order = {key: rank for rank, key in enumerate(sorted(set(keys)))}
    return torch.tensor([order[key] for key in keys])


def evaluate(y, prob):
    # AUC = P(prob của một người bỏ học > prob của một người không bỏ học)
    auc = roc_auc_score(y, prob)

    # lớp dự đoán = 1 nếu prob ≥ 0.5
    y_pred = prob >= 0.5

    # P = TP/(TP+FP), R = TP/(TP+FN), F1 = 2PR/(P+R)
    precision, recall, f1, _ = precision_recall_fscore_support(y, y_pred, average="binary", zero_division=0)
    return {"auc": auc, "precision": precision, "recall": recall, "f1": f1}


def save_prediction(model_name, seed, node, y, prob):
    folder = OUTPUT / model_name
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"seed{seed}.npz", node=node, y_true=y, prob=prob)

    scores = evaluate(y, prob)
    print(f"{model_name} seed {seed}:", ", ".join(f"{k}={v:.4f}" for k, v in scores.items()), flush=True)
