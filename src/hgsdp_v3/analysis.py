import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from ablation import FULL, GROUPS
from compare import read_prediction
from data import OUTPUT, SEEDS, course_start, load_data
from model import attention_pool, group_max, group_mean, group_sum
from train import DROPOUT, HIDDEN_DIM, MODELS

# nhóm theo n_v = số khóa của người học: (tên, n nhỏ nhất, n lớn nhất)
BUCKETS = [("1", 1, 1), ("2", 2, 2), ("3-4", 3, 4), (">=5", 5, 10**9)]

ATTENTION_MODELS = ["HG-SDP_attCourse", "HG-SDP_attLearner", "HG-SDP_att"]


def auc_by_bucket(model):
    # AUC trên test theo từng nhóm n_v, và AUC trong từng khóa (trung bình các khóa)
    rows = []
    for seed in SEEDS:
        table = read_prediction(model, seed)
        if table is None:
            continue
        _, _, course, user, _, _, _ = load_data(seed)
        node = table["node"].to_numpy()
        y, prob = table["y_true"].to_numpy(), table["prob"].to_numpy()

        # n_v của mỗi dòng test, đếm trên mọi lượt đăng ký như trong mô hình
        n = torch.bincount(user)[user].numpy()[node]
        for name, low, high in BUCKETS:
            keep = (n >= low) & (n <= high)
            if len(np.unique(y[keep])) == 2:
                rows.append({"model": model, "seed": seed, "group": f"n_v={name}",
                             "share": keep.mean(), "auc": roc_auc_score(y[keep], prob[keep])})

        # within-course AUC = trung bình AUC của các khóa có đủ hai lớp trong test
        c = course.numpy()[node]
        aucs = [roc_auc_score(y[c == e], prob[c == e]) for e in np.unique(c) if len(np.unique(y[c == e])) == 2]
        rows.append({"model": model, "seed": seed, "group": "within-course", "share": 1.0, "auc": np.mean(aucs)})

        # có khóa khác bắt đầu SAU khóa này hay không (phần causal bỏ đi)
        start = course_start()[course].unsqueeze(1).float()
        later = (group_max(start, user)[user] > start).squeeze(1).numpy()[node]
        for name, keep in [("có khóa bắt đầu sau", later), ("không có khóa bắt đầu sau", ~later)]:
            rows.append({"model": model, "seed": seed, "group": name,
                         "share": keep.mean(), "auc": roc_auc_score(y[keep], prob[keep])})
    return rows


def entropy_of_groups(score, group):
    # w_i = exp(s_i − max_g s), log w_i = s_i − max_g s, [N, 1]
    log_w = (score - group_max(score, group)[group]).double()
    w = torch.exp(log_w)

    # Z_g = Σ w_i,  A_g = Σ w_i·log w_i
    total = group_sum(w, group)
    weighted = group_sum(w * log_w, group)

    # H_g = −Σ α_i·log α_i = log Z_g − A_g / Z_g, với α_i = w_i / Z_g
    return (torch.log(total) - weighted / total).squeeze(1)


def entropy_of_others(score, group):
    # như trên nhưng mỗi lượt đăng ký i chỉ xét các phần tử khác i trong nhóm (các khóa khác của người học)
    log_w = (score - group_max(score, group)[group]).double()
    w = torch.exp(log_w)

    # B_i = Σ_{j≠i} w_j,  G_i = Σ_{j≠i} w_j·log w_j
    bottom = group_sum(w, group)[group] - w
    weighted = group_sum(w * log_w, group)[group] - w * log_w

    # H_i = log B_i − G_i / B_i (chỉ dùng khi có ≥ 2 khóa khác)
    return (torch.log(bottom) - weighted / bottom).squeeze(1)


def attention_flatness(model_name, seed):
    # độ phẳng của attention: H / log(số phần tử) và exp(H) / số phần tử; = 1 nghĩa là attention = mean
    path = OUTPUT / model_name / f"seed{seed}.pt"
    if not path.exists():
        return []
    x, _, course, user, _, _, _ = load_data(seed)
    model = MODELS[model_name](x.shape[1], HIDDEN_DIM, DROPOUT)
    model.load_state_dict(torch.load(path, map_location="cpu")["weights"])
    model.eval()

    rows = []
    with torch.no_grad():
        # h = x·W0 + b0
        h = model.encoder(x)

        if hasattr(model, "course_score"):
            # q_e = attention trong khóa
            score = model.course_score(h)
            q = attention_pool(h, score, course)

            # H_e trên từng khóa có ≥ 2 thành viên, so với log|e|
            size = torch.bincount(course).double()
            keep = size >= 2
            entropy = entropy_of_groups(score, course)[keep]
            rows.append({"model": model_name, "seed": seed, "level": "course", "groups": int(keep.sum()),
                         "entropy_ratio": (entropy / torch.log(size[keep])).mean().item(),
                         "effective_ratio": (torch.exp(entropy) / size[keep]).mean().item()})
        else:
            # q_e = trung bình trong khóa
            q = group_mean(h, course)[course]

        if hasattr(model, "learner_score"):
            # r = [h ‖ q_e], t = điểm attention của mỗi khóa trong nhóm của người học
            r = torch.cat([h, q], dim=1)
            score = model.learner_score(r)

            # chỉ những lượt đăng ký có ≥ 2 khóa khác (1 khóa khác thì β = 1, attention = mean)
            others = (torch.bincount(user)[user] - 1).double()
            keep = others >= 2
            entropy = entropy_of_others(score, user)[keep]
            rows.append({"model": model_name, "seed": seed, "level": "learner", "groups": int(keep.sum()),
                         "entropy_ratio": (entropy / torch.log(others[keep])).mean().item(),
                         "effective_ratio": (torch.exp(entropy) / others[keep]).mean().item()})
    return rows


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    # 1) AUC theo n_v và within-course AUC, mọi mô hình
    models = list(dict.fromkeys([FULL] + [m for variants in GROUPS.values() for m in variants]))
    rows = [row for model in models for row in auc_by_bucket(model)]
    if rows:
        table = pd.DataFrame(rows).groupby(["model", "group"], sort=False).agg(
            seeds=("auc", "size"), share=("share", "mean"), auc_mean=("auc", "mean"), auc_std=("auc", "std"))
        table.to_csv(OUTPUT / "auc_by_group.csv", encoding="utf-8-sig")
        print("=== AUC theo n_v và within-course ===")
        print(table.round(4).to_string())

    # 2) độ phẳng của attention, từ checkpoint
    rows = [row for model in ATTENTION_MODELS for seed in SEEDS for row in attention_flatness(model, seed)]
    if rows:
        table = pd.DataFrame(rows)
        table.to_csv(OUTPUT / "attention_flatness.csv", index=False, encoding="utf-8-sig")
        print("\n=== Độ phẳng attention (1 = đúng bằng mean) ===")
        print(table.groupby(["model", "level"], sort=False)[["entropy_ratio", "effective_ratio"]]
              .agg(["mean", "std"]).round(4).to_string())
