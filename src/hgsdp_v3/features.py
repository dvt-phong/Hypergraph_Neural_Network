import numpy as np
from sklearn.model_selection import train_test_split

from data import FILES, SEEDS


def split_nodes(y, seed):
    nodes = np.arange(len(y))

    # test = 30%, giữ nguyên tỉ lệ bỏ học
    rest, test = train_test_split(nodes, test_size=0.30, stratify=y, random_state=seed)

    # validation = 0.1 / (0.6 + 0.1) của phần còn lại = 10% tổng số
    train, val = train_test_split(rest, test_size=0.10 / (0.60 + 0.10), stratify=y[rest], random_state=seed)

    split = np.empty(len(y), dtype="<U10")
    split[train], split[val], split[test] = "train", "validation", "test"
    return split


def scale(counts, is_train):
    # l = log(1 + count)
    log_counts = np.log1p(counts.astype(np.float64))

    # μ, σ chỉ tính trên các dòng train
    mean = log_counts[is_train].mean(axis=0)
    std = log_counts[is_train].std(axis=0)

    # cột không đổi: σ = 0  ->  x = 0
    std[std == 0] = 1.0

    # x = (l − μ) / σ
    return ((log_counts - mean) / std).astype(np.float32)


def save_features(dataset, counts, enroll_id, user_id, course_id, y):
    for seed in SEEDS:
        path = str(FILES[dataset]).format(seed=seed)
        split = split_nodes(y, seed)
        x = scale(counts, split == "train")
        np.savez(path, enroll_id=enroll_id, user_id=user_id, course_id=course_id, label=y, split=split, X=x)
        print(f"Đã lưu {path}: X {x.shape}", flush=True)
