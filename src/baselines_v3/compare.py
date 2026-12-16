import numpy as np
import pandas as pd
from scipy import stats

import sys
from pathlib import Path

# dùng chung data.py của mô hình: cùng dữ liệu, cùng cách chia, cùng cách chấm
sys.path.append(str(Path(__file__).resolve().parents[1] / "hgsdp_v3"))
from data import DATASET, FILES, OUTPUT, ROOT, SEEDS, evaluate

OURS = "HG-SDP"
BASELINES = ["KNN", "DT", "AdaBoost", "SVM", "LR", "GBDT", "XGBoost", "LSTM", "GRU", "CNN", "CNN-RNN"]

# code của tác giả, chạy bằng script trong thư mục baseline/
AUTHOR_MODELS = ["CFIN", "MST-GCN", "CA-TFHN", "CoNHD", "WHATsNet"]
AUTHOR_OUTPUT = {"xuetangx": ROOT / "outputs/baselines", "oulad": ROOT / "outputs/oulad/baselines"}[DATASET]


def read_prediction(model, seed):
    if model in AUTHOR_MODELS:
        path = AUTHOR_OUTPUT / model / f"seed{seed}_test.csv"
        if not path.exists():
            return None
        table = pd.read_csv(path)

        # enroll_id -> node
        enroll_id = np.load(str(FILES[DATASET]).format(seed=seed))["enroll_id"]
        node_of = pd.Series(np.arange(len(enroll_id)), index=enroll_id)
        table["node"] = node_of[table["enroll_id"]].to_numpy()
        table = table.rename(columns={"label": "y_true"})
    else:
        path = OUTPUT / model / f"seed{seed}.npz"
        if not path.exists():
            return None
        table = pd.DataFrame(dict(np.load(path)))
    table["prob"] = table["prob"].astype(np.float64)
    return table.sort_values("node")


def delong(y, prob_a, prob_b):
    positive = y == 1
    m, n = positive.sum(), (~positive).sum()
    auc, v10, v01 = [], [], []
    for prob in [prob_a, prob_b]:
        rank = stats.rankdata(prob)

        # V10_i = tỉ lệ người không bỏ học có prob thấp hơn người bỏ học i
        v10.append((rank[positive] - stats.rankdata(prob[positive])) / n)

        # V01_j = tỉ lệ người bỏ học có prob cao hơn người không bỏ học j
        v01.append(1 - (rank[~positive] - stats.rankdata(prob[~positive])) / m)

        # AUC = trung bình của V10
        auc.append(v10[-1].mean())

    # S = Cov(V10)/m + Cov(V01)/n
    s = np.cov(v10) / m + np.cov(v01) / n

    # z = (AUC_a − AUC_b) / √(S_aa + S_bb − 2·S_ab)
    z = (auc[0] - auc[1]) / np.sqrt(s[0, 0] + s[1, 1] - 2 * s[0, 1])

    # p = 2·P(Z > |z|)
    return auc[0] - auc[1], 2 * stats.norm.sf(abs(z))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    scores, tests = [], []
    for model in BASELINES + AUTHOR_MODELS + [OURS]:
        results, aucs_ours, aucs_model = [], [], []
        for seed in SEEDS:
            table = read_prediction(model, seed)
            if table is None:
                continue
            result = evaluate(table["y_true"].to_numpy(), table["prob"].to_numpy())
            results.append(result)

            ours = read_prediction(OURS, seed)
            if model == OURS or ours is None:
                continue

            # hai mô hình phải được chấm trên cùng các dòng test
            assert np.array_equal(ours["node"], table["node"]), f"{model} seed {seed}: khác dòng test"
            assert np.array_equal(ours["y_true"], table["y_true"]), f"{model} seed {seed}: khác nhãn"

            y, prob_ours = ours["y_true"].to_numpy(), ours["prob"].to_numpy()
            delta, p = delong(y, prob_ours, table["prob"].to_numpy())
            tests.append({"baseline": model, "seed": seed, "delta_auc": delta, "p": p, "test": "DeLong"})
            aucs_ours.append(evaluate(y, prob_ours)["auc"])
            aucs_model.append(result["auc"])

        if not results:
            print(f"Chưa có kết quả của {model}")
            continue

        # mean ± std của các seed
        results = pd.DataFrame(results)
        row = {"model": model, "seeds": len(results)}
        for name in results:
            row[name] = f"{results[name].mean():.4f} ± {results[name].std():.4f}"
        scores.append(row)

        # t-test cặp trên AUC của 5 seed
        if len(aucs_model) == len(SEEDS):
            tests.append({"baseline": model, "seed": "all", "delta_auc": np.mean(aucs_ours) - np.mean(aucs_model),
                          "p": stats.ttest_rel(aucs_ours, aucs_model).pvalue, "test": "paired t-test"})

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, rows in [("scores", scores), ("tests", tests)]:
        table = pd.DataFrame(rows)
        table.to_csv(OUTPUT / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(f"\n{table.to_string(index=False)}")
