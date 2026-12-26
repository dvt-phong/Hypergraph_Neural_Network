import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

# dùng lại cách đọc dự đoán và kiểm định DeLong của compare.py
sys.path.append(str(Path(__file__).resolve().parents[1] / "baselines_v3"))
from compare import delong, read_prediction
from data import OUTPUT, SEEDS, evaluate

FULL = "HG-SDP"

# bảng -> các biến thể so với HG-SDP
GROUPS = {
    "ablation": ["HG-SDP_noEnrollment", "HG-SDP_noCourse", "HG-SDP_noLearner"],
    "mean_vs_attention": ["HG-SDP_attCourse", "HG-SDP_attLearner", "HG-SDP_att"],
    "include_vs_exclude": ["HG-SDP_include", "HG-SDP_includeEmpty", "HG-SDP_includeCount", "HG-SDP_zeroEmpty"],
    "context_parts": ["HG-SDP_contextH", "HG-SDP_contextQ", "HG-SDP_noLearner"],
    "learner_context": ["HG-SDP_flag", "HG-SDP_causal", "HG-SDP_noLearner"],
}


def best_epochs(model):
    # best epoch của từng seed, đọc từ checkpoint train.py lưu (bản chạy cũ không có checkpoint)
    epochs = []
    for seed in SEEDS:
        path = OUTPUT / model / f"seed{seed}.pt"
        if path.exists():
            epochs.append(torch.load(path, map_location="cpu")["best_epoch"])
    return " ".join(str(e) for e in epochs)


def score_model(model):
    # trả về: một dòng điểm (mean ± std) và các dòng kiểm định so với HG-SDP
    results, tests, aucs_full, aucs_model = [], [], [], []
    for seed in SEEDS:
        table = read_prediction(model, seed)
        if table is None:
            continue
        result = evaluate(table["y_true"].to_numpy(), table["prob"].to_numpy())
        results.append(result)

        full = read_prediction(FULL, seed)
        if model == FULL or full is None:
            continue

        # hai mô hình phải được chấm trên cùng các dòng test
        assert np.array_equal(full["node"], table["node"]), f"{model} seed {seed}: khác dòng test"

        # ΔAUC = AUC(HG-SDP) − AUC(biến thể), p theo DeLong
        y, prob_full = full["y_true"].to_numpy(), full["prob"].to_numpy()
        delta, p = delong(y, prob_full, table["prob"].to_numpy())
        tests.append({"model": model, "seed": seed, "delta_auc": delta, "p": p, "test": "DeLong"})
        aucs_full.append(evaluate(y, prob_full)["auc"])
        aucs_model.append(result["auc"])

    if not results:
        return None, tests

    # mean ± std của các seed
    results = pd.DataFrame(results)
    row = {"model": model, "seeds": len(results)}
    for name in results:
        row[name] = f"{results[name].mean():.4f} ± {results[name].std():.4f}"
    row["best_epoch"] = best_epochs(model)

    # t-test cặp trên AUC của 5 seed
    if len(aucs_model) == len(SEEDS):
        tests.append({"model": model, "seed": "all", "delta_auc": np.mean(aucs_full) - np.mean(aucs_model),
                      "p": stats.ttest_rel(aucs_full, aucs_model).pvalue, "test": "paired t-test"})
    return row, tests


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for group, variants in GROUPS.items():
        scores, tests = [], []
        for model in [FULL] + variants:
            row, model_tests = score_model(model)
            if row is None:
                print(f"Chưa có kết quả của {model}")
                continue
            scores.append(row)
            tests += model_tests

        # mỗi bảng hai file: {group}_scores.csv, {group}_tests.csv
        for name, rows in [("scores", scores), ("tests", tests)]:
            table = pd.DataFrame(rows)
            table.to_csv(OUTPUT / f"{group}_{name}.csv", index=False, encoding="utf-8-sig")
            print(f"\n=== {group} {name} ===\n{table.to_string(index=False)}")
