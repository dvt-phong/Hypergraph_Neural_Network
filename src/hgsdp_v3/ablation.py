import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# dùng lại cách đọc dự đoán và kiểm định DeLong của compare.py
sys.path.append(str(Path(__file__).resolve().parents[1] / "baselines_v3"))
from compare import delong, read_prediction
from data import OUTPUT, SEEDS, evaluate

FULL = "HG-SDP"
ABLATIONS = ["HG-SDP_noLearner", "HG-SDP_noCourse"]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    scores, tests = [], []
    for model in [FULL] + ABLATIONS:
        results, aucs_full, aucs_model = [], [], []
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

            # ΔAUC = AUC(HG-SDP) − AUC(ablation), p theo DeLong
            y, prob_full = full["y_true"].to_numpy(), full["prob"].to_numpy()
            delta, p = delong(y, prob_full, table["prob"].to_numpy())
            tests.append({"ablation": model, "seed": seed, "delta_auc": delta, "p": p, "test": "DeLong"})
            aucs_full.append(evaluate(y, prob_full)["auc"])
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
            tests.append({"ablation": model, "seed": "all", "delta_auc": np.mean(aucs_full) - np.mean(aucs_model),
                          "p": stats.ttest_rel(aucs_full, aucs_model).pvalue, "test": "paired t-test"})

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, rows in [("ablation_scores", scores), ("ablation_tests", tests)]:
        table = pd.DataFrame(rows)
        table.to_csv(OUTPUT / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(f"\n{table.to_string(index=False)}")
