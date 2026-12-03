# Self-loop × MLP: paired tests over seeds (TN1), the 2×2 interaction (TN2) and the test AUC by
# subgroup (TN4), from results.csv and predictions/ of src/9_train.py.
#   python scripts/selfloop_mlp_tests.py --results-dir outputs/ABLATION/xuetangx --data-dir data/processed/simple
#   python scripts/selfloop_mlp_tests.py --results-dir outputs/ABLATION/oulad --data-dir data/processed/oulad
# Cells of the 2×2: M (self-loop + MLP), A4 (no self-loop), H (no MLP), A4H (neither).

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

USER = 2          # config.EDGE_FAMILIES.index("user")
CELLS = ("M", "A4", "H", "A4H")


# Paired over seeds: mean ± std of (a − b), paired t-test (n − 1 dof).
def paired(table, a, b):
    both = table[[a, b]].dropna()
    diff = both[a] - both[b]
    if len(diff) == 0:
        return f"{a:>4} − {b:<4}: no common seed"
    if len(diff) == 1:
        return f"{a:>4} − {b:<4}: {diff.iloc[0]:+.4f} (n=1, no test)"
    t, p = stats.ttest_rel(both[a], both[b])
    return (f"{a:>4} − {b:<4}: {diff.mean():+.4f} ± {diff.std(ddof=1):.4f} (n={len(diff)}, "
            f"t={t:+.2f}, p={p:.3f}) per seed {np.round(diff.values, 4).tolist()}")


def main(results_dir, data_dir):
    runs = pd.read_csv(results_dir / "results.csv").drop_duplicates(["scenario", "seed"], keep="last")
    auc = runs.pivot(index="seed", columns="scenario", values="test_auc")

    print("== TN1: M − scenario, paired over seeds ==")
    for code in [c for c in auc.columns if c != "M"]:
        print(paired(auc, "M", code))

    print("\n== TN0: raw w_f = softplus(θ_f) at the best epoch (1.0 = initial value) ==")
    cols = ["scenario", "seed", "w_course", "w_object", "w_user", "w_self_loop"]
    print(runs[runs["scenario"].isin(CELLS)][cols].to_string(index=False))

    if all(c in auc.columns for c in CELLS):
        print("\n== TN2: 2×2, I = (M − A4) − (H − A4H) ==")
        inter = (auc["M"] - auc["A4"]) - (auc["H"] - auc["A4H"])
        print(f"mean AUC: " + ", ".join(f"{c}={auc[c].mean():.4f}" for c in CELLS))
        print(paired(auc, "H", "A4H") + "   <- self-loop effect without MLP")
        print(paired(auc, "A4", "A4H") + "   <- MLP effect without self-loop")
        inter = inter.dropna()
        if len(inter) < 2:
            print(f"I = {inter.mean():+.4f} (n={len(inter)}, no test)")
        else:
            t, p = stats.ttest_1samp(inter, 0.0)
            print(f"I = {inter.mean():+.4f} ± {inter.std(ddof=1):.4f} (t={t:+.2f}, p={p:.3f})")

    pred_dir = results_dir / "predictions"
    if not pred_dir.exists():
        return
    print("\n== TN4: test AUC by subgroup (mean over seeds) ==")
    with np.load(data_dir / "hypergraph.npz") as g:
        node, edge, fam = g["node_ids"], g["edge_ids"], g["edge_family"]
        n = int(g["num_nodes"])
    has_user = np.zeros(n, dtype=bool)
    has_user[node[fam[edge] == USER]] = True
    rows = []
    for path in sorted(pred_dir.glob("*_seed*.npz")):
        code, seed = path.stem.rsplit("_seed", 1)
        if code not in CELLS:
            continue
        with np.load(path) as b:
            group = has_user[b["node"]]
            for name, mask in (("all", np.ones_like(group)), ("User", group), ("no User", ~group)):
                rows.append({"scenario": code, "seed": int(seed), "group": name, "n": int(mask.sum()),
                             "auc": roc_auc_score(b["label"][mask], b["probability"][mask])})
    if rows:
        table = pd.DataFrame(rows).pivot_table(index=["group", "seed"], columns="scenario", values="auc")
        for name, part in table.groupby(level="group"):
            part = part.droplevel("group")
            print(f"-- {name}: " + ", ".join(f"{c}={part[c].mean():.4f}" for c in CELLS if c in part))
            for a, b in (("M", "A4"), ("H", "A4H"), ("M", "H"), ("A4", "A4H")):
                if a in part and b in part:
                    print("   " + paired(part, a, b))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True, help="folder of hypergraph.npz")
    arguments = parser.parse_args()
    main(arguments.results_dir, arguments.data_dir)
