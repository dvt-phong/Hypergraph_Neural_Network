# Figure 2: structure and informativeness of the hyperedge families on XuetangX and OULAD.
# (a) Number of enrollments per learner (= size of the User hyperedge), share of learners per bin.
# (b) Dumbbell: AUC of the leave-one-out mean dropout label of the other enrollments sharing a
#     hyperedge of one family, on the seed-1 training set only, with the coverage of the family.
# Data analysis only: nothing here is fed to a model.
#   python scripts/plot_hyperedge_informativeness.py            (Vietnamese labels)
#   python scripts/plot_hyperedge_informativeness.py --lang en  (English labels)

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "hyperedge_informativeness"
SEED = 1
FAMILIES = {"course": 0, "object": 1, "user": 2}      # config.EDGE_FAMILIES order
DATASETS = [
    ("XuetangX", ROOT / "data/processed/simple", f"x59_s{SEED}.npz"),
    ("OULAD", ROOT / "data/processed/oulad", f"x55_s{SEED}.npz"),
]
BOOTSTRAP = 1000

# Colours of Figure 1 (docs/assets/hypergraph-neural-network-v9.drawio)
COLOR = {"course": "#2f5fa7", "object": "#2e7d32", "user": "#e07b1a"}
FILL = {"course": "#dde4ec", "object": "#d5e8d4", "user": "#fbdfc2"}
INK, INK2, GRID = "#1a1a1a", "#555555", "#e6e6e6"

TEXT = {
    "vi": {
        "bins": ["1", "2", "3", "4", "≥5"],
        "a_title": "(a) Số enrollment của mỗi người học",
        "a_x": "Số enrollment của một người học (kích thước siêu cạnh User)",
        "a_note": "người học có 1 enrollment không tạo siêu cạnh User",
        "a_y": "Tỉ lệ người học (%)",
        "b_title": "(b) Độ thông tin của mỗi nhóm siêu cạnh",
        "b_x": "AUC từ nhãn của các enrollment cùng siêu cạnh",
        "random": "đoán ngẫu nhiên",
        "cover": "phủ",
        "family": {"user": "User", "course": "Course", "object": "Object"},
        "xu": "XuetangX (tròn, nền đặc)", "ou": "OULAD (vuông, vân sọc)",
        "dec": ".",                  # the paper uses a decimal point in both languages
    },
    "en": {
        "bins": ["1", "2", "3", "4", "≥5"],
        "a_title": "(a) Enrollments per learner",
        "a_x": "Enrollments of one learner (size of the User hyperedge)",
        "a_note": "learners with one enrollment form no User hyperedge",
        "a_y": "Learners (%)",
        "b_title": "(b) Informativeness of each hyperedge family",
        "b_x": "AUC from the labels of the enrollments in the same hyperedge",
        "random": "random guess",
        "cover": "cov.",
        "family": {"user": "User", "course": "Course", "object": "Object"},
        "xu": "XuetangX (circle, solid)", "ou": "OULAD (square, hatched)",
        "dec": ".",
    },
}


def rankdata(x):
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    _, first, counts = np.unique(sorted_x, return_index=True, return_counts=True)
    avg = first + (counts + 1) / 2.0                 # average 1-based rank of each tie group
    ranks = np.empty(len(x))
    ranks[order] = np.repeat(avg, counts)
    return ranks


def auc(score, label):
    pos = label == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    ranks = rankdata(score)
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def bootstrap_ci(score, label, rng):
    n = len(score)
    values = []
    for _ in range(BOOTSTRAP):
        i = rng.integers(0, n, n)
        if 0 < label[i].sum() < n:
            values.append(auc(score[i], label[i]))
    return np.percentile(values, [2.5, 97.5])


# Leave-one-out neighbour mean on the training nodes, for one family.
# A neighbour is another training node sharing at least one hyperedge of the family (union).
# Course and User: every node is in at most one hyperedge, so it is a group sum.
# Object: hyperedges never cross courses, so the union is computed course by course.
def neighbour_mean(members, train, label, course):
    node, edge = members
    n = len(label)
    y = label.astype(np.float64)
    count = np.zeros(n)
    total = np.zeros(n)
    keep = train[node]                               # memberships of training nodes
    node, edge = node[keep], edge[keep]
    if len(np.unique(node)) == len(node):            # one hyperedge per node
        size = np.bincount(edge)
        pos = np.bincount(edge, weights=y[node])
        count[node] = size[edge] - 1
        total[node] = pos[edge] - y[node]
    else:
        for c in np.unique(course[node]):
            m = course[node] == c
            nodes_c, rows = np.unique(node[m], return_inverse=True)
            edges_c, cols = np.unique(edge[m], return_inverse=True)
            B = np.zeros((len(nodes_c), len(edges_c)), dtype=np.float32)
            B[rows, cols] = 1.0
            yc = y[nodes_c]
            for start in range(0, len(nodes_c), 2000):
                A = (B[start:start + 2000] @ B.T) > 0          # shares >= 1 object
                idx = nodes_c[start:start + 2000]
                count[idx] = A.sum(1) - 1
                total[idx] = A @ yc - yc[start:start + 2000]
    ok = train & (count > 0)
    mean = np.full(n, np.nan)
    mean[ok] = total[ok] / count[ok]
    return mean, ok


def analyse(name, folder, x_file, rng):
    data = np.load(folder / x_file)
    user, label, split, course = data["user_id"], data["label"].astype(int), data["split"], data["course_id"]
    hg = np.load(folder / "hypergraph.npz")
    n = int(hg["num_nodes"])
    assert n == len(label)
    node, edge, fam = hg["node_ids"], hg["edge_ids"], hg["edge_family"]

    # (a) enrollments per learner
    _, per_user = np.unique(user, return_counts=True)
    binned = np.minimum(per_user, 5)
    share = [float(np.mean(binned == k) * 100) for k in range(1, 6)]
    stats = {"learners": int(len(per_user)), "enrollments": n,
             "learner_share_pct": share,
             "learners_ge2_pct": float(np.mean(per_user >= 2) * 100),
             "enrollments_in_user_edge_pct": float(np.mean(per_user[np.unique(user, return_inverse=True)[1]] >= 2) * 100),
             "families": {}}

    train = split == "train"
    stats["train_nodes"] = int(train.sum())
    stats["train_dropout_pct"] = float(label[train].mean() * 100)
    for family, code in FAMILIES.items():
        keep = fam[edge] == code
        edges, col = np.unique(edge[keep], return_inverse=True)
        covered = np.zeros(n, dtype=bool)
        covered[node[keep]] = True
        mean, ok = neighbour_mean((node[keep], col), train, label, course)
        s, y = mean[ok], label[ok]
        a = auc(s, y)
        lo, hi = bootstrap_ci(s, y, rng)
        stats["families"][family] = {
            "hyperedges": int(len(edges)),
            "coverage_pct": float(covered.mean() * 100),
            "auc": float(a), "auc_ci95": [float(lo), float(hi)],
            "n_auc": int(ok.sum()), "n_auc_pct_of_train": float(ok.sum() / train.sum() * 100),
            "n_auc_dropouts": int(y.sum()),
        }
        print(f"{name:9s} {family:7s} edges={len(edges):6d} cover={covered.mean()*100:5.1f}% "
              f"AUC={a:.3f} [{lo:.3f},{hi:.3f}] n={ok.sum()} ({ok.sum()/train.sum()*100:.1f}% of train)")
        if family == "user":
            # Does the User signal go beyond the course? AUC of the User score among enrollments of
            # the same course, pooled over courses with weight = positive x negative pairs.
            num = den = 0.0
            for c in np.unique(course[ok]):
                m = ok & (course == c)
                p_, n_ = label[m].sum(), (1 - label[m]).sum()
                if p_ and n_:
                    num += auc(mean[m], label[m]) * p_ * n_
                    den += p_ * n_
            stats["families"][family]["auc_within_course"] = float(num / den)
            print(f"{name:9s} user    within-course AUC={num / den:.3f}")
    print(f"{name:9s} learners={len(per_user)} >=2: {stats['learners_ge2_pct']:.1f}% learners, "
          f"{stats['enrollments_in_user_edge_pct']:.1f}% enrollments; share={np.round(share, 1)}")
    return stats


def fmt(x, digits, dec):
    return f"{x:.{digits}f}".replace(".", dec)


def plot(results, lang):
    T = TEXT[lang]
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8.5, "pdf.fonttype": 42,
        "hatch.linewidth": 0.6, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.labelcolor": INK,
    })
    fig = plt.figure(figsize=(18 / 2.54, 6.5 / 2.54))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.25], left=0.065, right=0.985,
                          bottom=0.25, top=0.8, wspace=0.13)
    ax_a, ax_b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    xu, ou = results["XuetangX"], results["OULAD"]

    # (a) grouped bars, both in the User colour; XuetangX solid, OULAD hatched
    x = np.arange(5)
    w = 0.38
    for off, r, solid in ((-w / 2, xu, True), (w / 2, ou, False)):
        vals = r["learner_share_pct"]
        bars = ax_a.bar(x + off, vals, w, color=COLOR["user"] if solid else FILL["user"],
                        edgecolor=COLOR["user"], linewidth=0.7, hatch=None if solid else "/////",
                        zorder=3)
        for b, v in zip(bars, vals):
            txt = "<1" if 0 < v < 0.5 else f"{v:.0f}"
            ax_a.text(b.get_x() + b.get_width() / 2, v + 1.5, txt, ha="center",
                      va="bottom", fontsize=7.5, color=INK)
    ax_a.set_xticks(x, T["bins"])
    ax_a.set_ylim(0, 100)
    ax_a.set_ylabel(T["a_y"])
    ax_a.set_xlabel(T["a_x"], labelpad=2)
    ax_a.text(0.5, -0.255, T["a_note"], transform=ax_a.transAxes, ha="center", va="top",
              fontsize=7.5, color=INK2, style="italic")
    ax_a.set_title(T["a_title"], loc="left", fontsize=9, pad=4)

    # (b) dumbbell: rows User, Course, Object
    order = ["user", "course", "object"]
    rows = {f: i for i, f in enumerate(reversed(order))}
    all_auc = [r["families"][f]["auc"] for r in (xu, ou) for f in order]
    lo_x = min(0.45, min(all_auc) - 0.03)
    hi_x = max(all_auc) + 0.06
    ax_b.axvline(0.5, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax_b.text(0.507, len(order) - 0.45, T["random"], fontsize=7.5, color=INK2, ha="left",
              va="center", style="italic")
    for f in order:
        yrow = rows[f]
        a_x, a_o = xu["families"][f], ou["families"][f]
        ax_b.plot([a_x["auc"], a_o["auc"]], [yrow, yrow], color=COLOR[f], lw=1.0, alpha=0.45,
                  zorder=2)
        # 95% bootstrap interval of each point, drawn as a capped bar over the connector
        for d in (a_x, a_o):
            lo, hi = d["auc_ci95"]
            ax_b.errorbar(d["auc"], yrow, xerr=[[d["auc"] - lo], [hi - d["auc"]]], fmt="none",
                          ecolor=COLOR[f], elinewidth=1.3, capsize=3, capthick=1.0, zorder=3)
        ax_b.scatter(a_x["auc"], yrow, s=42, marker="o", color=COLOR[f], edgecolor=COLOR[f],
                     zorder=4)
        ax_b.scatter(a_o["auc"], yrow, s=40, marker="s", color=FILL[f], edgecolor=COLOR[f],
                     hatch="/////", linewidth=0.9, zorder=4)
        # labels: XuetangX above its point, OULAD below
        for d, dy in ((a_x, 0.3), (a_o, -0.3)):
            cov = d["coverage_pct"]
            cov = "100" if cov == 100 else fmt(cov, 1, T["dec"])      # share of ALL enrollments
            label = f"AUC {fmt(d['auc'], 2, T['dec'])} · {T['cover']} {cov}%"
            ax_b.text(d["auc"], yrow + dy, label, fontsize=7.2, ha="center", va="center",
                      color=INK)
    ax_b.set_yticks(list(rows.values()), [T["family"][f] for f in rows])
    for tick, f in zip(ax_b.get_yticklabels(), rows):
        tick.set_color(COLOR[f])
        tick.set_fontweight("bold")
    ax_b.set_ylim(-0.6, len(order) - 0.25)
    ax_b.set_xlim(lo_x, hi_x)
    ax_b.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: fmt(v, 2, T["dec"])))
    ax_b.set_xlabel(T["b_x"], labelpad=2)
    ax_b.set_title(T["b_title"], loc="left", fontsize=9, pad=4)

    for ax, grid_axis in ((ax_a, "y"), (ax_b, "x")):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis=grid_axis, color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5, width=0.6)
    ax_b.spines["left"].set_visible(False)
    ax_b.tick_params(axis="y", length=0)

    # one shared legend on top
    handles = [
        (Line2D([], [], marker="o", ls="none", markersize=6, color=INK2),
         Patch(facecolor=INK2, edgecolor=INK2)),
        Patch(facecolor="white", edgecolor=INK2, hatch="/////", label=T["ou"]),
        Patch(facecolor=COLOR["course"], edgecolor=COLOR["course"], label="Course"),
        Patch(facecolor=COLOR["user"], edgecolor=COLOR["user"], label="User"),
        Patch(facecolor=COLOR["object"], edgecolor=COLOR["object"], label="Object"),
    ]
    # square marker inside the OULAD entry
    handles[1] = (Line2D([], [], marker="s", ls="none", markersize=6, markerfacecolor="white",
                         markeredgecolor=INK2), Patch(facecolor="white", edgecolor=INK2,
                                                      hatch="/////"))
    from matplotlib.legend_handler import HandlerTuple
    labels = [T["xu"], T["ou"], "Course", "User", "Object"]
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.0), handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
               handlelength=2.2, columnspacing=1.6)
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=TEXT, default="vi")
    parser.add_argument("--reuse", action="store_true", help="read the saved JSON, plot only")
    args = parser.parse_args()
    stats_path = OUT.with_suffix(".json")
    if args.reuse and stats_path.exists():
        results = json.loads(stats_path.read_text(encoding="utf8"))
    else:
        rng = np.random.default_rng(SEED)
        results = {name: analyse(name, folder, f, rng) for name, folder, f in DATASETS}
        stats_path.write_text(json.dumps(results, indent=2), encoding="utf8")
    fig = plot(results, args.lang)
    suffix = "" if args.lang == "vi" else "_en"
    fig.savefig(f"{OUT}{suffix}.pdf")
    fig.savefig(f"{OUT}{suffix}.png", dpi=300)
    print("saved", f"{OUT}{suffix}.pdf")


if __name__ == "__main__":
    main()
