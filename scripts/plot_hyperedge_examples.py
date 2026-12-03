# Illustrate Course vs User hyperedges on XuetangX and OULAD with a few hand-picked real enrollments,
# drawn in the style of docs/assets/hypergraph-neural-network-v9 (Course = blue ellipse,
# User = dashed orange hull, Self-loop = dotted ring).
# Three courses per dataset that share many learners. XuetangX: learners enrolled in all three
# courses (the User hyperedge cuts across every Course hyperedge). OULAD: almost every learner takes
# one course, only one learner links two courses.
#   python scripts/plot_hyperedge_examples.py

import collections
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, Polygon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "user_vs_course_hyperedges"

# name, features file, the three courses (short label), the learners drawn as User hyperedges
DATASETS = [
    ("XuetangX", ROOT / "data/processed/simple/x59_s1.npz",
     [("course-v1:TsinghuaX+10610224X+2017_T1", "TsinghuaX\n10610224X"),
      ("course-v1:TsinghuaX+10610183X_2015_T2+2015_T2", "TsinghuaX\n10610183X"),
      ("course-v1:TsinghuaX+10620204X+2016_T2", "TsinghuaX\n10620204X")],
     None),
    ("OULAD", ROOT / "data/processed/oulad/x55_s1.npz",
     [("CCC_2014B", "CCC\n2014B"), ("CCC_2014J", "CCC\n2014J"), ("EEE_2014B", "EEE\n2014B")],
     None),
]
ROWS = 5                 # enrollments drawn per course
SEED = 1

INK, INK2 = "#191919", "#555555"
NODE = "#2b2b2b"
COURSE_FILL, COURSE_EDGE = "#dde5f0", "#2a4d9b"
USER_FILL, USER_EDGE = "#f9d9bf", "#ec8a3c"
COL_X = (-2.3, 0.0, 2.3)
ROW_Y = np.linspace(1.9, -1.9, ROWS)
PAD = 0.3


def fmt(value, digits=1):
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def convex_hull(points):
    points = sorted(set(map(tuple, np.round(points, 6))))
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def rounded_hull(nodes, pad):
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    ring = np.c_[np.cos(angles), np.sin(angles)] * pad
    return convex_hull(np.concatenate([np.asarray(p) + ring for p in nodes]))


def draw_node(ax, xy, dropout):
    ax.add_patch(Circle(xy, 0.2, fc="none", ec="#8a8a8a", lw=0.8, ls=(0, (1, 1.5)), zorder=6))
    ax.add_patch(Circle(xy, 0.12, fc=NODE if dropout else "white", ec=NODE, lw=1.3, zorder=7))


# Choose the learners: rows of User hyperedges first, the other cells get single-course learners
def pick(user, course, label, course_ids, rng):
    per_user = collections.Counter(user)
    in_courses = collections.defaultdict(dict)
    for i in np.flatnonzero(np.isin(course, course_ids)):
        in_courses[user[i]][course[i]] = i
    # Learners whose every enrollment is in these courses, so the drawn hull is the whole hyperedge,
    # and with one label across them (the cross-course consistency the User hyperedge carries)
    spanning = {}
    for u, enrolled in in_courses.items():
        consistent = len({int(label[i]) for i in enrolled.values()}) == 1
        if len(enrolled) >= 2 and per_user[u] == len(enrolled) and consistent:
            y = int(label[next(iter(enrolled.values()))])
            spanning.setdefault((len(enrolled), y), []).append(u)
    alone = {c: [u for u, e in in_courses.items() if per_user[u] == 1 and c in e]
             for c in course_ids}
    return in_courses, spanning, alone


def draw(ax, name, path, courses, rng):
    data = np.load(path)
    user, course, label = data["user_id"], data["course_id"], data["label"]
    course_ids = [c for c, _ in courses]
    in_courses, spanning, alone = pick(user, course, label, course_ids, rng)

    # XuetangX: three learners in all three courses + one in two; OULAD: one learner in two
    # XuetangX: the one learner who dropped all three courses (these Tsinghua courses keep most
    # learners), two who completed all three, and one in two courses; OULAD: one learner in two
    def two():
        for y in (1, 0):
            pool = [u for u in spanning.get((2, y), []) if set(in_courses[u]) == set(course_ids[:2])]
            if pool:
                return rng.choice(pool)
    if name == "XuetangX":
        users = [spanning[(3, 1)][0]] + list(rng.choice(spanning[(3, 0)], 2, replace=False)) + [two()]
    else:
        users = [two()]

    grid = {}                                  # (row, col) -> enrollment index
    for row, u in enumerate(users):
        for c, i in in_courses[u].items():
            grid[(row, course_ids.index(c))] = i
    for col, c in enumerate(course_ids):
        lonely = list(rng.choice(alone[c], ROWS, replace=False))
        for row in range(ROWS):
            if (row, col) not in grid:
                grid[(row, col)] = in_courses[lonely.pop()][c]

    for col, (_, short) in enumerate(courses):
        e = dict(xy=(COL_X[col], 0), width=1.25, height=2 * 1.9 + 1.05)
        ax.add_patch(Ellipse(**e, fc=COURSE_FILL, ec="none", zorder=1))
        ax.add_patch(Ellipse(**e, fc="none", ec=COURSE_EDGE, lw=1.6, zorder=5))
        ax.text(COL_X[col], -2.75, short, ha="center", va="top", fontsize=8.5, color=INK,
                linespacing=1.2)

    for row, u in enumerate(users):
        points = [(COL_X[course_ids.index(c)], ROW_Y[row]) for c in in_courses[u]]
        hull = rounded_hull(points, PAD)
        ax.add_patch(Polygon(hull, closed=True, fc=USER_FILL, ec="none", alpha=0.75, zorder=3))
        ax.add_patch(Polygon(hull, closed=True, fc="none", ec=USER_EDGE, lw=1.4,
                             ls=(0, (4, 2.5)), zorder=8))
    for (row, col), i in grid.items():
        draw_node(ax, (COL_X[col], ROW_Y[row]), label[i] == 1)

    per_user = collections.Counter(user)
    in_user = np.mean([per_user[u] >= 2 for u in user])
    ax.set_title(name, fontsize=12.5, fontweight="bold", color=INK, pad=4)
    ax.text(0, -3.65, f"{fmt(in_user * 100)}% enrollment thuộc một siêu cạnh User",
            ha="center", va="top", fontsize=9, color=INK2)
    ax.set_xlim(-3.3, 3.3)
    ax.set_ylim(-4.1, 2.75)
    ax.set_aspect("equal")
    ax.axis("off")
    print(name, "users", [int(u) for u in users],
          {r: [int(label[in_courses[u][c]]) for c in in_courses[u]] for r, u in enumerate(users)})


def main():
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
    for ax, (name, path, courses, _) in zip(axes, DATASETS):
        draw(ax, name, path, courses, rng)

    handles = [
        Ellipse((0, 0), 1, 1, fc=COURSE_FILL, ec=COURSE_EDGE, lw=1.4, label="Course (C)"),
        Ellipse((0, 0), 1, 1, fc=USER_FILL, ec=USER_EDGE, lw=1.4, ls=(0, (4, 2.5)), label="User (U)"),
        Ellipse((0, 0), 1, 1, fc="none", ec="#8a8a8a", lw=0.9, ls=(0, (1, 1.5)), label="Self-loop (S)"),
        plt.Line2D([], [], ls="", marker="o", ms=7, mfc=NODE, mec=NODE, label="Enrollment bỏ học"),
        plt.Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec=NODE, mew=1.3,
                   label="Enrollment hoàn thành"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9,
               handlelength=2.2, handleheight=1.3, columnspacing=1.4)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.09, wspace=0.06)
    for ext in ("png", "pdf"):
        fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300, facecolor="white")
    print("saved", OUT.with_suffix(".png"))


if __name__ == "__main__":
    main()
