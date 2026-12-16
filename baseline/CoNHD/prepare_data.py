import heapq
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# cùng các file với src/hgsdp_v3/data.py (FILES)
FILES = {
    "xuetangx": ROOT / "data/processed/simple/x59_s{seed}.npz",
    "oulad": ROOT / "data/processed/oulad/x55_s{seed}.npz",
}
# CoNHD đọc <data_inputdir>/edge_dependent_node_classification/<tên>/, WHATsNet đọc <inputdir>/<tên>/
OUTPUT = ROOT / "data/processed/enc/edge_dependent_node_classification"

SPLIT = {"train": 0, "validation": 1, "test": 2}


def h_times(x, user, course, n_course):
    # (Hᵀx)_e = Σ_{v∈e} x_v, rồi (H y)_v = Σ_{e∋v} y_e
    y = np.bincount(course, weights=x[user], minlength=n_course)
    return np.bincount(user, weights=y[course], minlength=len(x))


def clique_times(x, user, course, n_course, degree):
    # A = H Hᵀ − D: A[v,u] = số khóa chung của v và u (clique có trọng số, không có khuyên)
    return h_times(x, user, course, n_course) - degree * x


def pagerank(user, course, n_user, n_course, degree, alpha=0.85, tol=1e-6):
    # như networkx.pagerank trên clique có trọng số: x ← α·A(x/s) + (α·Σ_{s=0} x + 1 − α)/n
    strength = clique_times(np.ones(n_user), user, course, n_course, degree)
    dangling = strength == 0
    x = np.full(n_user, 1.0 / n_user)
    for _ in range(1000):
        last = x
        x = alpha * clique_times(np.where(dangling, 0, last / np.maximum(strength, 1e-300)), user, course, n_course, degree)
        x = x + (alpha * last[dangling].sum() + 1 - alpha) / n_user
        if np.abs(x - last).sum() < n_user * tol:
            break
    return x


def eigenvector(user, course, n_user, n_course, degree, tol=1e-6):
    # như networkx.eigenvector_centrality: x ← (A + I)x, chuẩn hóa ‖x‖₂ = 1
    # (khác bản gốc: dùng clique có trọng số, vì clique nhị phân có 3,3·10⁸ phần tử trên XuetangX)
    x = np.full(n_user, 1.0 / n_user)
    for _ in range(1000):
        last = x
        x = last + clique_times(last, user, course, n_course, degree)
        x = x / np.linalg.norm(x)
        if np.abs(x - last).sum() < n_user * tol:
            break
    return x


def kcore(user, course, n_user, n_course, degree):
    # bóc dần đỉnh bậc nhỏ nhất; bỏ một đỉnh thì bỏ mọi siêu cạnh chứa nó (như cal_kcore của tác giả)
    members = [[] for _ in range(n_course)]
    for v, e in zip(user, course):
        members[e].append(v)
    courses_of = [[] for _ in range(n_user)]
    for v, e in zip(user, course):
        courses_of[v].append(e)

    current = degree.astype(np.int64).copy()
    core = np.zeros(n_user, dtype=np.int64)
    done = np.zeros(n_user, dtype=bool)
    removed = np.zeros(n_course, dtype=bool)
    heap = [(current[v], v) for v in range(n_user)]
    heapq.heapify(heap)
    k = 0
    while heap:
        d, v = heapq.heappop(heap)
        if done[v] or d != current[v]:
            continue
        # core(v) = max(k, bậc hiện tại)
        k = max(k, d)
        core[v] = k
        done[v] = True
        for e in courses_of[v]:
            if removed[e]:
                continue
            removed[e] = True
            for u in members[e]:
                if not done[u]:
                    current[u] -= 1
                    heapq.heappush(heap, (current[u], u))
    return core


def write_centrality(folder, name, values):
    lines = ["node\t" + name] + [f"{v}\t{value:.17g}" for v, value in enumerate(values)]
    text = "\n".join(lines) + "\n"
    # CoNHD đọc <name>_nodecentrality.txt, WHATsNet đọc <name>_nodecentrality_0.txt (--k 0)
    (folder / f"{name}_nodecentrality.txt").write_text(text)
    (folder / f"{name}_nodecentrality_0.txt").write_text(text)


def prepare(dataset, seed):
    file = np.load(str(FILES[dataset]).format(seed=seed), allow_pickle=True)
    folder = OUTPUT / f"{dataset}_s{seed}"
    folder.mkdir(parents=True, exist_ok=True)

    # v = số thứ tự người học, e = số thứ tự khóa học của từng lượt đăng ký
    user = np.unique(file["user_id"], return_inverse=True)[1]
    course = np.unique(file["course_id"], return_inverse=True)[1]
    n_user, n_course = user.max() + 1, course.max() + 1

    # thứ tự cặp = khóa 0 (các người học theo thứ tự dòng), khóa 1, ... = thứ tự cạnh trong đồ thị DGL
    order = np.lexsort((np.arange(len(course)), course))
    user, course = user[order], course[order]
    x = file["X"][order].astype(np.float32)
    label = file["label"][order].astype(np.int64)
    split = np.array([SPLIT[s] for s in file["split"][order]], dtype=np.int64)
    enroll = file["enroll_id"][order].astype(np.int64)

    # hypergraph.txt: dòng e = các người học của khóa e; hypergraph_pos.txt: nhãn bỏ học của từng cặp
    start = np.searchsorted(course, np.arange(n_course + 1))
    with open(folder / "hypergraph.txt", "w") as f_graph, open(folder / "hypergraph_pos.txt", "w") as f_label:
        for e in range(n_course):
            rows = slice(start[e], start[e + 1])
            f_graph.write("\t".join(map(str, user[rows])) + "\n")
            f_label.write("\t".join(map(str, label[rows])) + "\n")

    # không chia theo siêu cạnh: file valid rỗng (code tác giả bắt buộc có file); chia theo cặp ở pair_split.npy
    for name in ["valid_hindex.txt", "valid_hindex_0.txt"]:
        (folder / name).write_text("")

    # x_{v,e}, nhãn, tập (0 train, 1 validation, 2 test), enroll_id của từng cặp
    np.save(folder / "pair_x.npy", x)
    np.save(folder / "pair_label.npy", label)
    np.save(folder / "pair_split.npy", split)
    np.save(folder / "pair_enroll.npy", enroll)

    # đặc trưng đỉnh cho WHATsNet: x̄_v = trung bình x_{v,e} trên các khóa của v
    degree = np.bincount(user, minlength=n_user).astype(np.float64)
    node_x = np.zeros((n_user, x.shape[1]))
    np.add.at(node_x, user, x)
    np.save(folder / "node_x.npy", (node_x / degree[:, None]).astype(np.float32))

    # 4 độ trung tâm cho OrderPE: bậc, k-core, PageRank, eigenvector
    write_centrality(folder, "degree", degree)
    write_centrality(folder, "kcore", kcore(user, course, n_user, n_course, degree))
    write_centrality(folder, "pagerank", pagerank(user, course, n_user, n_course, degree))
    write_centrality(folder, "eigenvec", eigenvector(user, course, n_user, n_course, degree))

    print(f"{folder}: {len(x)} cặp, {n_user} người học, {n_course} khóa, "
          f"train/validation/test = {np.bincount(split).tolist()}", flush=True)


if __name__ == "__main__":
    # python baseline/CoNHD/prepare_data.py <xuetangx|oulad> <seed> ...
    sys.stdout.reconfigure(encoding="utf-8")
    dataset = sys.argv[1]
    for seed in sys.argv[2:]:
        prepare(dataset, int(seed))
