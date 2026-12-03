# 0. Setting hyperparameter and config paramater

from pathlib import Path


# Project paths and experiment seeds.
# Seed s splits every labeled enrollment into train / validation / test and initialises the model.
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "xuetangx"
PROCESSED = ROOT / "data" / "processed" / "simple"
OUTPUTS = ROOT / "outputs"
SEEDS = (1, 11, 111, 1111, 11111)


# Used by 1_download.py.
DOWNLOAD_FILES = {
    "prediction_data.tar.gz":
        "https://lfs.aminer.cn/misc/moocdata/data/prediction_data.tar.gz",
    "course_info.csv":
        "https://lfs.aminer.cn/misc/moocdata/data/course_info.csv",
}


# Used by 2_preprocess.py.
SPLITS = ("train", "validation", "test")
# Every labeled enrollment (official train + official test) -> 60% train, 10% validation, 30% test,
# stratified by label, with the seed (as DP-SCL).
TRAIN_RATIO = 0.60
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.30
OBSERVATION_DAYS = 35
ACTION_GROUPS = {
    "video": (
        "seek_video", "play_video", "pause_video", "stop_video", "load_video"
    ),
    "assignment": (
        "problem_get", "problem_check", "problem_save", "reset_problem",
        "problem_check_correct", "problem_check_incorrect",
    ),
    "forum": (
        "create_thread", "create_comment", "delete_thread", "delete_comment",
        "close_forum",
    ),
    "web_page": (
        "click_info", "click_courseware", "click_about", "click_forum",
        "click_progress", "close_courseware",
    ),
}
# All 22 actions in one tuple, group by group.
action_list = []
for group_name in ACTION_GROUPS:
    for action in ACTION_GROUPS[group_name]:
        action_list.append(action)
ACTIONS = tuple(action_list)
TRUTH_FILES = ("train_truth.csv", "test_truth.csv")
LOG_FILES = ("train_log.csv", "test_log.csv")
MISSING_VALUES = ("", "na", "n/a", "none", "null", "no data", "-")


# Used by 3_features.py
# X59 = [35 daily event counts | total events | distinct objects | 22 action counts]
DAY_FEATURE_COUNT = OBSERVATION_DAYS
TOTAL_EVENTS_INDEX = DAY_FEATURE_COUNT                 # events in days 0–34
OBJECT_COUNT_INDEX = TOTAL_EVENTS_INDEX + 1            # distinct objects used in days 0–34
ACTION_FEATURE_START = OBJECT_COUNT_INDEX + 1
ACTION_FEATURE_COUNT = len(ACTIONS)
FEATURE_COUNT = ACTION_FEATURE_START + ACTION_FEATURE_COUNT   # 59


# Used by 4_hypergraph.py and 6_hgnn.py.
OBJECT_ACTIONS = {}
for group_name in ACTION_GROUPS:
    if group_name == "web_page":
        continue
    for action in ACTION_GROUPS[group_name]:
        OBJECT_ACTIONS[action] = group_name
# Hyperedge families. Every node also gets one self-loop hyperedge when the graph is loaded.
EDGE_FAMILIES = ("course", "object", "user", "self_loop")


# Used by 9_train.py and 10_summary.py
def scenario(description, families=EDGE_FAMILIES, hgnn_layers=2, use_mlp=True, learn_w=True,
             use_hgnn=True, shuffle=False, causal_user=False):
    return {"description": description, "families": tuple(families),
            "hgnn_layers": hgnn_layers, "use_mlp": use_mlp, "learn_w": learn_w,
            "use_hgnn": use_hgnn, "shuffle": shuffle, "causal_user": causal_user}


SCENARIOS = {
    "M":  scenario("Mô hình chính: Course + Object + User + self-loop, HGNN 2 layer, có MLP"),
    "A1": scenario("M bỏ Course", families=("object", "user", "self_loop")),
    "A2": scenario("M bỏ Object", families=("course", "user", "self_loop")),
    "A3": scenario("M bỏ User", families=("course", "object", "self_loop")),
    "A4": scenario("M bỏ self-loop", families=("course", "object", "user")),
    "W1": scenario("M không học W (W = I cố định, như HGNN gốc)", learn_w=False),
    "L1": scenario("M với HGNN 1 layer", hgnn_layers=1),
    "H":  scenario("M bỏ nhánh MLP, chỉ còn hypergraph", use_mlp=False),
    "A4H": scenario("M bỏ cả self-loop lẫn nhánh MLP (ô thứ 4 của thiết kế 2×2 với M, A4, H)",
                    families=("course", "object", "user"), use_mlp=False),
    "P0": scenario("MLP-only: bỏ nhánh HGNN, chỉ còn nhánh MLP", families=(), hgnn_layers=0,
                   learn_w=False, use_hgnn=False),
    "S1": scenario("M với H xáo trộn: hoán vị thành viên trong từng họ, giữ kích thước siêu cạnh",
                   shuffle=True),
    "C1": scenario("Chỉ Course (+ self-loop)", families=("course", "self_loop")),
    "O1": scenario("Chỉ Object (+ self-loop)", families=("object", "self_loop")),
    "U1": scenario("Chỉ User (+ self-loop)", families=("user", "self_loop")),
    "L3": scenario("M với HGNN 3 layer", hgnn_layers=3),
    "UC": scenario("M với User nhân quả: node v chỉ nhận từ enrollment cùng người học có "
                   "start ≤ start(v) (δ = 0, có hướng)", causal_user=True),
    # Optional, not part of "all": no neighbours at all (G = I, the HGNN branch becomes an MLP).
    "X1": scenario("Tùy chọn: chỉ self-loop, không có hàng xóm", families=("self_loop",)),
}

SCENARIOS_ALL = ("M", "A1", "A2", "A3", "A4", "W1", "L1", "H")


# Used by 9_train.py.
THRESHOLD = 0.5  # p >= 0.5 -> predicted dropout
TRAIN = {
    "hidden_dim": 128,
    "dropout": 0.3,
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "family_weight_lr": 0.05,
    "epochs": 1000,
    "eval_every": 1,
    "patience": 200,
}
