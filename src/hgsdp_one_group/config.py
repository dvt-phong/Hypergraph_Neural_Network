# Config of HG-SDP with one hyperedge group (Course, Object or User), W = I, no self-loop.
# Reads the features of the existing pipelines unchanged:
#   XuetangX: src/3_features.py               -> data/processed/simple/x59_s{seed}.npz
#   OULAD:    baseline/new_dataset/OULAD/3_features.py -> data/processed/oulad/x55_s{seed}.npz
# X there is log(1 + count), then z-scored with the mean and std of the train rows of the seed.

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs" / "one_group"
GROUPS = ("course", "object", "user")
# Family order of hypergraph.npz written by step 4 of the existing pipelines (src/4_hypergraph.py).
OLD_EDGE_FAMILIES = ("course", "object", "user", "self_loop")


# Output folder of one group: outputs/one_group (Course), outputs/one_group_<group> (Object, User).
def output_dir(group):
    if group == "course":
        return OUTPUTS
    return OUTPUTS.parent / f"one_group_{group}"


DATASETS = {
    "xuetangx": {"dir": ROOT / "data" / "processed" / "simple", "file": "x59_s{seed}.npz"},
    "oulad": {"dir": ROOT / "data" / "processed" / "oulad", "file": "x55_s{seed}.npz"},
}
SEEDS = (1, 11, 111, 1111, 11111)

DEFAULT = {
    "use_hgnn": True,
    "use_mlp": True,
    "use_hp": False,        # high-pass branch MLP_H(Δ·X) (ACM version A)
    "hgnn_layers": 2,
    "mlp_layers": 2,
    "hidden_dim": 128,
    "dropout": 0.3,
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "epochs": 1000,
    "patience": 200,        # stop after this many epochs without a better validation AUC
    "eval_every": 1,
    "clip_norm": 5.0,       # ‖g‖ ≤ 5
    "threshold": 0.5,       # p ≥ 0.5 -> predicted dropout
}

# Config name -> what differs from DEFAULT.
CONFIGS = {
    # Experiment A: main model and ablation
    "full": {},
    "wo_hgnn": {"use_hgnn": False},
    "wo_mlp": {"use_mlp": False},
    # Experiment B: sensitivity of the full model, one hyperparameter at a time
    "full_hgnn1": {"hgnn_layers": 1},
    "full_hgnn3": {"hgnn_layers": 3},
    "full_dh32": {"hidden_dim": 32},
    "full_dh64": {"hidden_dim": 64},
    "full_dh256": {"hidden_dim": 256},
    "full_do0.1": {"dropout": 0.1},
    "full_do0.5": {"dropout": 0.5},
    "full_mlp1": {"mlp_layers": 1},
    "full_mlp3": {"mlp_layers": 3},
    # ACM version A: low-pass (HGNN) + high-pass (MLP_H on Δ·X) + identity (MLP), joined at the end
    "acm_a": {"use_hp": True},
    "acm_a_wo_l": {"use_hp": True, "use_hgnn": False},
    "acm_a_wo_i": {"use_hp": True, "use_mlp": False},
}
GROUP_A = ("full", "wo_hgnn", "wo_mlp")
GROUP_ACM = ("acm_a", "acm_a_wo_l", "acm_a_wo_i")     # compared with full (= ACM w/o H)
GROUP_B = ("full_hgnn1", "full_hgnn3", "full_dh32", "full_dh64", "full_dh256",
           "full_do0.1", "full_do0.5", "full_mlp1", "full_mlp3")

# Sensitivity table: hyperparameter -> its values, in order; the default value comes from "full".
SENSITIVITY = {
    "hgnn_layers": (1, 2, 3),
    "hidden_dim": (32, 64, 128, 256),
    "dropout": (0.1, 0.3, 0.5),
    "mlp_layers": (1, 2, 3),
}


# Settings of one config: DEFAULT with the config's changes.
def settings_of(config_name):
    if config_name not in CONFIGS:
        raise SystemExit(f"unknown config {config_name}; choose from {list(CONFIGS)}")
    settings = dict(DEFAULT)
    settings.update(CONFIGS[config_name])
    return settings


# Config name of one sensitivity value ("full" for the default value).
def sensitivity_config(name, value):
    if value == DEFAULT[name]:
        return "full"
    for config_name in GROUP_B:
        if CONFIGS[config_name] == {name: value}:
            return config_name
    raise KeyError(f"no config for {name}={value}")
