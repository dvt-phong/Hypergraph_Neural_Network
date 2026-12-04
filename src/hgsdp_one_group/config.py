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
    "use_lp": False,        # low-pass input branch MLP(G·X) (diagnostic of ACM step 0)
    "model": "hgsdp",       # "hgsdp": branches joined at the end; "acm_b": adaptive filterbank encoder
    # ACM version B (model "acm_b") only:
    "acm_layers": 2,
    "channels": "LHI",      # L = low-pass G, H = high-pass Δ = I − G, I = identity
    "temperature": 3.0,     # T of the softmax over the channels
    "fixed_alpha": False,   # True: α = 1/k for the k channels, no learned mixing
    "aux_lambda": 0.0,      # λ of the per-channel auxiliary losses on the last layer (0 = off)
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
    # ACM step 0, diagnostic: one MLP on one filtered input (MLP(X) is wo_hgnn)
    "mlp_dx": {"use_hgnn": False, "use_mlp": False, "use_hp": True},     # MLP(Δ·X)
    "mlp_gx": {"use_hgnn": False, "use_mlp": False, "use_lp": True},     # MLP(G·X)
}
# acm_b replaces both branches: the identity channel takes the place of the MLP branch.
ACM_B = {"model": "acm_b", "use_hgnn": False, "use_mlp": False}
CONFIGS.update({
    # ACM version B: 2 adaptive filterbank layers (L, H, I mixed per node), then Linear + σ
    "acm_b": dict(ACM_B),
    "acm_b_wo_h": dict(ACM_B, channels="LI"),
    "acm_b_wo_l": dict(ACM_B, channels="HI"),
    "acm_b_wo_i": dict(ACM_B, channels="LH"),
    "acm_b_fixed": dict(ACM_B, fixed_alpha=True),                       # α = 1/3, not learned
    "acm_b_mlp": dict(ACM_B, use_mlp=True),                             # + MLP(X) branch joined at the end
    "acm_b_aux": dict(ACM_B, aux_lambda=0.1),                           # + per-channel auxiliary losses
    # sensitivity of acm_b, one hyperparameter at a time
    "acm_b_t1": dict(ACM_B, temperature=1.0),
    "acm_b_t5": dict(ACM_B, temperature=5.0),
    "acm_b_t10": dict(ACM_B, temperature=10.0),
    "acm_b_l1": dict(ACM_B, acm_layers=1),
    "acm_b_l3": dict(ACM_B, acm_layers=3),
    "acm_b_dh32": dict(ACM_B, hidden_dim=32),
    "acm_b_dh64": dict(ACM_B, hidden_dim=64),
    "acm_b_dh256": dict(ACM_B, hidden_dim=256),
    "acm_b_do0.1": dict(ACM_B, dropout=0.1),
    "acm_b_do0.5": dict(ACM_B, dropout=0.5),
})
GROUP_A = ("full", "wo_hgnn", "wo_mlp")
GROUP_ACM = ("acm_a", "acm_a_wo_l", "acm_a_wo_i")     # compared with full (= ACM w/o H)
GROUP_ACM_DIAG = ("mlp_dx", "mlp_gx")
GROUP_ACM_B_ABL = ("acm_b_wo_h", "acm_b_wo_l", "acm_b_wo_i", "acm_b_fixed", "acm_b_mlp")
GROUP_B = ("full_hgnn1", "full_hgnn3", "full_dh32", "full_dh64", "full_dh256",
           "full_do0.1", "full_do0.5", "full_mlp1", "full_mlp3")
GROUP_ACM_B_SENS = ("acm_b_t1", "acm_b_t5", "acm_b_t10", "acm_b_l1", "acm_b_l3",
                    "acm_b_dh32", "acm_b_dh64", "acm_b_dh256", "acm_b_do0.1", "acm_b_do0.5")

# Sensitivity tables: hyperparameter -> its values, in order; the default value comes from the base.
SENSITIVITY = {
    "hgnn_layers": (1, 2, 3),
    "hidden_dim": (32, 64, 128, 256),
    "dropout": (0.1, 0.3, 0.5),
    "mlp_layers": (1, 2, 3),
}
SENSITIVITY_ACM_B = {
    "temperature": (1.0, 3.0, 5.0, 10.0),
    "acm_layers": (1, 2, 3),
    "hidden_dim": (32, 64, 128, 256),
    "dropout": (0.1, 0.3, 0.5),
}


# Settings of one config: DEFAULT with the config's changes.
def settings_of(config_name):
    if config_name not in CONFIGS:
        raise SystemExit(f"unknown config {config_name}; choose from {list(CONFIGS)}")
    settings = dict(DEFAULT)
    settings.update(CONFIGS[config_name])
    return settings


# Config name of one sensitivity value: the base config for its own value, otherwise the config of
# the group that differs from the base in this hyperparameter only.
def sensitivity_config(name, value, base="full", group=GROUP_B):
    base_settings = settings_of(base)
    if value == base_settings[name]:
        return base
    for config_name in group:
        if settings_of(config_name) == dict(base_settings, **{name: value}):
            return config_name
    raise KeyError(f"no config for {name}={value}")
