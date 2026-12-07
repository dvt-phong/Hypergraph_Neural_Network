# Settings of the HG-SDP v2 experiments (KeHoach_ThucNghiem_HG-SDP.md): models M1–M5 and baselines C1–C3.
# Course hyperedges only, W = I, no self-loop. Data, split and hypergraph come from src/hgsdp_one_group,
# imported unchanged (this folder never edits it). M0 is the config "full" of src/hgsdp_one_group, rerun with
# its own train.py into the same output folder.

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ONE_GROUP = ROOT / "src" / "hgsdp_one_group"
if str(ONE_GROUP) not in sys.path:
    sys.path.append(str(ONE_GROUP))      # after this folder: modules here are found first

import config as one_group_config        # noqa: E402  (src/hgsdp_one_group/config.py)

OUTPUTS = ROOT / "outputs" / "hgsdp_v2"
DATASETS = one_group_config.DATASETS     # XuetangX x59, OULAD x55 (log + z-score on the train rows)
SEEDS = one_group_config.SEEDS           # 1, 11, 111, 1111, 11111

DEFAULT = {
    "hidden_dim": 128,
    "dropout": 0.3,
    "mlp_layers": 2,          # MLP of C1–C3 (as the MLP branch of M0)
    "course_embedding": 16,   # C1: dimension of the learned course-id embedding
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "epochs": 1000,
    "patience": 200,          # stop after this many epochs without a better validation AUC
    "clip_norm": 5.0,
    "threshold": 0.5,
}

# Model name -> what differs from DEFAULT. Batch 1: M1, C1, C2, M5_base.
MODELS = {
    "M1": {"model": "m1"},                # HGNN 1 layer on Course, no MLP: expected degenerate
    "C1": {"model": "c1"},                # MLP on [x ‖ emb(course)]
    "C2": {"model": "c2"},                # MLP on [x ‖ mean x of the course]
    "M5_base": {"model": "m5_base"},      # learner nodes, Course hyperedges, one logit per (learner, course)
}

# M0 is run by src/hgsdp_one_group/train.py, its files are named after its config.
FILE_NAME = {"M0": "full"}


def file_name(model):
    return FILE_NAME.get(model, model)


def settings_of(model):
    if model not in MODELS:
        raise SystemExit(f"unknown model {model}; choose from {list(MODELS)}")
    return dict(DEFAULT, **MODELS[model])
