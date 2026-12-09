# Settings of the HG-SDP v2 experiments (KeHoach_ThucNghiem_HG-SDP.md): models M1–M5 and baselines C1–C3.
# Course hyperedges only, W = I, no self-loop. Data, split and hypergraph come from src/hgsdp_one_group,
# imported unchanged (this folder never edits it). M0 is the config "full" of src/hgsdp_one_group, rerun with
# its own train.py into the same output folder (M0v2: the same model trained by this folder's train.py, used
# only on the learner split of batch 4, which the old train.py does not have).

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ONE_GROUP = ROOT / "src" / "hgsdp_one_group"
if str(ONE_GROUP) not in sys.path:
    sys.path.append(str(ONE_GROUP))      # after this folder: modules here are found first

import config as one_group_config        # noqa: E402  (src/hgsdp_one_group/config.py)

OUTPUTS = ROOT / "outputs" / "hgsdp_v2"
LEARNER_SPLIT = "learner_split"          # batch 4: <OUTPUTS>/learner_split/{runs,predictions}
DATASETS = one_group_config.DATASETS     # XuetangX x59, OULAD x55 (log + z-score on the train rows)
SEEDS = one_group_config.SEEDS           # 1, 11, 111, 1111, 11111
XUETANGX_COURSE_INFO = ROOT / "data" / "raw" / "xuetangx" / "course_info.csv"   # course start dates

DEFAULT = {
    "hidden_dim": 128,
    "dropout": 0.3,
    "mlp_layers": 2,          # MLP of C1–C3 (as the MLP branch of M0)
    "course_embedding": 16,   # C1: dimension of the learned course-id embedding
    "attention_dim": 64,      # d of the attention (M2, M4, M5)
    "prototypes": 4,          # K, prototypes per course (M2, M4)
    "cl_lambda": 0.0,         # λ of SupCon (0 = no contrastive loss)
    "cl_tau": 0.1,            # τ of SupCon
    "cl_projection": 64,      # projection head g: Linear(· -> 64) + L2 norm
    "cl_courses": 32,         # SupCon batch: courses per batch (OULAD: all 22) ...
    "cl_per_course": 64,      # ... and train enrollments per course, half of each label when possible
    "causal": False,          # M5, C3: learner context only from courses that start before or with this one
    "encoder_relu": False,    # M5_base: h = ReLU(x·W0 + b0) instead of x·W0 + b0 (M5_relu)
    "use_xtilde": True,       # C4: keep the block x̃ (mean of the course means of the other courses)
    "use_course": True,       # M5_base: q_e (course context) in z
    "use_learner": True,      # M5_base: p[v,−e] (learner context) in z
    "learner_q": True,        # M5_base: p[v,−e] averages [h[v,e'] ‖ q_e'] (False: h[v,e'] alone)
    "use_std": False,         # C4_std: + std of x in the course (std_e), advisor's list task 11
    "rewire": None,           # "course" / "user": degree-preserving rewiring of the memberships (rewire.py), task 4
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "epochs": 1000,
    "patience": 200,          # stop after this many epochs without a better validation AUC
    "clip_norm": 5.0,
    "threshold": 0.5,
}
CL = {"cl_lambda": 0.1}

# Model name -> what differs from DEFAULT.
MODELS = {
    # batch 1
    "M1": {"model": "m1"},                # HGNN 1 layer on Course, no MLP: expected degenerate
    "C1": {"model": "c1"},                # MLP on [x ‖ emb(course)]
    "C2": {"model": "c2"},                # MLP on [x ‖ mean x of the course]
    "M5_base": {"model": "m5_base"},      # learner nodes, Course hyperedges, one logit per (learner, course)
    # batch 2
    "M2": {"model": "m2"},                # M1 with receiver-side prototype attention
    "M3": dict(CL, model="m1"),           # M1 + SupCon
    "M4": dict(CL, model="m2"),           # M2 + SupCon
    "M5": dict(CL, model="m5"),           # M5_base + attention over the learner's other courses + SupCon
    "C3": {"model": "c3"},                # MLP on [x ‖ mean x of the course ‖ mean x of the other courses ‖ flag]
    # batch 4
    "M5_base_causal": {"model": "m5_base", "causal": True},
    "M5_causal": dict(CL, model="m5", causal=True),
    "M0v2": {"model": "m0"},              # M0 (hgsdp_one_group, config full) trained here: learner split only
    # batch 5 (advisor, 2026-12-08): is M5_base more than an MLP on precomputed means, and without future courses?
    "C4": {"model": "c4"},                # MLP equal to M5_base as a function class
    "C4_nox": {"model": "c4", "use_xtilde": False},                  # C4 without x̃ (C3 inputs, M5_base head)
    "M5_relu": {"model": "m5_base", "encoder_relu": True},           # nonlinear encoder
    "C3_causal": {"model": "c3", "causal": True},                    # C3 with the causal "other courses"
    # batch 6, ablation of M5_base (z = [h ‖ q_e ‖ p[v,−e]]), each against M5_base
    "M5_base_noP": {"model": "m5_base", "use_learner": False},                    # A1 z = [h ‖ q_e]
    "M5_base_noQ": {"model": "m5_base", "use_course": False, "learner_q": False},  # A2 z = [h ‖ mean h[v,e']]
    "M5_base_hOnly": {"model": "m5_base", "use_course": False, "use_learner": False},  # A3 z = h
    "M5_base_pNoQ": {"model": "m5_base", "learner_q": False},                     # A4 z = [h ‖ q_e ‖ mean h[v,e']]
    # batch 8 (advisor's list 2026-12-09, XuetangX only; LONG = 5000 epochs, patience 500, for runs that hit the
    # 1000-epoch cap)
    "M5_base_rwC": {"model": "m5_base", "rewire": "course"},       # task 4: courses shuffled among enrollments
    "M5_base_rwU": {"model": "m5_base", "rewire": "user"},         # task 4: learners shuffled among enrollments
    "C4_long": {"model": "c4", "epochs": 5000, "patience": 500},   # task 7: C4 run to convergence
    "M5_base_long": {"model": "m5_base", "epochs": 5000, "patience": 500},   # task 7: same budget for M5_base
    "C4_std_long": {"model": "c4", "use_std": True, "epochs": 5000, "patience": 500},   # task 11: C4 + std_e
}
ABLATION = {
    "M5_base_noP": "A1 without learner context p[v,−e]: z = [h ‖ q_e]",
    "M5_base_noQ": "A2 without course context (q_e and q_e'): z = [h ‖ mean h[v,e']]",
    "M5_base_hOnly": "A3 without hypergraph context: z = h",
    "M5_base_pNoQ": "A4 learner context without q_e': z = [h ‖ q_e ‖ mean h[v,e']]",
}

# M0 is run by src/hgsdp_one_group/train.py, its files are named after its config.
FILE_NAME = {"M0": "full"}


def file_name(model):
    return FILE_NAME.get(model, model)


def settings_of(model):
    if model not in MODELS:
        raise SystemExit(f"unknown model {model}; choose from {list(MODELS)}")
    return dict(DEFAULT, **MODELS[model])


# Batch 3, sensitivity, one hyperparameter at a time: (model, hyperparameter) -> values; the default value is
# the model itself, every other value is the model "<model>_<short><value>".
SENSITIVITY = {
    ("M2", "prototypes"): (1, 2, 4, 8),
    ("M4", "prototypes"): (1, 2, 4, 8),
    ("M4", "cl_lambda"): (0.05, 0.1, 0.2, 0.5),
    ("M4", "cl_tau"): (0.07, 0.1, 0.5),
    ("M5", "cl_lambda"): (0.05, 0.1, 0.2, 0.5),
    ("M5", "cl_tau"): (0.07, 0.1, 0.5),
    # batch 7, sensitivity of M5_base (defaults 128, 0.3, 1e-3, 1e-5)
    ("M5_base", "hidden_dim"): (32, 64, 128, 256),
    ("M5_base", "dropout"): (0.0, 0.1, 0.3, 0.5),
    ("M5_base", "learning_rate"): (1e-4, 5e-4, 1e-3, 5e-3),
    ("M5_base", "weight_decay"): (0.0, 1e-5, 1e-4, 1e-3),
}
SHORT = {"prototypes": "K", "cl_lambda": "lam", "cl_tau": "tau", "hidden_dim": "d", "dropout": "do",
         "learning_rate": "lr", "weight_decay": "wd"}


def sensitivity_model(model, name, value):
    base = settings_of(model)
    if base[name] == value:
        return model
    return f"{model}_{SHORT[name]}{value}"


for (_model, _name), _values in SENSITIVITY.items():
    for _value in _values:
        _variant = f"{_model}_{SHORT[_name]}{_value}"
        if dict(DEFAULT, **MODELS[_model])[_name] != _value:
            MODELS[_variant] = dict(MODELS[_model], **{_name: _value})

BATCH_1 = ("M1", "C1", "C2", "M5_base")
BATCH_2 = ("M2", "M3", "M4", "M5", "C3")
BATCH_3 = tuple(sorted({sensitivity_model(m, n, v) for (m, n), vs in SENSITIVITY.items() for v in vs
                        if m != "M5_base"} - set(BATCH_2)))
BATCH_4_CAUSAL = ("M5_base_causal", "M5_causal")                 # enrollment split, as the other batches
BATCH_4_LEARNER = ("M0v2", "C2", "M4", "M5_base", "M5")          # learner split (StratifiedGroupKFold)
BATCH_5 = ("C4", "M5_base_causal", "C3_causal", "C4_nox", "M5_relu")   # the deciding models first
BATCH_6 = tuple(ABLATION)                                       # ablation of M5_base (40 runs)
BATCH_7 = tuple(sorted({sensitivity_model(m, n, v) for (m, n), vs in SENSITIVITY.items() for v in vs
                        if m == "M5_base"} - {"M5_base"}))       # sensitivity of M5_base (120 runs)
BATCH_8 = BATCH_6 + ("M5_base_rwC", "M5_base_rwU", "C4_long", "M5_base_long", "C4_std_long")   # 50 runs, XuetangX
BATCH_8_LEARNER = ("M0v2", "M5_base", "M5_base_causal")          # task 8, learner split (15 runs, XuetangX)
# Rows of tables/ablation.csv besides the A1–A4 runs: variants already run in batches 2, 4 and 5
ABLATION_EXTRA = {
    "M5_base_causal": "only courses that start before or with e in p[v,−e]",
    "M5_relu": "ReLU encoder h = ReLU(x·W0 + b0)",
    "M5": "+ attention over the other courses + SupCon",
    "M5_base_rwC": "courses rewired (sizes kept)",
    "M5_base_rwU": "learners rewired (number of courses kept)",
}
CAUSAL_MODELS = ("M5_base_causal", "M5_causal", "C3_causal")     # each against the model without "_causal"


# Model lists for scripts/run_one_group.sh, e.g. python src/hgsdp_v2/settings.py BATCH_3
if __name__ == "__main__":
    print(" ".join(globals()[sys.argv[1]]))
