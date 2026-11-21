# Run the original CA-TFHN code (github.com/codeds27/CA-TFHN, commit f8ef659) on X59, activity only
# (docs/PLAN_X59.md). The changes to the original are in catfhn_changes.patch.
# X only: the link-prediction context (user / course ID embeddings) is set to 0 in train.py
# (docs/PLAN_CATFHN_CONTEXT.md).
#
# Environment (Linux server, Python 3.9, versions of the original README):
#   conda create -n catfhn python=3.9 -y && conda activate catfhn
#   pip install -r baseline/CA-TFHN/requirements.txt
# Run from the project root, after src/2_preprocess.py and src/3_features.py (x59_s<seed>.npz):
#   bash baseline/CA-TFHN/run_catfhn.sh setup      # clone, reset to the pinned commit, apply the patch (rerun after git pull)
#   bash baseline/CA-TFHN/run_catfhn.sh features   # per seed: X59 tables, mapping, link prediction, graphs
#   bash baseline/CA-TFHN/run_catfhn.sh smoke      # seed 1, 1 epoch of 20 batches
#   bash baseline/CA-TFHN/run_catfhn.sh full       # 5 seeds -> outputs/baselines/CA-TFHN/
# OULAD (X55 of baseline/new_dataset/OULAD): DATASET=oulad bash baseline/CA-TFHN/run_catfhn.sh features|smoke|full
#   -> code/datastore/oulad/s<seed>/, outputs/oulad/baselines/CA-TFHN/
#   OULAD trains 103 epochs instead of 15: the same number of updates as the authors' 15 epochs on
#   XuetangX (15 x 529 batches / 77 batches = 103; docs/PLAN_CATFHN_OULAD_v2.md).
# Full CA-TFHN, nothing turned off (XuetangX only): VARIANT=orig, own clone code_orig/ and patch
#   catfhn_orig_changes.patch. The authors' inputs from the raw logs: 35 days x 22 action counts,
#   user / course context (age, gender, education, cluster, enroll numbers, category), the
#   link-prediction context and the strong-classmates graph, param_dict of the original, 15 epochs;
#   only the split is the 60/10/30 of the seed.
#   VARIANT=orig bash baseline/CA-TFHN/run_catfhn.sh setup
#   VARIANT=orig bash baseline/CA-TFHN/run_catfhn.sh features   # raw logs -> code_orig/datastore/, then per seed s<seed>/
#   VARIANT=orig bash baseline/CA-TFHN/run_catfhn.sh smoke|full # -> outputs/baselines/CA-TFHN_orig/
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
DATASET="${DATASET:-xuetangx}"                       # xuetangx or oulad (docs/PLAN_OULAD_M_BASELINE.md)
VARIANT="${VARIANT:-x59}"                            # x59 (X59 only) or orig (every input of the authors)
CODE="$HERE/code"; PATCH="$HERE/catfhn_changes.patch"
if [ "$VARIANT" = "orig" ]; then
    [ "$DATASET" = "xuetangx" ] || { echo "VARIANT=orig exists for XuetangX only"; exit 1; }
    CODE="$HERE/code_orig"; PATCH="$HERE/catfhn_orig_changes.patch"
    source "$HERE/../orig_raw.sh"
    export CATFHN_RAW="$RAW_DIR"
elif [ "$VARIANT" != "x59" ]; then
    echo "VARIANT must be x59 or orig"; exit 1
fi
if [ "$DATASET" = "oulad" ]; then
    X_DIR="$ROOT/data/processed/oulad"; X_NAME=x55; OUT="$ROOT/outputs/oulad/baselines/CA-TFHN"; DATA="$CODE/datastore/oulad"
    EPOCHS=103                                       # round(15 · 529 / 77): the updates of 15 epochs on XuetangX
else
    X_DIR="$ROOT/data/processed/simple"; X_NAME=x59; OUT="$ROOT/outputs/baselines/CA-TFHN"; DATA="$CODE/datastore"
    EPOCHS=15                                        # the authors' 15 epochs
fi
if [ "$VARIANT" = "orig" ]; then OUT="$ROOT/outputs/baselines/CA-TFHN_orig"; fi
SEEDS="${SEEDS:-1 11 111 1111 11111}"
PY="${PY:-python}"
case "$PY" in */*) PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")";; esac   # path -> absolute (we cd below)
export CATFHN_X="$X_DIR"
export CATFHN_X_NAME="$X_NAME"
export CATFHN_DATA="$DATA"
STAGE="${1:-full}"

# 1. Original code at the pinned commit, plus our changes. setup always resets the clone to the
#    commit and applies the current patch, so a clone left from an older patch is never used.
if [ "$STAGE" = "setup" ] || [ ! -d "$CODE" ]; then
    [ -d "$CODE" ] || git clone https://github.com/codeds27/CA-TFHN "$CODE"
    git -C "$CODE" reset --hard f8ef659
    git -C "$CODE" apply "$PATCH"
    [ "$STAGE" = "setup" ] && exit 0
fi
cd "$CODE"
[ -f "$X_DIR/${X_NAME}_s1.npz" ] || { echo "Missing $X_DIR/${X_NAME}_s1.npz; run 2_preprocess.py and 3_features.py first"; exit 1; }

case "$STAGE" in
features)
    if [ "$VARIANT" = "orig" ]; then             # seed-free: 35 x 22 counts of every enrollment from the raw logs
        prepare_orig_raw
        mkdir -p "$DATA"
        "$PY" src/dataprocess/0_process_user_activity_logs.py 2>&1 | tee "$DATA/features_logs.log"
    fi
    for seed in $SEEDS; do                                                                     # $DATA/s<seed>/
        mkdir -p "$DATA/s$seed"
        {
            "$PY" src/dataprocess/1_process_user_contextual_features.py --split-seed "$seed"
            "$PY" src/dataprocess/3_mapping.py --split-seed "$seed"
            "$PY" src/linkprediction/linkprediction_models.py --split-seed "$seed"
            "$PY" src/graphgeneration/0_create_strong_classmates_graph.py --split-seed "$seed"
            "$PY" src/graphgeneration/1_graph_addition_information.py --split-seed "$seed"
        } 2>&1 | tee "$DATA/s$seed/features.log"
    done
    ;;
smoke)
    mkdir -p "$OUT/smoke"
    "$PY" train.py -r 1 -e 1 -smoke-batches 20 -indir "$DATA" -outdir "$OUT/smoke" 2>&1 | tee "$OUT/smoke/train.log"
    ;;
full)
    mkdir -p "$OUT"
    for seed in $SEEDS; do
        "$PY" train.py -r "$seed" -e "$EPOCHS" -indir "$DATA" -outdir "$OUT" 2>&1 | tee "$OUT/train_seed$seed.log"
    done
    ;;
*)
    echo "usage: run_catfhn.sh setup|features|smoke|full"; exit 1
    ;;
esac
