# Run the original CFIN code (github.com/wzfhaha/dropout_prediction, commit a99db2e) on X59, activity
# only (docs/PLAN_X59.md). The changes to the original are in cfin_changes.patch.
#
# Environment (Python 3.7, TensorFlow 1.15; Linux server):
#   conda create -n cfin python=3.7 -y && conda activate cfin
#   pip install -r baseline/CFIN/requirements.txt
# Run from the project root, after src/2_preprocess.py and src/3_features.py (x59_s<seed>.npz):
#   bash baseline/CFIN/run_cfin.sh setup      # clone, reset to the pinned commit, apply the patch (rerun after git pull)
#   bash baseline/CFIN/run_cfin.sh smoke      # seed 1, 1 epoch on the first 4,000 rows of every split
#   bash baseline/CFIN/run_cfin.sh full       # 5 seeds -> outputs/baselines/CFIN/
# OULAD (X55 of baseline/new_dataset/OULAD): DATASET=oulad bash baseline/CFIN/run_cfin.sh smoke|full
#   -> outputs/oulad/baselines/CFIN/
# Full CFIN, nothing turned off (XuetangX only): VARIANT=orig, own clone dropout_prediction_orig/ and
#   patch cfin_orig_changes.patch. The authors' features from the raw logs (feat_extract.py,
#   preprocess.py: activity counts, user/course mean and max, age, gender, cluster, enroll numbers,
#   course category) and the context branch of the model; only the split is the 60/10/30 of the seed.
#   VARIANT=orig bash baseline/CFIN/run_cfin.sh setup
#   VARIANT=orig bash baseline/CFIN/run_cfin.sh features   # once: extract the raw logs, build feat/*.csv
#   VARIANT=orig bash baseline/CFIN/run_cfin.sh smoke|full # -> outputs/baselines/CFIN_orig/
# Windows (local .venv): PY=baseline/CFIN/.venv/Scripts/python.exe bash baseline/CFIN/run_cfin.sh ...
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
DATASET="${DATASET:-xuetangx}"                       # xuetangx or oulad (docs/PLAN_OULAD_M_BASELINE.md)
VARIANT="${VARIANT:-x59}"                            # x59 (X59 only) or orig (every input of the authors)
if [ "$DATASET" = "oulad" ]; then
    X_DIR="$ROOT/data/processed/oulad"; X_NAME=x55; OUT="$ROOT/outputs/oulad/baselines/CFIN"
else
    X_DIR="$ROOT/data/processed/simple"; X_NAME=x59; OUT="$ROOT/outputs/baselines/CFIN"
fi
CLONE="$HERE/dropout_prediction"; PATCH="$HERE/cfin_changes.patch"
if [ "$VARIANT" = "orig" ]; then
    [ "$DATASET" = "xuetangx" ] || { echo "VARIANT=orig exists for XuetangX only"; exit 1; }
    CLONE="$HERE/dropout_prediction_orig"; PATCH="$HERE/cfin_orig_changes.patch"; OUT="$ROOT/outputs/baselines/CFIN_orig"
    source "$HERE/../orig_raw.sh"
elif [ "$VARIANT" != "x59" ]; then
    echo "VARIANT must be x59 or orig"; exit 1
fi
SEEDS="${SEEDS:-1 11 111 1111 11111}"
PY="${PY:-python}"
case "$PY" in */*) PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")";; esac   # path -> absolute (we cd below)
# CUDA 10.0 / cuDNN 7.6 installed by conda inside the env (scripts/baselines.sh): TensorFlow 1.15 finds
# them only on LD_LIBRARY_PATH, which is not set when the env's python is called by its path.
case "$PY" in */bin/*) ENV_LIB="$(dirname "$(dirname "$PY")")/lib";; *) ENV_LIB="${CONDA_PREFIX:-/nonexistent}/lib";; esac
[ -e "$ENV_LIB/libcudart.so.10.0" ] && export LD_LIBRARY_PATH="$ENV_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
STAGE="${1:-full}"

# 1. Original code at the pinned commit, plus our changes. setup always resets the clone to the
#    commit and applies the current patch, so a clone left from an older patch is never used.
if [ "$STAGE" = "setup" ] || [ ! -d "$CLONE" ]; then
    [ -d "$CLONE" ] || git clone https://github.com/wzfhaha/dropout_prediction "$CLONE"
    git -C "$CLONE" reset --hard a99db2e
    git -C "$CLONE" apply "$PATCH"
    [ "$STAGE" = "setup" ] && exit 0
fi
cd "$CLONE"
[ -f "$X_DIR/${X_NAME}_s1.npz" ] || { echo "Missing $X_DIR/${X_NAME}_s1.npz; run 2_preprocess.py and 3_features.py first"; exit 1; }
if [ "$VARIANT" = "orig" ] && [ "$STAGE" != "features" ] && [ ! -f feat/test_feat.csv ]; then
    echo "Missing $CLONE/feat/test_feat.csv; run VARIANT=orig bash baseline/CFIN/run_cfin.sh features first"; exit 1
fi

case "$STAGE" in
features)
    [ "$VARIANT" = "orig" ] || { echo "features is a stage of VARIANT=orig only"; exit 1; }
    prepare_orig_raw
    ln -sfn "$RAW_DIR/prediction_log" prediction_log          # the paths the authors' scripts read
    ln -sf "$RAW_DIR/user_info.csv" user_info.csv
    ln -sf "$RAW_DIR/course_info.csv" course_info.csv
    mkdir -p "$OUT"
    { "$PY" feat_extract.py && "$PY" preprocess.py; } 2>&1 | tee "$OUT/features.log"
    ;;
smoke)
    mkdir -p my_model "$OUT/smoke"
    "$PY" main.py --seed 1 --x-dir "$X_DIR" --x-name "$X_NAME" --max-epoch 1 --smoke-rows 4000 --out-dir "$OUT/smoke" 2>&1 | tee "$OUT/smoke/main.log"
    ;;
full)
    mkdir -p my_model "$OUT"
    for seed in $SEEDS; do
        "$PY" main.py --seed "$seed" --x-dir "$X_DIR" --x-name "$X_NAME" --out-dir "$OUT" 2>&1 | tee "$OUT/main_seed$seed.log"
    done
    ;;
*)
    echo "usage: run_cfin.sh setup|features|smoke|full"; exit 1
    ;;
esac
