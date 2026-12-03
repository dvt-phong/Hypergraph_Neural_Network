# Run the original MST-GCN code (github.com/wudongze9/MST-GCN, commit 7350a7e, src_xuet) on the events
# and X59 of the main model M (docs/PLAN_X59.md). The changes to the original are in mstgcn_changes.patch.
#
# Environment (Linux server; torch + DGL with the CUDA of the server):
#   conda create -n graph python=3.9 -y && conda activate graph
#   pip install -r baseline/MST-GCN/requirements.txt   # then DGL, see the comment in that file
# Run from the project root, after src/2_preprocess.py and src/3_features.py:
#   bash baseline/MST-GCN/run_mstgcn.sh setup      # clone, reset to the pinned commit, apply the patch (rerun after git pull)
#   bash baseline/MST-GCN/run_mstgcn.sh features   # rebuild the graph cache (it does not depend on the seed)
#   bash baseline/MST-GCN/run_mstgcn.sh smoke      # seed 1, 1 epoch on a 1% subset (own cache)
#   bash baseline/MST-GCN/run_mstgcn.sh full       # 5 seeds -> outputs/baselines/MST-GCN/
# OULAD (events.csv and X55 of baseline/new_dataset/OULAD): DATASET=oulad bash baseline/MST-GCN/run_mstgcn.sh
#   features|smoke|full -> code/cache/oulad/, outputs/oulad/baselines/MST-GCN/
# Full MST-GCN, nothing turned off (XuetangX only): VARIANT=orig, own clone code_orig/ and patch
#   mstgcn_orig_changes.patch. The graph builder of the authors on the raw logs (prediction_log/):
#   enrollment features (35 daily counts, total actions, unique objects, action counts), course
#   features (actions, enrollments, users, density), object features (action counts); only the split
#   is the 60/10/30 of the seed.
#   VARIANT=orig bash baseline/MST-GCN/run_mstgcn.sh setup
#   VARIANT=orig bash baseline/MST-GCN/run_mstgcn.sh features   # raw logs -> graph cache code_orig/cache/full
#   VARIANT=orig bash baseline/MST-GCN/run_mstgcn.sh smoke|full # -> outputs/baselines/MST-GCN_orig/
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
DATASET="${DATASET:-xuetangx}"                       # xuetangx or oulad (docs/PLAN_OULAD_M_BASELINE.md)
VARIANT="${VARIANT:-x59}"                            # x59 (X59 only) or orig (every input of the authors)
CODE="$HERE/code"; PATCH="$HERE/mstgcn_changes.patch"
if [ "$VARIANT" = "orig" ]; then
    [ "$DATASET" = "xuetangx" ] || { echo "VARIANT=orig exists for XuetangX only"; exit 1; }
    CODE="$HERE/code_orig"; PATCH="$HERE/mstgcn_orig_changes.patch"
    source "$HERE/../orig_raw.sh"
elif [ "$VARIANT" != "x59" ]; then
    echo "VARIANT must be x59 or orig"; exit 1
fi
if [ "$DATASET" = "oulad" ]; then
    X_DIR="$ROOT/data/processed/oulad"; X_NAME=x55; OUT="$ROOT/outputs/oulad/baselines/MST-GCN"; CACHE="$CODE/cache/oulad"
else
    X_DIR="$ROOT/data/processed/simple"; X_NAME=x59; OUT="$ROOT/outputs/baselines/MST-GCN"; CACHE="$CODE/cache"
fi
RAW="$X_DIR"                                         # x59: events.csv of M
if [ "$VARIANT" = "orig" ]; then
    RAW="$RAW_DIR/prediction_log"; OUT="$ROOT/outputs/baselines/MST-GCN_orig"   # orig: the raw logs
fi
SEEDS="${SEEDS:-1 11 111 1111 11111}"
PY="${PY:-python}"
case "$PY" in */*) PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")";; esac   # path -> absolute (we cd below)
# libdgl.so needs libcudart.so.11.0 (and cublas / cusparse / curand) by name; the torch wheel's copies are
# renamed, so `import dgl` before `import torch` fails. The nvidia-*-cu11 wheels of the env provide them.
case "$PY" in */bin/*) ENV_DIR="$(dirname "$(dirname "$PY")")";; *) ENV_DIR="${CONDA_PREFIX:-/nonexistent}";; esac
for d in "$ENV_DIR"/lib/python3*/site-packages/nvidia/*/lib; do
    if [ -d "$d" ]; then LD_LIBRARY_PATH="$d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
done
export LD_LIBRARY_PATH
STAGE="${1:-full}"
# Original defaults (hidden 128, 2 layers, lr 1e-4, batch 256, dropout 0.3, 8 epochs); the epoch with the best validation AUC is scored, as M.
ARGS=(--dataset xuetangx --raw_dir "$RAW" --x_dir "$X_DIR" --x_name "$X_NAME")   # code path of src_xuet, also for OULAD

# 1. Original code at the pinned commit, plus our changes. setup always resets the clone to the
#    commit and applies the current patch, so a clone left from an older patch is never used.
if [ "$STAGE" = "setup" ] || [ ! -d "$CODE" ]; then
    [ -d "$CODE" ] || git clone https://github.com/wudongze9/MST-GCN "$CODE"
    git -C "$CODE" reset --hard 7350a7e
    git -C "$CODE" apply "$PATCH"
    [ "$STAGE" = "setup" ] && exit 0
fi
cd "$CODE/MST-GCN/src_xuet"
[ -f "$X_DIR/${X_NAME}_s1.npz" ] || { echo "Missing $X_DIR/${X_NAME}_s1.npz; run 2_preprocess.py and 3_features.py first"; exit 1; }

case "$STAGE" in
features)
    if [ "$VARIANT" = "orig" ]; then prepare_orig_raw; fi
    rm -rf "$CACHE/full"                                   # never reuse a graph cache built from older data
    mkdir -p "$CACHE/full" "$OUT"
    "$PY" -c "
from xuetangx_graph_builder import XuetangXGraph
XuetangXGraph(raw_dir='$RAW', save_dir='$CACHE/full', split_path='$X_DIR/${X_NAME}_s1.npz')
" 2>&1 | tee "$CACHE/full/features.log"
    ;;
smoke)
    rm -rf "$CACHE/smoke"
    mkdir -p "$CACHE/smoke" "$OUT/smoke"
    "$PY" main.py "${ARGS[@]}" --cache_dir "$CACHE/smoke" --subset_ratio 0.01 --seed 1 --num_epochs 1 \
        --out_dir "$OUT/smoke" --log_dir "$OUT/smoke" 2>&1 | tee "$OUT/smoke/main.log"
    ;;
full)
    mkdir -p "$OUT"
    for seed in $SEEDS; do
        "$PY" main.py "${ARGS[@]}" --cache_dir "$CACHE/full" --seed "$seed" --out_dir "$OUT" --log_dir "$OUT/logs"
    done
    ;;
*)
    echo "usage: run_mstgcn.sh setup|features|smoke|full"; exit 1
    ;;
esac
