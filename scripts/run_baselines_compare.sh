#!/usr/bin/env bash
# M5_base against 13 baselines with one command, detached from the terminal (goes on after SSH is closed):
#   KNN DT AdaBoost SVM LR GBDT XGBoost  (CPU, baseline/ML/*.py)
#   LSTM GRU CNN CNN-RNN                 (GPU, baseline/DL/sequence.py)
#   CFIN MST-GCN                         (GPU, baseline/CFIN/run_cfin.sh, baseline/MST-GCN/run_mstgcn.sh, VARIANT=x59)
# on XuetangX (x59) and OULAD (x55), seeds 1 11 111 1111 11111, then src/hgsdp_v2/compare_baselines.py.
#
#   PYTHON=/home/vinhlv/anaconda3/bin/python bash scripts/run_baselines_compare.sh
#   PY_CFIN=... PY_MSTGCN=... (python of the cfin / graph envs, only needed if CFIN / MST-GCN must run again)
#   ONLY="KNN DT" bash scripts/run_baselines_compare.sh      (a subset)
#   bash scripts/run_baselines_compare.sh tables              (only the comparison tables, no run)
#
# A model / dataset / seed whose seed<s>_test.csv already exists is not run again (only the missing seeds run).
# CFIN / MST-GCN run all 5 seeds in one go: if some seeds are missing, the old folder is moved (not deleted) to
# outputs/_old_compare_<stamp>/ first, because their results.csv appends. If their python is not found they are
# skipped with a message (the old results, if complete, are still used in the table).
# Two lanes run at the same time: CPU (sklearn / XGBoost) and GPU (sequence models, then CFIN, MST-GCN).
# M5_base itself is not rerun: its predictions come from outputs/hgsdp_v2/predictions/<dataset>/M5_base_seed<s>.npz.
# Logs: outputs/logs/compare_<stamp>/{driver,cpu,gpu,<model>_<dataset>}.log
#   follow:   tail -f outputs/logs/compare_*/driver.log
#   stop:     kill -- -"$(cat outputs/logs/compare.pid)"
# Result:     outputs/hgsdp_v2/tables/baselines.csv, baselines_significance.csv

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEEDS=(1 11 111 1111 11111)
CPU_MODELS=(LR SVM DT KNN XGBoost AdaBoost GBDT)
GPU_MODELS=(LSTM GRU CNN CNN-RNN)
GRAPH_MODELS=(CFIN MST-GCN)
DATASETS=(xuetangx oulad)

if [[ -z "${PYTHON:-}" ]]; then
    for CANDIDATE in "$HOME/anaconda3/bin/python" /home/vinhlv/anaconda3/bin/python "$(command -v python3 || true)"; do
        if [[ -n "$CANDIDATE" && -x "$CANDIDATE" ]]; then PYTHON="$CANDIDATE"; break; fi
    done
fi
export PYTHON
CONDA_BASE="$(conda info --base 2> /dev/null || echo "$HOME/miniconda3")"
export PY_CFIN="${PY_CFIN:-$CONDA_BASE/envs/cfin/bin/python}"
export PY_MSTGCN="${PY_MSTGCN:-$CONDA_BASE/envs/graph/bin/python}"
LOGROOT="$ROOT/outputs/logs"

wanted() {                                  # is model $1 in ONLY (or ONLY empty)
    [[ -z "${ONLY:-}" ]] && return 0
    [[ " $ONLY " == *" $1 "* ]]
}

x_args() {                                  # --x-dir / --x-name of a dataset
    if [[ "$1" == oulad ]]; then echo "--x-dir $ROOT/data/processed/oulad --x-name x55"
    else echo "--x-dir $ROOT/data/processed/simple --x-name x59"; fi
}

out_dir() {                                 # folder of the predictions of model $1 on dataset $2
    if [[ "$2" == oulad ]]; then echo "$ROOT/outputs/oulad/baselines/$1"; else echo "$ROOT/outputs/baselines/$1"; fi
}

missing_seeds() {                           # seeds without seed<s>_test.csv
    local dir; dir="$(out_dir "$1" "$2")"
    for SEED in "${SEEDS[@]}"; do [[ -f "$dir/seed${SEED}_test.csv" ]] || echo -n "$SEED "; done
}

tables() {
    ( cd "$ROOT/src/hgsdp_v2" && "$PYTHON" compare_baselines.py )
}

if [[ "${1:-}" == tables ]]; then
    tables
    exit 0
fi

# ---------- relaunch detached ----------
if [[ "${COMPARE_BACKGROUND:-}" != 1 ]]; then
    [[ -x "$PYTHON" ]] || { echo "no python (set PYTHON=...)" >&2; exit 1; }
    mkdir -p "$LOGROOT"
    if [[ -f "$LOGROOT/compare.pid" ]] && kill -0 "-$(cat "$LOGROOT/compare.pid")" 2> /dev/null; then
        echo "a comparison run is already going on (group $(cat "$LOGROOT/compare.pid"))" >&2
        exit 1
    fi
    STAMP="$(date +%d-%m-%Y_%H-%M)"
    export STAMP LOGS="$LOGROOT/compare_$STAMP"
    mkdir -p "$LOGS"
    rm -f "$LOGROOT/compare.pid"
    COMPARE_BACKGROUND=1 setsid nohup bash "${BASH_SOURCE[0]}" "$@" > "$LOGS/driver.log" 2>&1 < /dev/null &
    for _ in 1 2 3 4 5 6 7 8 9 10; do [[ -s "$LOGROOT/compare.pid" ]] && break; sleep 1; done
    echo "started, detached (process group $(cat "$LOGROOT/compare.pid" 2> /dev/null || echo ?)), python $PYTHON"
    echo "log:   tail -f $LOGS/driver.log"
    echo "stop:  kill -- -\"\$(cat outputs/logs/compare.pid)\""
    exit 0
fi

awk '{print $5}' "/proc/$$/stat" > "$LOGROOT/compare.pid"
trap 'rm -f "$LOGROOT/compare.pid"' EXIT
say() { echo "[$(date '+%d-%m-%Y %H:%M:%S')] $*"; }

# ---------- checks ----------
say "python $PYTHON"
"$PYTHON" -c "import numpy, sklearn, scipy, torch; print('numpy', numpy.__version__, '| sklearn', sklearn.__version__, \
'| scipy', scipy.__version__, '| torch', torch.__version__, 'cuda', torch.cuda.is_available())"
HAS_XGB=1
"$PYTHON" -c "import xgboost; print('xgboost', xgboost.__version__)" || { HAS_XGB=0; say "xgboost missing in $PYTHON: XGBoost is not run (no package is installed by this script)"; }
if [[ -n "$(git -C "$ROOT" status --porcelain -- src baseline/ML baseline/DL scripts)" ]]; then
    say "WARNING: uncommitted changes in src/ baseline/ML baseline/DL scripts/:"
    git -C "$ROOT" status --short -- src baseline/ML baseline/DL scripts
fi
say "commit $(git -C "$ROOT" rev-parse --short HEAD): $(git -C "$ROOT" log -1 --format=%s)"
for DATASET in "${DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        [[ -f "$ROOT/outputs/hgsdp_v2/predictions/$DATASET/M5_base_seed$SEED.npz" ]] \
            || say "WARNING: no M5_base predictions for $DATASET seed $SEED (that seed is left out of the comparison)"
    done
done

# ---------- lanes ----------
cpu_lane() {
    for MODEL in "${CPU_MODELS[@]}"; do
        wanted "$MODEL" || continue
        [[ "$MODEL" == XGBoost && "$HAS_XGB" == 0 ]] && continue
        for DATASET in "${DATASETS[@]}"; do
            MISSING="$(missing_seeds "$MODEL" "$DATASET")"
            if [[ -z "$MISSING" ]]; then say "$MODEL $DATASET: 5 seeds already there"; continue; fi
            case "$MODEL" in
                LR|SVM|XGBoost) SCRIPT="$ROOT/baseline/ML/$MODEL.py"; EXTRA=() ;;
                *)              SCRIPT="$ROOT/baseline/ML/sklearn_models.py"; EXTRA=(--model "$MODEL") ;;
            esac
            say "$MODEL $DATASET: seeds $MISSING"
            # shellcheck disable=SC2046,SC2086
            if "$PYTHON" "$SCRIPT" ${EXTRA[@]+"${EXTRA[@]}"} $(x_args "$DATASET") --output-dir "$(out_dir "$MODEL" "$DATASET")" \
                    --seeds $MISSING > "$LOGS/${MODEL}_${DATASET}.log" 2>&1; then
                say "$MODEL $DATASET: done ($(tail -1 "$LOGS/${MODEL}_${DATASET}.log"))"
            else
                say "$MODEL $DATASET: FAILED, see $LOGS/${MODEL}_${DATASET}.log"
            fi
        done
    done
}

gpu_lane() {
    for MODEL in "${GPU_MODELS[@]}"; do
        wanted "$MODEL" || continue
        for DATASET in "${DATASETS[@]}"; do
            MISSING="$(missing_seeds "$MODEL" "$DATASET")"
            if [[ -z "$MISSING" ]]; then say "$MODEL $DATASET: 5 seeds already there"; continue; fi
            say "$MODEL $DATASET: seeds $MISSING"
            # shellcheck disable=SC2046,SC2086
            if "$PYTHON" "$ROOT/baseline/DL/sequence.py" --model "$MODEL" $(x_args "$DATASET") \
                    --output-dir "$(out_dir "$MODEL" "$DATASET")" --seeds $MISSING > "$LOGS/${MODEL}_${DATASET}.log" 2>&1; then
                say "$MODEL $DATASET: done"
            else
                say "$MODEL $DATASET: FAILED, see $LOGS/${MODEL}_${DATASET}.log"
            fi
        done
    done
    for MODEL in "${GRAPH_MODELS[@]}"; do
        wanted "$MODEL" || continue
        if [[ "$MODEL" == CFIN ]]; then RUN="$ROOT/baseline/CFIN/run_cfin.sh"; PY="$PY_CFIN"
        else RUN="$ROOT/baseline/MST-GCN/run_mstgcn.sh"; PY="$PY_MSTGCN"; fi
        for DATASET in "${DATASETS[@]}"; do
            MISSING="$(missing_seeds "$MODEL" "$DATASET")"
            if [[ -z "$MISSING" ]]; then say "$MODEL $DATASET: 5 seeds already there"; continue; fi
            if [[ ! -x "$PY" ]]; then
                say "$MODEL $DATASET: seeds $MISSING missing, but no python $PY (set PY_CFIN / PY_MSTGCN): skipped"
                continue
            fi
            DIR="$(out_dir "$MODEL" "$DATASET")"
            if [[ -d "$DIR" ]]; then
                OLD="$ROOT/outputs/_old_compare_$STAMP/${DIR#"$ROOT"/outputs/}"
                mkdir -p "$(dirname "$OLD")"; mv "$DIR" "$OLD"; say "$MODEL $DATASET: incomplete folder moved to $OLD"
            fi
            say "$MODEL $DATASET: full run (5 seeds)"
            if ( cd "$ROOT" && DATASET="$DATASET" VARIANT=x59 PY="$PY" bash "$RUN" full ) > "$LOGS/${MODEL}_${DATASET}.log" 2>&1; then
                say "$MODEL $DATASET: done"
            else
                say "$MODEL $DATASET: FAILED, see $LOGS/${MODEL}_${DATASET}.log"
            fi
        done
    done
}

say "CPU lane: ${CPU_MODELS[*]} | GPU lane: ${GPU_MODELS[*]} ${GRAPH_MODELS[*]} | ONLY=${ONLY:-all}"
cpu_lane > "$LOGS/cpu.log" 2>&1 &
CPU_PID=$!
gpu_lane > "$LOGS/gpu.log" 2>&1 &
GPU_PID=$!
wait "$CPU_PID" || true
say "CPU lane finished"; cat "$LOGS/cpu.log"
wait "$GPU_PID" || true
say "GPU lane finished"; cat "$LOGS/gpu.log"

say "comparison tables"
tables
say "done: outputs/hgsdp_v2/tables/baselines.csv, baselines_significance.csv"
