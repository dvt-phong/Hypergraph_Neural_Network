#!/usr/bin/env bash
# HG-SDP with one hyperedge group (src/hgsdp_one_group). Every step is one command, run with the
# python of the active environment (conda activate / source .venv/bin/activate):
#
#   bash scripts/run_one_group.sh smoke     quick test: seed 1, 20 epochs, A configs, both datasets
#                                           (results in /tmp/one_group_smoke, not in outputs/)
#   nohup bash scripts/run_one_group.sh A > /dev/null 2>&1 &
#                                           experiment A: full, wo_hgnn, wo_mlp (30 runs), in the background
#   nohup bash scripts/run_one_group.sh B > /dev/null 2>&1 &
#                                           experiment B: sensitivity of full (90 runs), after reading table 1
#   bash scripts/run_one_group.sh status    runs done per experiment and dataset, last log lines
#   bash scripts/run_one_group.sh tables    tables 1–3 again from the runs done so far, printed
#
# A and B: XuetangX and OULAD run side by side, the configs of one dataset one after the other; at the
# end the tables are written (and the significance tests after A). DEVICE=cuda|cpu|auto (default auto).
# GROUP=course (default), GROUP=object or GROUP=user chooses the hyperedge group of every step, e.g.
#   GROUP=object bash scripts/run_one_group.sh smoke
#   GROUP=object nohup bash scripts/run_one_group.sh A > /dev/null 2>&1 &
# Results: outputs/one_group (Course), outputs/one_group_object, outputs/one_group_user: runs, predictions, tables,
# logs/<A|B>_<stamp>_*.log

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$(command -v python || command -v python3)}"
DEVICE="${DEVICE:-auto}"
CODE="$ROOT/src/hgsdp_one_group"
GROUP="${GROUP:-course}"
case "$GROUP" in
    course) OUT="$ROOT/outputs/one_group" ;;
    object) OUT="$ROOT/outputs/one_group_object" ;;
    user) OUT="$ROOT/outputs/one_group_user" ;;
    *) echo "GROUP must be course, object or user" >&2; exit 1 ;;
esac
LOGS="$OUT/logs"
CONFIGS_A="full wo_hgnn wo_mlp"
CONFIGS_B="full_hgnn1 full_hgnn3 full_dh32 full_dh64 full_dh256 full_do0.1 full_do0.5 full_mlp1 full_mlp3"
DATASETS="xuetangx oulad"
SEED_COUNT=5

# Print tables 1–3 (the significance tests only once every A run is there).
tables() {
    "$PYTHON" "$CODE/summarize.py" --group "$GROUP"
    local done_a
    done_a=$(count_runs "$CONFIGS_A" "$DATASETS")
    if [[ "$done_a" -eq $((3 * 2 * SEED_COUNT)) ]]; then
        "$PYTHON" "$CODE/stats.py" --group "$GROUP" > /dev/null
    else
        echo "table 3 skipped: experiment A has $done_a of $((3 * 2 * SEED_COUNT)) runs"
    fi
    for TABLE in table1_ablation table2_sensitivity table3_significance; do
        if [[ -f "$OUT/tables/$TABLE.csv" ]]; then
            echo; echo "== $TABLE"
            sed 's/^\xEF\xBB\xBF//' "$OUT/tables/$TABLE.csv" | column -s, -t
        fi
    done
}

# Number of run JSON files of these configs and datasets.
count_runs() {
    local total=0 config dataset
    for dataset in $2; do
        for config in $1; do
            total=$((total + $(ls "$OUT/runs/$dataset/${config}_seed"*.json 2> /dev/null | wc -l)))
        done
    done
    echo "$total"
}

status() {
    for EXPERIMENT in A B; do
        local configs="CONFIGS_$EXPERIMENT"
        local count
        count=$(echo ${!configs} | wc -w)
        for DATASET in $DATASETS; do
            echo "$EXPERIMENT $DATASET: $(count_runs "${!configs}" "$DATASET") of $((count * SEED_COUNT)) runs done"
        done
    done
    echo
    echo "group $GROUP, all groups running: $(pgrep -fc "hgsdp_one_group/train.py" 2> /dev/null || echo 0) train.py process(es)"
    for LOG in $(ls -t "$LOGS"/*_xuetangx.log "$LOGS"/*_oulad.log 2> /dev/null | head -n 2); do
        echo; echo "== $LOG"
        grep -E "\[(test|train)\]|Error|Traceback" "$LOG" | tail -n 3 || true
    done
    if command -v nvidia-smi > /dev/null; then
        echo; nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv
    fi
}

smoke() {
    echo "python $PYTHON, device $DEVICE, group $GROUP"
    "$PYTHON" -c "import torch, sklearn, scipy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
    for DATASET in oulad xuetangx; do
        # shellcheck disable=SC2086
        "$PYTHON" "$CODE/train.py" --group "$GROUP" --dataset "$DATASET" --config $CONFIGS_A --seeds 1 \
            --epochs 20 --device "$DEVICE" --out "/tmp/one_group_smoke_$GROUP" 2>&1 | grep -E "\[(setup|test)\]|Error|Traceback" \
            | grep -v "settings="
    done
    echo "smoke test done: one [test] line per config (course: 247 hyperedges on XuetangX, 22 on OULAD;"
    echo "object: 22,421 on XuetangX, 3,465 on OULAD; user: 64,672 on XuetangX, 3,538 on OULAD)"
}

experiment() {
    local experiment="$1" configs="$2"
    local stamp driver
    stamp="$(date +%d-%m-%Y_%H-%M)"
    mkdir -p "$LOGS"
    driver="$LOGS/${experiment}_${stamp}_driver.log"
    echo "[$(date +%T)] experiment $experiment, group $GROUP: $configs, python $PYTHON, device $DEVICE" | tee -a "$driver"

    local pids=() dataset
    for dataset in $DATASETS; do
        # shellcheck disable=SC2086
        "$PYTHON" "$CODE/train.py" --group "$GROUP" --dataset "$dataset" --config $configs --device "$DEVICE" \
            > "$LOGS/${experiment}_${stamp}_${dataset}.log" 2>&1 &
        pids+=("$!")
    done
    local failed=0 pid
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    if [[ $failed -ne 0 ]]; then
        echo "[$(date +%T)] a run failed, see $LOGS/${experiment}_${stamp}_*.log" | tee -a "$driver"
        exit 1
    fi
    tables >> "$driver" 2>&1
    echo "[$(date +%T)] done, tables in $OUT/tables" | tee -a "$driver"
}

case "${1:-}" in
    smoke) smoke ;;
    A) experiment A "$CONFIGS_A" ;;
    B) experiment B "$CONFIGS_B" ;;
    status) status ;;
    tables) tables ;;
    *) echo "usage: bash scripts/run_one_group.sh smoke|A|B|status|tables" >&2; exit 1 ;;
esac
