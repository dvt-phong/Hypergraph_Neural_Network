#!/usr/bin/env bash
# Run HG-SDP with the Course hyperedges only (src/hgsdp_one_group), 5 seeds per config.
#   A: full, wo_hgnn, wo_mlp                     (3 configs × 2 datasets × 5 seeds = 30 runs)
#   B: sensitivity of full, one value at a time  (9 configs × 2 datasets × 5 seeds = 90 runs)
# XuetangX and OULAD run side by side; the configs of one dataset run one after the other.
# Then the tables (and, after A, the significance tests) are written.
#
#   nohup bash scripts/run_one_group.sh A > /dev/null 2>&1 &     (goes on after the SSH session ends)
#   nohup bash scripts/run_one_group.sh B > /dev/null 2>&1 &
#   PYTHON=/path/to/python DEVICE=cuda bash scripts/run_one_group.sh A
#
# Results: outputs/one_group/runs, predictions, tables; logs: outputs/one_group/logs/<A|B>_<stamp>_*.log

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXPERIMENT="${1:-}"
case "$EXPERIMENT" in
    A) CONFIGS="full wo_hgnn wo_mlp" ;;
    B) CONFIGS="full_hgnn1 full_hgnn3 full_dh32 full_dh64 full_dh256 full_do0.1 full_do0.5 full_mlp1 full_mlp3" ;;
    *) echo "usage: bash scripts/run_one_group.sh A|B" >&2; exit 1 ;;
esac

PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
    if [[ -x "$ROOT/.venv/bin/python" ]]; then
        PYTHON="$ROOT/.venv/bin/python"
    else
        PYTHON="$(command -v python3)"
    fi
fi
DEVICE="${DEVICE:-auto}"
CODE="$ROOT/src/hgsdp_one_group"
LOGS="$ROOT/outputs/one_group/logs"
STAMP="$(date +%d-%m-%Y_%H-%M)"
mkdir -p "$LOGS"
DRIVER="$LOGS/${EXPERIMENT}_${STAMP}_driver.log"

echo "[$(date +%T)] experiment $EXPERIMENT: $CONFIGS, python $PYTHON, device $DEVICE" | tee -a "$DRIVER"
PIDS=()
for DATASET in xuetangx oulad; do
    # shellcheck disable=SC2086
    "$PYTHON" "$CODE/train.py" --dataset "$DATASET" --config $CONFIGS --device "$DEVICE" \
        > "$LOGS/${EXPERIMENT}_${STAMP}_${DATASET}.log" 2>&1 &
    PIDS+=("$!")
done

STATUS=0
for PID in "${PIDS[@]}"; do
    wait "$PID" || STATUS=1
done
if [[ $STATUS -ne 0 ]]; then
    echo "[$(date +%T)] a run failed, see $LOGS/${EXPERIMENT}_${STAMP}_*.log" | tee -a "$DRIVER"
    exit 1
fi

"$PYTHON" "$CODE/summarize.py" >> "$DRIVER" 2>&1
if [[ "$EXPERIMENT" == "A" ]]; then
    "$PYTHON" "$CODE/stats.py" >> "$DRIVER" 2>&1
fi
echo "[$(date +%T)] done, tables in $ROOT/outputs/one_group/tables" | tee -a "$DRIVER"
