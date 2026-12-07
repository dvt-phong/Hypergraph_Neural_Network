#!/usr/bin/env bash
# Every HG-SDP v2 experiment (KeHoach_ThucNghiem_HG-SDP.md) with one command, in the background:
#   bash scripts/run_hgsdp_v2_all.sh                 (conda env graph24, device auto)
#   CONDA_ENV=other DEVICE=cuda bash scripts/run_hgsdp_v2_all.sh
#   SKIP_SMOKE=1 bash scripts/run_hgsdp_v2_all.sh    (smoke test already done)
# Steps, stopping at the first failure:
#   0. checks: clean commit of src/ and scripts/, python, torch, sklearn, scipy, data files
#   1. diagnostics of the learner-node framework       -> outputs/hgsdp_v2/tables/diag_enc.csv
#   2. smoke test of every model (OULAD seed 1, 20 epochs; learner split; XuetangX 2 epochs) in /tmp
#   3. batches 1 -> 4 (330 runs): V2_1, V2_2, V2_3, V2_4  -> outputs/hgsdp_v2/{runs,predictions,tables}
# Everything is written to outputs/hgsdp_v2/logs/ALL_<stamp>.log (the batch logs sit next to it).
# Follow it with:  tail -f outputs/hgsdp_v2/logs/ALL_*.log
# Stop it with:    pkill -f run_hgsdp_v2_all.sh; pkill -f run_one_group.sh; pkill -f "hgsdp_(v2|one_group)/train.py"

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGS="$ROOT/outputs/hgsdp_v2/logs"
CONDA_ENV="${CONDA_ENV:-graph24}"
export DEVICE="${DEVICE:-auto}"

# Relaunch in the background (nohup), so closing the terminal does not stop the runs.
if [[ "${HGSDP_V2_BACKGROUND:-}" != 1 ]]; then
    mkdir -p "$LOGS"
    LOG="$LOGS/ALL_$(date +%d-%m-%Y_%H-%M).log"
    HGSDP_V2_BACKGROUND=1 nohup bash "${BASH_SOURCE[0]}" "$@" > "$LOG" 2>&1 &
    echo "started in the background (pid $!), log: $LOG"
    echo "follow it with: tail -f $LOG"
    exit 0
fi

step() {
    echo; echo "[$(date '+%d-%m-%Y %H:%M:%S')] ===== $*"
}

step "0. checks"
if command -v conda > /dev/null && [[ "${CONDA_DEFAULT_ENV:-}" != "$CONDA_ENV" ]]; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
fi
export PYTHON="${PYTHON:-$(command -v python || command -v python3)}"
echo "conda env ${CONDA_DEFAULT_ENV:-none}, python $PYTHON, device $DEVICE"
"$PYTHON" -c "import torch, sklearn, scipy, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), \
'| sklearn', sklearn.__version__, '| scipy', scipy.__version__, '| numpy', numpy.__version__)"
if [[ -n "$(git -C "$ROOT" status --porcelain -- src scripts)" ]]; then
    echo "uncommitted changes in src/ or scripts/: commit first (one commit for the whole run)" >&2
    git -C "$ROOT" status --short -- src scripts >&2
    exit 1
fi
echo "commit $(git -C "$ROOT" rev-parse --short HEAD): $(git -C "$ROOT" log -1 --format=%s)"
for FILE in data/processed/simple/x59_s{1,11,111,1111,11111}.npz data/processed/oulad/x55_s{1,11,111,1111,11111}.npz \
            data/raw/xuetangx/course_info.csv; do
    [[ -f "$ROOT/$FILE" ]] || { echo "missing $FILE" >&2; exit 1; }
done
echo "data files found"

step "1. diagnostics"
bash "$ROOT/scripts/run_one_group.sh" v2diag

if [[ "${SKIP_SMOKE:-}" != 1 ]]; then
    step "2. smoke test (stops here if a model fails or a check of M5 does not match)"
    bash "$ROOT/scripts/run_one_group.sh" v2smoke
else
    step "2. smoke test skipped (SKIP_SMOKE=1)"
fi

for BATCH in V2_1 V2_2 V2_3 V2_4; do
    step "3. batch $BATCH"
    bash "$ROOT/scripts/run_one_group.sh" "$BATCH"
done

step "done: tables in outputs/hgsdp_v2/tables"
ls -l "$ROOT/outputs/hgsdp_v2/tables"
