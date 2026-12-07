#!/usr/bin/env bash
# Official run of every HG-SDP v2 experiment (KeHoach_ThucNghiem_HG-SDP.md) with one command. The script
# activates the project virtual environment itself (source .venv/bin/activate) and runs .venv/bin/python:
#   bash scripts/run_hgsdp_v2_all.sh                 (.venv of the repository, device auto)
#   VENV=/path/to/venv bash scripts/run_hgsdp_v2_all.sh
#   DEVICE=cuda bash scripts/run_hgsdp_v2_all.sh
#   SKIP_SMOKE=1 bash scripts/run_hgsdp_v2_all.sh    (smoke test already done)
# The run is detached from the terminal (setsid + nohup): it goes on after the SSH session is closed.
# Steps, stopping at the first failure:
#   0. checks: clean commit of src/ and scripts/, python, torch, sklearn, scipy, data files
#   1. diagnostics of the learner-node framework       -> outputs/hgsdp_v2/tables/diag_enc.csv
#   2. smoke test of every model (OULAD seed 1, 20 epochs; learner split; XuetangX 2 epochs) in /tmp
#   3. batches 1 -> 4 (330 runs): V2_1, V2_2, V2_3, V2_4  -> outputs/hgsdp_v2/{runs,predictions,tables}
# Everything is written to outputs/hgsdp_v2/logs/ALL_<stamp>.log (the batch logs sit next to it).
# Follow it with:  tail -f outputs/hgsdp_v2/logs/ALL_*.log
# Runs done:       find outputs/hgsdp_v2 -path '*runs*' -name '*_seed*.json' | wc -l     (of 330)
# Is it running:   ps -o pid,etime,cmd -g "$(cat outputs/hgsdp_v2/logs/ALL.pid)"
# Stop it:         kill -- -"$(cat outputs/hgsdp_v2/logs/ALL.pid)"      (the whole process group)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGS="$ROOT/outputs/hgsdp_v2/logs"
export DEVICE="${DEVICE:-auto}"
VENV="${VENV:-$ROOT/.venv}"
if [[ ! -f "$VENV/bin/activate" ]]; then
    echo "no virtual environment at $VENV (expected $VENV/bin/activate); set VENV=..." >&2
    exit 1
fi
set +u                                       # activate may read unset variables
# shellcheck disable=SC1091
source "$VENV/bin/activate"
set -u
# the interpreter of the venv (bin/python, else bin/python3, else bin/python3.*), never the python of conda base
PYTHON=""
for CANDIDATE in "$VENV/bin/python" "$VENV/bin/python3" "$VENV"/bin/python3.*; do
    if [[ -x "$CANDIDATE" && "$CANDIDATE" != *-config ]]; then PYTHON="$CANDIDATE"; break; fi
done
if [[ -z "$PYTHON" ]]; then
    echo "no python in $VENV/bin:" >&2; ls -l "$VENV/bin" >&2
    exit 1
fi
export PYTHON

# Relaunch detached: own session (setsid, no controlling terminal, so no SIGHUP when SSH closes), nohup,
# stdin from /dev/null. The detached run writes its own process group id to logs/ALL.pid ($! is not used:
# setsid may fork, and then $! is a process that has already exited).
if [[ "${HGSDP_V2_BACKGROUND:-}" != 1 ]]; then
    mkdir -p "$LOGS"
    if [[ -f "$LOGS/ALL.pid" ]] && kill -0 "$(cat "$LOGS/ALL.pid")" 2> /dev/null; then
        echo "a run is already going on (pid $(cat "$LOGS/ALL.pid")); stop it first or wait" >&2
        exit 1
    fi
    LOG="$LOGS/ALL_$(date +%d-%m-%Y_%H-%M).log"
    rm -f "$LOGS/ALL.pid"
    HGSDP_V2_BACKGROUND=1 setsid nohup bash "${BASH_SOURCE[0]}" "$@" > "$LOG" 2>&1 < /dev/null &
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        [[ -s "$LOGS/ALL.pid" ]] && break
        sleep 1
    done
    echo "started, detached from this terminal (process group $(cat "$LOGS/ALL.pid" 2> /dev/null || echo ?)), python $PYTHON"
    echo "log:    tail -f $LOG"
    echo "done:   find outputs/hgsdp_v2 -path '*runs*' -name '*_seed*.json' | wc -l     (of 330)"
    echo "stop:   kill -- -\"\$(cat outputs/hgsdp_v2/logs/ALL.pid)\""
    exit 0
fi

# Detached run: keep its process group id (= its session id after setsid) for "kill -- -<id>"; remove it at exit.
# field 5 of /proc/<pid>/stat is the process group id (no need for ps, which minimal containers lack)
awk '{print $5}' "/proc/$$/stat" > "$LOGS/ALL.pid"
trap 'rm -f "$LOGS/ALL.pid"' EXIT

step() {
    echo; echo "[$(date '+%d-%m-%Y %H:%M:%S')] ===== $*"
}

step "0. checks"
echo "venv ${VIRTUAL_ENV:-none}, python $PYTHON, device $DEVICE"
# compare real paths (/home/... may be a link to /data/...)
if [[ "$("$PYTHON" -c 'import os, sys; print(os.path.realpath(sys.prefix))')" != "$(cd "$VENV" && pwd -P)" ]]; then
    echo "$PYTHON does not run inside $VENV" >&2
    exit 1
fi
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
