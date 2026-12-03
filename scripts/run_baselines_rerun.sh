#!/usr/bin/env bash
# Rerun the deep baselines with the checkpoint of the best validation AUC (as M), all at once and in
# the background (nohup + setsid, no tmux): the runs go on after the SSH session is closed.
# CFIN, CA-TFHN, MST-GCN on XuetangX and OULAD (VARIANT=x59) and the full versions on XuetangX
# (VARIANT=orig), 5 seeds each. The epochs stay the authors' (27 / 15 or 103 on OULAD / 8); only the
# scored epoch changes, from the last one to the best on validation.
#
#   bash scripts/run_baselines_rerun.sh
#   GPUS="0 1" bash scripts/run_baselines_rerun.sh          (runs spread over these GPUs in turn)
#   PY_CFIN=... PY_CATFHN=... PY_MSTGCN=... bash scripts/run_baselines_rerun.sh   (python of each env)
#
# Before: the features / graph caches of every run already exist (the "features" stage of each run
# script, unchanged by this rerun). The script
#   1. moves the old outputs of the 9 runs to outputs/_old_last_epoch_<stamp>/ (results.csv appends,
#      so old and new rows would otherwise mix);
#   2. runs "setup" of every clone once (reset to the pinned commit + the current patch), before the
#      runs start, because the XuetangX and OULAD runs of one model share a clone;
#   3. starts the 9 "full" runs in parallel in one detached process group, waits for them, writes the
#      exit code of each run to status.txt and then the two baseline summaries.
# Everything goes to outputs/logs/rerun_<stamp>/: <run>.log, status.txt, summary_*.log, driver.log.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CONDA_BASE="$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")"
PY_CFIN="${PY_CFIN:-$CONDA_BASE/envs/cfin/bin/python}"
PY_CATFHN="${PY_CATFHN:-$CONDA_BASE/envs/catfhn/bin/python}"
PY_MSTGCN="${PY_MSTGCN:-$CONDA_BASE/envs/graph/bin/python}"
PY_SUMMARY="${PY_SUMMARY:-$PY_MSTGCN}"                 # pandas + scikit-learn for baseline/summary.py
for py in "$PY_CFIN" "$PY_CATFHN" "$PY_MSTGCN" "$PY_SUMMARY"; do
    [[ -x "$py" ]] || { echo "Missing python $py (set PY_CFIN / PY_CATFHN / PY_MSTGCN / PY_SUMMARY)" >&2; exit 1; }
done
read -r -a GPU_LIST <<< "${GPUS:-0}"

STAMP="$(date +%d-%m-%Y_%H-%M)"
OLD="$ROOT/outputs/_old_last_epoch_$STAMP"
LOGS="$ROOT/outputs/logs/rerun_$STAMP"
mkdir -p "$LOGS"

# name | run script | python | DATASET | VARIANT | output folder
RUNS=(
    "cfin|CFIN/run_cfin.sh|$PY_CFIN|xuetangx|x59|outputs/baselines/CFIN"
    "cfin_oulad|CFIN/run_cfin.sh|$PY_CFIN|oulad|x59|outputs/oulad/baselines/CFIN"
    "cfin_orig|CFIN/run_cfin.sh|$PY_CFIN|xuetangx|orig|outputs/baselines/CFIN_orig"
    "catfhn|CA-TFHN/run_catfhn.sh|$PY_CATFHN|xuetangx|x59|outputs/baselines/CA-TFHN"
    "catfhn_oulad|CA-TFHN/run_catfhn.sh|$PY_CATFHN|oulad|x59|outputs/oulad/baselines/CA-TFHN"
    "catfhn_orig|CA-TFHN/run_catfhn.sh|$PY_CATFHN|xuetangx|orig|outputs/baselines/CA-TFHN_orig"
    "mstgcn|MST-GCN/run_mstgcn.sh|$PY_MSTGCN|xuetangx|x59|outputs/baselines/MST-GCN"
    "mstgcn_oulad|MST-GCN/run_mstgcn.sh|$PY_MSTGCN|oulad|x59|outputs/oulad/baselines/MST-GCN"
    "mstgcn_orig|MST-GCN/run_mstgcn.sh|$PY_MSTGCN|xuetangx|orig|outputs/baselines/MST-GCN_orig"
)

# 1. Old outputs aside (graph caches and features live in the clones, they are kept).
for run in "${RUNS[@]}"; do
    IFS='|' read -r name script py dataset variant out <<< "$run"
    if [[ -d "$ROOT/$out" ]]; then
        mkdir -p "$(dirname "$OLD/${out#outputs/}")"
        mv "$ROOT/$out" "$OLD/${out#outputs/}"
        echo "moved $out -> ${OLD#$ROOT/}/${out#outputs/}"
    fi
done

# 2. setup once per clone (x59 and orig have their own clone).
for run in "${RUNS[@]}"; do
    IFS='|' read -r name script py dataset variant out <<< "$run"
    [[ "$dataset" == "oulad" ]] && continue                 # same clone as the XuetangX x59 run
    echo "setup $name"
    ( cd "$ROOT" && VARIANT="$variant" PY="$py" bash "baseline/$script" setup )
done

# 3. Driver: every run in the background, wait for all, status and summaries.
DRIVER="$LOGS/driver.sh"
{
    echo "#!/usr/bin/env bash"
    echo "cd '$ROOT'"
    echo "declare -A PIDS"
    index=0
    for run in "${RUNS[@]}"; do
        IFS='|' read -r name script py dataset variant out <<< "$run"
        gpu="${GPU_LIST[$((index % ${#GPU_LIST[@]}))]}"
        echo "CUDA_VISIBLE_DEVICES=$gpu DATASET=$dataset VARIANT=$variant PY='$py' bash baseline/$script full > '$LOGS/$name.log' 2>&1 &"
        echo "PIDS[$name]=\$!; echo \"\$(date '+%F %T') started $name (GPU $gpu, pid \$!)\""
        index=$((index + 1))
    done
    echo "for name in \"\${!PIDS[@]}\"; do"
    echo "    if wait \"\${PIDS[\$name]}\"; then code=0; else code=\$?; fi"
    echo "    echo \"\$name exit=\$code\" >> '$LOGS/status.txt'; echo \"\$(date '+%F %T') \$name finished, exit \$code\""
    echo "done"
    echo "'$PY_SUMMARY' baseline/summary.py > '$LOGS/summary_xuetangx.log' 2>&1"
    echo "'$PY_SUMMARY' baseline/summary.py --results-dir outputs/oulad/baselines --x-dir data/processed/oulad --x-name x55 > '$LOGS/summary_oulad.log' 2>&1"
    echo "echo \"\$(date '+%F %T') ALL DONE\" | tee -a '$LOGS/status.txt'"
} > "$DRIVER"
chmod +x "$DRIVER"

# setsid: own session, so closing the SSH terminal (SIGHUP) does not stop it; nohup as a second guard.
nohup setsid bash "$DRIVER" > "$LOGS/driver.log" 2>&1 < /dev/null &
echo "$!" > "$LOGS/driver.pid"

echo
echo "Started ${#RUNS[@]} runs in the background (GPUs: ${GPU_LIST[*]}). Safe to log out."
echo "  progress:  cat $LOGS/driver.log; cat $LOGS/status.txt"
echo "  one run:   tail -f $LOGS/cfin.log            (names: cfin cfin_oulad cfin_orig catfhn ... mstgcn_orig)"
echo "  finished:  'ALL DONE' in $LOGS/status.txt, then:"
echo "             cat $LOGS/summary_xuetangx.log $LOGS/summary_oulad.log"
echo "  stop all:  kill -- -\$(cat $LOGS/driver.pid)"
