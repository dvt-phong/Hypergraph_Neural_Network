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
#   bash scripts/run_one_group.sh tables    tables 1–7 again from the runs done so far, printed
#
# ACM (low-pass G, high-pass Δ = I − G, identity I). Version A: three branches joined at the end;
# version B (acm_b): two adaptive filterbank layers, the channels mixed per node with α.
#   bash scripts/run_one_group.sh b3course  step 0a: XGBoost + mean of X over the course (both datasets)
#   nohup bash scripts/run_one_group.sh ACM_DIAG > /dev/null 2>&1 &
#                                           step 0: MLP(Δ·X), MLP(G·X) (20 runs); MLP(X) is wo_hgnn
#   nohup bash scripts/run_one_group.sh ACM > /dev/null 2>&1 &
#                                           step 1: acm_a (10 runs), compared with full of experiment A
#   nohup bash scripts/run_one_group.sh ACM_B > /dev/null 2>&1 &
#                                           step 1: acm_b (10 runs)
#   nohup bash scripts/run_one_group.sh ACM_ABL > /dev/null 2>&1 &
#                                           ablation of A: acm_a_wo_l, acm_a_wo_i (20 runs)
#   nohup bash scripts/run_one_group.sh ACM_B_ABL > /dev/null 2>&1 &
#                                           step 2, ablation of B: w/o H, w/o L, w/o I, fixed α, + MLP (50 runs)
#   nohup bash scripts/run_one_group.sh ACM_B_SENS > /dev/null 2>&1 &
#                                           step 3: T 1/5/10, layers 1/3, d 32/64/256, dropout .1/.5 (100 runs)
#   nohup bash scripts/run_one_group.sh ACM_B_AUX > /dev/null 2>&1 &
#                                           later, optional: acm_b + per-channel auxiliary losses, λ = 0.1 (10 runs)
#   "tables" adds, once the runs are complete: AUC inside every course (table 5), DeLong acm_a vs full,
#   acm_b vs acm_b_wo_h and acm_b vs full (table 3), sensitivity of acm_b (table 6), α of acm_b (table 7).
#
# Every experiment: XuetangX and OULAD run side by side, the configs of one dataset one after the other; at the
# end the tables are written (and the significance tests after A). DEVICE=cuda|cpu|auto (default auto).
# GROUP=course (default), GROUP=object or GROUP=user chooses the hyperedge group of every step, e.g.
#   GROUP=object bash scripts/run_one_group.sh smoke
#   GROUP=object nohup bash scripts/run_one_group.sh A > /dev/null 2>&1 &
# Results: outputs/one_group (Course), outputs/one_group_object, outputs/one_group_user: runs, predictions, tables,
# logs/<A|B>_<stamp>_*.log
#
# HG-SDP v2 (src/hgsdp_v2, KeHoach_ThucNghiem_HG-SDP.md), Course only, results always in outputs/hgsdp_v2
# (GROUP is ignored); the steps above are unchanged:
#   bash scripts/run_one_group.sh v2diag    diagnostics of the learner-node framework -> tables/diag_enc.csv
#   bash scripts/run_one_group.sh v2smoke [models]
#                                           quick test of every model (OULAD seed 1, 20 epochs; learner split;
#                                           XuetangX 2 epochs for memory), results in /tmp/hgsdp_v2_smoke
#   nohup bash scripts/run_one_group.sh V2_ALL > /dev/null 2>&1 &
#                                           batches 1 -> 4 one after the other (330 runs), stops at the first failure
#   or one batch at a time (5 seeds, both datasets; every batch needs a clean commit):
#     V2_1  M0 (rerun with hgsdp_one_group/train.py, config full), M1, C1, C2, M5_base     (50 runs)
#     V2_2  M2, M3, M4, M5 (attention + SupCon), C3                                       (50 runs)
#     V2_3  sensitivity: K 1/2/8 (M2, M4); λ .05/.2/.5 and τ .07/.5 (M4, M5)             (160 runs)
#     V2_4  M5_base_causal, M5_causal; learner split: M0v2, C2, M4, M5_base, M5            (70 runs)
#     V2_5  C4, M5_base_causal, C3_causal, C4_nox, M5_relu (advisor's check, 2026-12-08)    (50 runs)
#     V2_6  ablation of M5_base: noP, noQ, hOnly, pNoQ  -> tables/ablation.csv              (40 runs)
#     V2_7  sensitivity of M5_base: hidden_dim 32/64/256, dropout 0/.1/.5,
#           learning_rate 1e-4/5e-4/5e-3, weight_decay 0/1e-4/1e-3 -> tables/sensitivity.csv (120 runs)
#     V2_8  advisor's list of 2026-12-09, XuetangX only (OULAD on hold): ablation A1–A4, rewiring rwC / rwU,
#           C4_long, M5_base_long, C4_std_long (45 runs); learner split M0v2, M5_base, M5_base_causal (15 runs);
#           XGBoost on the C4 input; GRU and XGBoost on the learner split; then every table, including
#           baselines.csv (+ CA-TFHN, XGBoost_C4), baselines_causal.csv, baselines_learner.csv, by_courses.csv
#   bash scripts/run_one_group.sh v2tables  tables/main.csv, significance.csv, sensitivity.csv, robustness.csv
#   logs: outputs/hgsdp_v2/logs/<batch>_<stamp>_{driver,xuetangx,oulad}.log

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
CONFIGS_ACM="acm_a"
CONFIGS_ACM_ABL="acm_a_wo_l acm_a_wo_i"
CONFIGS_ACM_DIAG="mlp_dx mlp_gx"
CONFIGS_ACM_B="acm_b"
CONFIGS_ACM_B_ABL="acm_b_wo_h acm_b_wo_l acm_b_wo_i acm_b_fixed acm_b_mlp"
CONFIGS_ACM_B_SENS="acm_b_t1 acm_b_t5 acm_b_t10 acm_b_l1 acm_b_l3 acm_b_dh32 acm_b_dh64 acm_b_dh256 acm_b_do0.1 acm_b_do0.5"
CONFIGS_ACM_B_AUX="acm_b_aux"
EXPERIMENTS="A B ACM_DIAG ACM ACM_B ACM_ABL ACM_B_ABL ACM_B_SENS ACM_B_AUX"
DATASETS="xuetangx oulad"
SEED_COUNT=5

# True when every run of these configs (both datasets, 5 seeds) is there.
complete() {
    [[ $(count_runs "$1" "$DATASETS") -eq $(($(echo $1 | wc -w) * 2 * SEED_COUNT)) ]]
}

# Print tables 1–7. The significance tests and the within-course AUC need every A run; a pair with
# ACM is added once its runs are complete.
tables() {
    "$PYTHON" "$CODE/summarize.py" --group "$GROUP"
    local pairs="full:wo_hgnn full:wo_mlp"
    if complete "acm_a"; then pairs="$pairs acm_a:full"; fi
    if complete "acm_b"; then pairs="$pairs acm_b:full"; fi
    if complete "acm_b acm_b_wo_h"; then pairs="$pairs acm_b:acm_b_wo_h"; fi
    if complete "$CONFIGS_A"; then
        # shellcheck disable=SC2086
        "$PYTHON" "$CODE/stats.py" --group "$GROUP" --pairs $pairs > /dev/null
        "$PYTHON" "$CODE/within_course.py" --group "$GROUP"
    else
        echo "tables 3 and 5 skipped: experiment A has $(count_runs "$CONFIGS_A" "$DATASETS") of $((3 * 2 * SEED_COUNT)) runs"
    fi
    if complete "acm_b"; then
        "$PYTHON" "$CODE/alpha.py" --group "$GROUP"
    fi
    for TABLE in table1_ablation table2_sensitivity table3_significance table4_acm table5_within_course \
                 table6_acm_b_sensitivity table7_alpha; do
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
    for EXPERIMENT in $EXPERIMENTS; do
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
        "$PYTHON" "$CODE/train.py" --group "$GROUP" --dataset "$DATASET" --config $CONFIGS_A acm_a acm_b --seeds 1 \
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

# Step 0a of ACM: XGBoost on [X ‖ mean of X over the node's course] (B3 with the Course group only).
b3course() {
    "$PYTHON" "$ROOT/baseline/ML/XGBoost.py" --group-stats course \
        --output-dir "$ROOT/outputs/baselines/XGBoost_group_course"
    "$PYTHON" "$ROOT/baseline/ML/XGBoost.py" --x-dir "$ROOT/data/processed/oulad" --x-name x55 --group-stats course \
        --output-dir "$ROOT/outputs/oulad/baselines/XGBoost_group_course"
    for RESULTS in "$ROOT/outputs/baselines/XGBoost_group_course/results.csv" \
                   "$ROOT/outputs/oulad/baselines/XGBoost_group_course/results.csv"; do
        "$PYTHON" -c "
import csv, sys, statistics as s
rows = list(csv.DictReader(open(sys.argv[1], encoding='utf-8')))
v = [float(r['test_auc']) for r in rows]
print(sys.argv[1], f'{len(v)} seeds, test AUC {s.mean(v):.4f} ± {s.stdev(v):.4f}')" "$RESULTS"
    done
}

# ---- HG-SDP v2 (src/hgsdp_v2) ----
V2_CODE="$ROOT/src/hgsdp_v2"
V2_OUT="$ROOT/outputs/hgsdp_v2"
V2_SMOKE="/tmp/hgsdp_v2_smoke"
V2_FILTER="\[(setup|check|test)\]|Error|Traceback|check M5|unknown model"

# Model list of a batch, from src/hgsdp_v2/settings.py (BATCH_1, BATCH_2, BATCH_3, BATCH_4_CAUSAL, BATCH_4_LEARNER).
v2_models() {
    "$PYTHON" "$V2_CODE/settings.py" "$1"
}

v2_environment() {
    echo "commit $(git -C "$ROOT" rev-parse --short HEAD), venv ${VIRTUAL_ENV:-none}, conda env ${CONDA_DEFAULT_ENV:-none}, python $PYTHON, device $DEVICE"
    "$PYTHON" -c "import platform, torch; print('python', platform.python_version(), 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
}

# Quick test, results in /tmp/hgsdp_v2_smoke (never in outputs/). With models: only these, OULAD, seed 1, 20 epochs.
# Without: (1) OULAD, seed 1, 20 epochs: batches 1, 2 and the causal models of batch 4; (2) OULAD, learner split:
# M0v2 and M5; (3) XuetangX, 2 epochs: M2, M4, M5, M5_causal (memory and time on the large dataset).
v2smoke() {
    v2_environment
    rm -rf "$V2_SMOKE"
    local models="$*"
    if [[ -z "$models" ]]; then
        models="$(v2_models BATCH_1) $(v2_models BATCH_2) $(v2_models BATCH_4_CAUSAL)"
    fi
    # shellcheck disable=SC2086
    "$PYTHON" "$V2_CODE/train.py" --dataset oulad --model $models --seeds 1 --epochs 20 --device "$DEVICE"         --out "$V2_SMOKE" 2>&1 | grep -E "$V2_FILTER" | grep -v "settings="
    if [[ $# -eq 0 ]]; then
        "$PYTHON" "$V2_CODE/train.py" --dataset oulad --model M0v2 M5 --seeds 1 --epochs 20 --split learner             --device "$DEVICE" --out "$V2_SMOKE/learner_split" 2>&1 | grep -E "$V2_FILTER" | grep -v "settings="
        "$PYTHON" "$V2_CODE/train.py" --dataset xuetangx --model M2 M4 M5 M5_causal --seeds 1 --epochs 2             --device "$DEVICE" --out "$V2_SMOKE" 2>&1 | grep -E "$V2_FILTER" | grep -v "settings="
        if command -v nvidia-smi > /dev/null; then
            nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
        fi
    fi
    echo; echo "== smoke tables (seed 1 only; XuetangX rows are 2 epochs)"
    "$PYTHON" "$V2_CODE/summarize.py" --out "$V2_SMOKE" --all-models
}

v2tables() {
    "$PYTHON" "$V2_CODE/summarize.py" --out "$V2_OUT"
}

# v2batch NAME "models" [with_m0] [split]: XuetangX and OULAD side by side, the models one after the other,
# 5 seeds. with_m0 = yes: M0 first, with the unchanged hgsdp_one_group/train.py (config full).
# split = learner: every enrollment of a learner in the same split, results in outputs/hgsdp_v2/learner_split.
v2batch() {
    local batch="$1" models="$2" with_m0="${3:-no}" split="${4:-enrollment}" stamp driver out="$V2_OUT"
    if [[ "$split" == learner ]]; then out="$V2_OUT/learner_split"; fi
    if [[ -n "$(git -C "$ROOT" status --porcelain -- src scripts)" ]]; then
        echo "uncommitted changes in src/ or scripts/: commit first, one commit per batch" >&2
        exit 1
    fi
    stamp="$(date +%d-%m-%Y_%H-%M)"
    mkdir -p "$V2_OUT/logs"
    driver="$V2_OUT/logs/${batch}_${stamp}_driver.log"
    { echo "[$(date +%T)] batch $batch ($split split): $([[ $with_m0 == yes ]] && echo "M0 ")$models"
      v2_environment; } | tee -a "$driver"
    local pids=() dataset
    for dataset in $DATASETS; do
        # shellcheck disable=SC2086
        { if [[ "$with_m0" == yes ]]; then
              "$PYTHON" "$CODE/train.py" --group course --dataset "$dataset" --config full --device "$DEVICE"                   --out "$V2_OUT" || exit 1
          fi
          "$PYTHON" "$V2_CODE/train.py" --dataset "$dataset" --model $models --split "$split" --device "$DEVICE"               --out "$out"
        } > "$V2_OUT/logs/${batch}_${stamp}_${dataset}.log" 2>&1 &
        pids+=("$!")
    done
    local failed=0 pid
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    if [[ $failed -ne 0 ]]; then
        echo "[$(date +%T)] a run failed, see $V2_OUT/logs/${batch}_${stamp}_*.log" | tee -a "$driver"
        exit 1
    fi
    v2tables >> "$driver" 2>&1
    echo "[$(date +%T)] batch $batch done, tables in $V2_OUT/tables" | tee -a "$driver"
}

v2batch1() { v2batch V2_1 "$(v2_models BATCH_1)" yes; }
v2batch2() { v2batch V2_2 "$(v2_models BATCH_2)"; }
v2batch3() { v2batch V2_3 "$(v2_models BATCH_3)"; }
v2batch5() { v2batch V2_5 "$(v2_models BATCH_5)"; }
v2batch6() { v2batch V2_6 "$(v2_models BATCH_6)"; }
v2batch7() { v2batch V2_7 "$(v2_models BATCH_7)"; }
# Batch 8 (advisor's list, 2026-12-09), XuetangX only. Baselines write seed<s>_test.csv; a model whose 5 seeds are
# already there is skipped.
v2baseline() {      # v2baseline NAME OUT_DIR COMMAND...   (skip when the 5 test files exist)
    local name="$1" dir="$2" missing="" seed
    shift 2
    for seed in 1 11 111 1111 11111; do [[ -f "$dir/seed${seed}_test.csv" ]] || missing="$missing $seed"; done
    if [[ -z "$missing" ]]; then echo "[$(date +%T)] $name: 5 seeds already in $dir"; return 0; fi
    echo "[$(date +%T)] $name: seeds$missing -> $dir"
    # shellcheck disable=SC2086
    "$@" --output-dir "$dir" --seeds $missing || { echo "[$(date +%T)] $name FAILED"; return 1; }
}

v2batch8() {
    local driver
    DATASETS="xuetangx"
    v2batch V2_8 "$(v2_models BATCH_8)"
    v2batch V2_8_learner "$(v2_models BATCH_8_LEARNER)" no learner
    driver="$V2_OUT/logs/V2_8_baselines_$(date +%d-%m-%Y_%H-%M).log"
    {
        local learner_x="$ROOT/data/processed/simple_learner"
        "$PYTHON" "$V2_CODE/make_learner_split.py" --dataset xuetangx
        v2baseline XGBoost_C4 "$ROOT/outputs/baselines/XGBoost_C4" "$PYTHON" "$ROOT/baseline/ML/XGBoost.py" --context c4
        v2baseline XGBoost_learner "$ROOT/outputs/baselines_learner/XGBoost" "$PYTHON" "$ROOT/baseline/ML/XGBoost.py"             --x-dir "$learner_x"
        v2baseline GRU_learner "$ROOT/outputs/baselines_learner/GRU" "$PYTHON" "$ROOT/baseline/DL/sequence.py"             --model GRU --x-dir "$learner_x"
        ls "$ROOT"/outputs/baselines/CA-TFHN/seed*_test.csv 2> /dev/null | wc -l | xargs echo "CA-TFHN XuetangX test files:" 
        echo "(if fewer than 5: PY=<python of the CA-TFHN env> bash baseline/CA-TFHN/run_catfhn.sh full, then v2tables8)"
        v2tables8
    } 2>&1 | tee "$driver"
}

v2tables8() {
    v2tables
    ( cd "$V2_CODE"       && "$PYTHON" compare_baselines.py       && "$PYTHON" compare_baselines.py --main M5_base_causal --tag causal --datasets xuetangx       && "$PYTHON" compare_baselines.py --main M5_base --models GRU XGBoost --tag learner --datasets xuetangx              --out "$V2_OUT/learner_split" --baseline-dir "$ROOT/outputs/baselines_learner"       && "$PYTHON" compare_baselines.py --main M5_base_causal --models GRU XGBoost --tag learner_causal              --datasets xuetangx --out "$V2_OUT/learner_split" --baseline-dir "$ROOT/outputs/baselines_learner"       && "$PYTHON" by_courses.py --datasets xuetangx )
}

v2batch4() {
    v2batch V2_4_causal "$(v2_models BATCH_4_CAUSAL)"
    v2batch V2_4_learner "$(v2_models BATCH_4_LEARNER)" no learner
}

COMMAND="${1:-}"
case "$COMMAND" in
    v2diag) "$PYTHON" "$V2_CODE/diag_enc.py" ;;
    v2smoke) v2smoke "${@:2}" ;;
    V2_1) v2batch1 ;;
    V2_2) v2batch2 ;;
    V2_3) v2batch3 ;;
    V2_4) v2batch4 ;;
    V2_5) v2batch5 ;;
    V2_6) v2batch6 ;;
    V2_7) v2batch7 ;;
    V2_67) v2batch6; v2batch7 ;;
    V2_8) v2batch8 ;;
    v2tables8) v2tables8 ;;
    V2_ALL) v2batch1; v2batch2; v2batch3; v2batch4 ;;
    v2tables) v2tables ;;
    smoke) smoke ;;
    b3course) b3course ;;
    status) status ;;
    tables) tables ;;
    *)
        if [[ " $EXPERIMENTS " == *" $COMMAND "* ]]; then
            CONFIGS_OF="CONFIGS_$COMMAND"
            experiment "$COMMAND" "${!CONFIGS_OF}"
        else
            echo "usage: bash scripts/run_one_group.sh smoke|b3course|status|tables|${EXPERIMENTS// /|}|v2diag|v2smoke|V2_1|V2_2|V2_3|V2_4|V2_5|V2_6|V2_7|V2_67|V2_ALL|v2tables" >&2
            exit 1
        fi
        ;;
esac
