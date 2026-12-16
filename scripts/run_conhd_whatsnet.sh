#!/usr/bin/env bash
# Chạy CoNHD rồi WHATsNet, mỗi mô hình trên XuetangX rồi OULAD, 5 seed. Log ở logs/enc/.
# Cần conda env "enc" (baseline/CoNHD/requirements.txt); PY = python của env đó.
#
# Chạy nền, thoát SSH được:
#   PY=$(conda run -n enc which python) nohup bash scripts/run_conhd_whatsnet.sh > logs/enc.out 2>&1 &
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$ROOT/logs/enc"
mkdir -p "$LOG"
export PY="${PY:-python}"

bash "$ROOT/baseline/CoNHD/run_conhd.sh" setup
bash "$ROOT/baseline/WHATsNet/run_whatsnet.sh" setup

for model in CoNHD WHATsNet; do
    script="$ROOT/baseline/CoNHD/run_conhd.sh"
    [ "$model" = "WHATsNet" ] && script="$ROOT/baseline/WHATsNet/run_whatsnet.sh"
    for dataset in xuetangx oulad; do
        echo "=== $(date '+%F %T') $model $dataset ==="
        DATASET=$dataset bash "$script" full > "$LOG/${model}_$dataset.log" 2>&1
        grep -h "Test AUC" "$LOG/${model}_$dataset.log" || true
    done
done
echo "=== $(date '+%F %T') HOÀN TẤT ==="
