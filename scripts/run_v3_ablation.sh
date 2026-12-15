#!/usr/bin/env bash
# Chạy HG-SDP (M5_base), HG-SDP_noLearner, HG-SDP_noCourse trên XuetangX rồi OULAD, 5 seed mỗi mô hình,
# sau đó tổng hợp bằng ablation.py. Log ở logs/v3_ablation/.
#
# Chạy nền, thoát SSH được:
#   nohup bash scripts/run_v3_ablation.sh > logs/v3_ablation.out 2>&1 &
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$ROOT/logs/v3_ablation"
mkdir -p "$LOG"
cd "$ROOT/src/hgsdp_v3"

for dataset in xuetangx oulad; do
    # đặt DATASET trong data.py
    sed -i "s/^DATASET = \"[a-z]*\"/DATASET = \"$dataset\"/" data.py
    echo "=== $(date '+%F %T') $dataset: train ==="

    python train.py > "$LOG/train_$dataset.log" 2>&1
    python ablation.py > "$LOG/ablation_$dataset.log" 2>&1

    echo "=== $(date '+%F %T') $dataset: xong ==="
    cat "$LOG/ablation_$dataset.log"
done

# trả data.py về như trong git
sed -i 's/^DATASET = "[a-z]*"/DATASET = "xuetangx"/' data.py
echo "=== $(date '+%F %T') HOÀN TẤT ==="
