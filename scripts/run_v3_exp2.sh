#!/usr/bin/env bash
# Thực nghiệm 2 của HG-SDP v3, trên XuetangX rồi OULAD, 5 seed, 1000 epoch:
#   ablation w/o h (noEnrollment), Mean vs Attention (attCourse, attLearner, att),
#   Include vs Exclude target (include, includeEmpty).
# train.py bỏ qua mô hình/seed đã có kết quả (HG-SDP, noLearner, noCourse của lần trước).
# Mỗi dataset: check_models.py (dừng nếu sai) -> train.py -> ablation.py -> analysis.py. Log ở logs/v3_exp2/.
#
# Chạy nền, thoát SSH được:
#   nohup bash scripts/run_v3_exp2.sh > logs/v3_exp2.out 2>&1 &
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$ROOT/logs/v3_exp2"
mkdir -p "$LOG"
cd "$ROOT/src/hgsdp_v3"

for dataset in xuetangx oulad; do
    # đặt DATASET trong data.py
    sed -i "s/^DATASET = \"[a-z]*\"/DATASET = \"$dataset\"/" data.py
    echo "=== $(date '+%F %T') $dataset: kiểm tra mô hình ==="
    python check_models.py > "$LOG/check_$dataset.log" 2>&1 || { cat "$LOG/check_$dataset.log"; exit 1; }
    tail -n 1 "$LOG/check_$dataset.log"

    echo "=== $(date '+%F %T') $dataset: train ==="
    python train.py > "$LOG/train_$dataset.log" 2>&1
    python ablation.py > "$LOG/ablation_$dataset.log" 2>&1
    python analysis.py > "$LOG/analysis_$dataset.log" 2>&1

    echo "=== $(date '+%F %T') $dataset: xong ==="
    cat "$LOG/ablation_$dataset.log" "$LOG/analysis_$dataset.log"
done

# trả data.py về như trong git
sed -i 's/^DATASET = "[a-z]*"/DATASET = "xuetangx"/' data.py
echo "=== $(date '+%F %T') HOÀN TẤT ==="
