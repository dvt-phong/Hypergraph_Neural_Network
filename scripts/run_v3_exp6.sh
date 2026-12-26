#!/usr/bin/env bash
# Thực nghiệm 6 của HG-SDP v3, trên XuetangX rồi OULAD, 5 seed, 1000 epoch: p gồm những gì?
#   HG-SDP_contextH: p = mean h ở các khóa khác (không có q_e'), z = [h ‖ q_e ‖ p].
#   HG-SDP_contextQ: p = mean q_e' ở các khóa khác (không có h), z = [h ‖ q_e ‖ p].
# train.py bỏ qua mô hình/seed đã có kết quả (mọi mô hình của thực nghiệm 1–5), nên chỉ chạy hai mô hình này.
# Bảng kết quả: context_parts_scores.csv, context_parts_tests.csv.
# Mỗi dataset: check_models.py (dừng nếu sai) -> train.py -> ablation.py -> analysis.py. Log ở logs/v3_exp6/.
#
# Chạy nền, thoát SSH được:
#   nohup bash scripts/run_v3_exp6.sh > logs/v3_exp6.out 2>&1 &
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$ROOT/logs/v3_exp6"
mkdir -p "$LOG"
cd "$ROOT/src/hgsdp_v3"

for dataset in xuetangx oulad; do
    # đặt DATASET trong data.py
    sed -i "s/^DATASET = \"[a-z]*\"/DATASET = \"$dataset\"/" data.py
    echo "=== $(date '+%F %T') $dataset: kiểm tra mô hình ==="
    # kiểm tra trên CPU: mô hình attention cần ~4.7 GiB, GPU dùng chung có thể không đủ
    CUDA_VISIBLE_DEVICES="" python check_models.py > "$LOG/check_$dataset.log" 2>&1 || { cat "$LOG/check_$dataset.log"; exit 1; }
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
