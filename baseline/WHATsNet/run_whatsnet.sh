#!/usr/bin/env bash
# WHATsNet (Choe và cs., KDD 2023; github.com/young917/EdgeDependentNodeLabel, commit de5e0c7) làm baseline,
# bản chính của bài: OrderPE (4 độ trung tâm) + PrevQ ở cả hai chiều, scorer sm = ψ([H_e ‖ X_v]),
# siêu tham số như script emailEnron của tác giả.
#
# Thay đổi so với code gốc (whatsnet_changes.patch, mọi chỗ sửa có ghi "(HG-SDP baseline)"):
#   1. Đặc trưng theo cặp: x_{v,e} ghép vào vector riêng của cặp w_{v,e} = [thứ hạng PE ‖ x_{v,e}].
#      WHATsNet đã cộng w_{v,e} vào mọi khối attention trong siêu cạnh (OrderPE); ta đưa thêm w_{v,e}
#      vào bộ phân loại: ψ([H_e ‖ X_v ‖ w_{v,e}]).
#   2. Đặc trưng đỉnh = trung bình x_{v,e} trên các khóa của người học (node_x.npy) thay cho embedding
#      random-walk (walk cần clique, Σ|e|² = 3,3·10⁸ phần tử trên XuetangX); vẫn StandardScaler và
#      bảng embedding học được như bản gốc.
#   3. Chia theo cặp (60/10/30 của từng seed) thay vì theo siêu cạnh; loss và độ đo chỉ trên cặp của tập.
#   4. Chọn checkpoint theo AUC trên validation (gốc: accuracy); ghi seed<s>_test.csv cho compare.py.
#   5. Đổi vòng lặp node2hedgePE O(Σ|e|²) sang tra vị trí, cùng kết quả.
#   Dữ liệu dùng chung với CoNHD (baseline/CoNHD/prepare_data.py).
#
# Môi trường: conda env "enc" của baseline/CoNHD/requirements.txt.
# Chạy từ thư mục gốc của dự án:
#   bash baseline/WHATsNet/run_whatsnet.sh setup     # clone, về đúng commit, áp patch (chạy lại sau git pull)
#   bash baseline/WHATsNet/run_whatsnet.sh data      # như run_conhd.sh data (bỏ qua nếu đã chạy)
#   bash baseline/WHATsNet/run_whatsnet.sh smoke     # seed 1, 2 epoch -> outputs/baselines/WHATsNet/smoke/
#   bash baseline/WHATsNet/run_whatsnet.sh full      # 5 seed -> outputs/baselines/WHATsNet/seed<s>_test.csv
# OULAD: DATASET=oulad bash baseline/WHATsNet/run_whatsnet.sh data|smoke|full -> outputs/oulad/baselines/WHATsNet/
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
DATASET="${DATASET:-xuetangx}"
SEEDS="${SEEDS:-1 11 111 1111 11111}"
PY="${PY:-python}"
case "$PY" in */*) PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")";; esac   # đường dẫn tuyệt đối (có cd bên dưới)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# DGL (conda dglteam) tìm libcusparse.so.11... của cudatoolkit trong <env>/lib
case "$PY" in */bin/*) ENV_LIB="$(dirname "$(dirname "$PY")")/lib";; *) ENV_LIB="${CONDA_PREFIX:-/nonexistent}/lib";; esac
[ -e "$ENV_LIB/libcusparse.so.11" ] && export LD_LIBRARY_PATH="$ENV_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CLONE="$HERE/code"
ENC="$ROOT/data/processed/enc/edge_dependent_node_classification/"
PREPARE="$ROOT/baseline/CoNHD/prepare_data.py"

# batch = số khóa học: XuetangX 247 khóa -> 16 bước/epoch, OULAD 22 khóa -> 11 bước/epoch
if [ "$DATASET" = "oulad" ]; then
    OUT="$ROOT/outputs/oulad/baselines/WHATsNet"; BS="${BS:-2}"
else
    OUT="$ROOT/outputs/baselines/WHATsNet"; BS="${BS:-16}"
fi
STAGE="${1:-full}"

# 1. Code gốc đúng commit + patch. Bỏ qua Git LFS: dữ liệu của tác giả không dùng tới.
if [ "$STAGE" = "setup" ] || [ ! -d "$CLONE" ]; then
    [ -d "$CLONE" ] || GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/young917/EdgeDependentNodeLabel "$CLONE"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$CLONE" reset --hard de5e0c790836826505f3a19a5a5c197643e473f6
    git -C "$CLONE" apply "$HERE/whatsnet_changes.patch"
    [ "$STAGE" = "setup" ] && exit 0
fi

# train.py của tác giả cho một seed; $1 = seed, $2 = số epoch, $3 = số epoch giữa hai lần validation, $4 = thư mục ra
run_seed() {
    local seed=$1 epochs=$2 every=$3 out=$4
    [ -f "$ENC/${DATASET}_s$seed/pair_x.npy" ] || "$PY" "$PREPARE" "$DATASET" "$seed"
    mkdir -p "$out"
    (cd "$CLONE" && "$PY" train.py --inputdir "$ENC" --dataset_name "${DATASET}_s$seed" --k 0 --output_dim 2 \
        --vorder_input "degree_nodecentrality,eigenvec_nodecentrality,pagerank_nodecentrality,kcore_nodecentrality" \
        --embedder whatsnet --att_type_v OrderPE --agg_type_v PrevQ --att_type_e OrderPE --agg_type_e PrevQ \
        --num_att_layer 2 --num_layers 1 --scorer sm --scorer_num_layers 1 \
        --dim_hidden 64 --dim_edge 128 --dim_vertex 128 \
        --bs "$BS" --lr 0.001 --sampling 40 --dropout 0.7 --optimizer adam --gamma 0.99 \
        --epochs "$epochs" --test_epoch "$every" --evaltype test --recalculate --use_gpu \
        --seed "$seed" --fix_seed --out_csv "$out/seed${seed}_test.csv") 2>&1 | tee "$out/seed$seed.log"
}

case "$STAGE" in
data)
    "$PY" "$PREPARE" "$DATASET" $SEEDS
    ;;
smoke)
    run_seed 1 2 1 "$OUT/smoke"
    ;;
full)
    for seed in $SEEDS; do
        run_seed "$seed" 100 5 "$OUT"
    done
    ;;
*)
    echo "usage: run_whatsnet.sh setup|data|smoke|full"; exit 1
    ;;
esac
