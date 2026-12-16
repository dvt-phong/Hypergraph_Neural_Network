#!/usr/bin/env bash
# CoNHD (Zheng & Worring, CIKM 2025; github.com/zhengyijia/CoNHD, commit 02212ea) làm baseline,
# bản CoNHD_GD + ISAB + OrderPE, siêu tham số như script emailEnron của tác giả.
#
# Thay đổi so với code gốc (conhd_changes.patch, mọi chỗ sửa có ghi "(HG-SDP baseline)"):
#   1. Đặc trưng theo cặp: co-representation của cặp (người học v, khóa e) khởi tạo từ x_{v,e}
#      (đường CoNHD_GD.fit_diffusion có sẵn của tác giả, đọc edata 'origin_feat'); bỏ đặc trưng đỉnh
#      random-walk vì cặp đã có đặc trưng riêng.
#   2. Chia theo cặp (60/10/30 của từng seed, như mọi baseline khác) thay vì chia theo siêu cạnh:
#      mỗi batch là một tập khóa học, loss và độ đo chỉ tính trên các cặp của tập tương ứng.
#   3. Chọn checkpoint theo AUC trên validation (gốc: accuracy); ghi xác suất bỏ học của tập test ra
#      seed<s>_test.csv (enroll_id, label, prob) cho src/baselines_v3/compare.py.
#   4. Đổi vòng lặp node2hedgePE O(Σ|e|²) sang tra vị trí, cùng kết quả (3,3·10⁸ bước trên XuetangX).
#   Độ trung tâm cho OrderPE tính bằng prepare_data.py (PageRank và eigenvector không dựng clique).
#
# Môi trường: xem requirements.txt (conda env "enc", dùng chung với WHATsNet).
# Chạy từ thư mục gốc của dự án, sau khi đã có data/processed/simple/x59_s*.npz (oulad: x55_s*.npz):
#   bash baseline/CoNHD/run_conhd.sh setup     # clone, về đúng commit, áp patch (chạy lại sau git pull)
#   bash baseline/CoNHD/run_conhd.sh data      # x59_s<seed>.npz -> data/processed/enc/.../xuetangx_s<seed>/
#   bash baseline/CoNHD/run_conhd.sh smoke     # seed 1, 2 epoch -> outputs/baselines/CoNHD/smoke/
#   bash baseline/CoNHD/run_conhd.sh full      # 5 seed -> outputs/baselines/CoNHD/seed<s>_test.csv
# OULAD: DATASET=oulad bash baseline/CoNHD/run_conhd.sh data|smoke|full -> outputs/oulad/baselines/CoNHD/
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
ENC="$ROOT/data/processed/enc/"

# batch = số khóa học: XuetangX 247 khóa -> 16 bước/epoch, OULAD 22 khóa -> 11 bước/epoch
if [ "$DATASET" = "oulad" ]; then
    OUT="$ROOT/outputs/oulad/baselines/CoNHD"; BS="${BS:-2}"
else
    OUT="$ROOT/outputs/baselines/CoNHD"; BS="${BS:-16}"
fi
STAGE="${1:-full}"

# 1. Code gốc đúng commit + patch. Bỏ qua Git LFS: dữ liệu/đặc trưng của tác giả không dùng tới.
if [ "$STAGE" = "setup" ] || [ ! -d "$CLONE" ]; then
    [ -d "$CLONE" ] || GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/zhengyijia/CoNHD "$CLONE"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$CLONE" reset --hard 02212eaef598ac2dbb175bd3df5687be03474b5c
    git -C "$CLONE" apply "$HERE/conhd_changes.patch"
    [ "$STAGE" = "setup" ] && exit 0
fi

# train.py của tác giả cho một seed; $1 = seed, $2 = số epoch, $3 = số epoch giữa hai lần validation, $4 = thư mục ra
run_seed() {
    local seed=$1 epochs=$2 every=$3 out=$4
    [ -f "$ENC/edge_dependent_node_classification/${DATASET}_s$seed/pair_x.npy" ] || "$PY" "$HERE/prepare_data.py" "$DATASET" "$seed"
    mkdir -p "$out"
    (cd "$CLONE" && "$PY" train.py --task_type edge_dependent_node_classification \
        --data_inputdir "$ENC" --dataset_name "${DATASET}_s$seed" --output_dim 2 \
        --vorder_input "degree_nodecentrality,eigenvec_nodecentrality,pagerank_nodecentrality,kcore_nodecentrality" \
        --embedder CoNHD_GD --PE_Block ISAB --att_type_v OrderPE --att_type_e OrderPE --num_att_layer 2 --num_layers 1 \
        --scorer im --scorer_num_layers 1 --co_rep_dim 128 --dim_hidden 64 \
        --bs "$BS" --lr 0.001 --node_sampling -1 --hedge_sampling 40 --dropout 0.7 --optimizer adam --gamma 0.99 \
        --epochs "$epochs" --valid_epoch "$every" --evaltype test --save_best_epoch --recalculate --use_gpu \
        --seed "$seed" --out_csv "$out/seed${seed}_test.csv") 2>&1 | tee "$out/seed$seed.log"
}

case "$STAGE" in
data)
    "$PY" "$HERE/prepare_data.py" "$DATASET" $SEEDS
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
    echo "usage: run_conhd.sh setup|data|smoke|full"; exit 1
    ;;
esac
