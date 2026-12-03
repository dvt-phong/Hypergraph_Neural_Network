# Lệnh chạy lại baseline trên server (checkpoint tốt nhất theo val)

## Cách nhanh: CFIN, CA-TFHN, MST-GCN bằng `scripts/baselines.sh`

```bash
cd <thư mục project> && git pull
bash scripts/baselines.sh            # 1 lệnh: tạo/sửa 3 env conda, clone + patch, dựng feature còn thiếu,
                                     #   kiểm tra GPU + thư viện + dữ liệu, smoke test; in "Ready" nếu ổn
bash scripts/baselines.sh run        # kiểm tra nhanh rồi chạy nền 9 run (3 model × X59, OULAD, orig; 5 seed)
bash scripts/baselines.sh watch 60   # tiến độ, làm mới mỗi 60 s: seed, epoch, val AUC từng epoch (* = epoch
                                     #   được chọn), best epoch / val AUC / test AUC từng seed, trung bình test AUC
bash scripts/baselines.sh progress   # in một lần (thêm --run cfin --epochs: mọi epoch của seed đang chạy)
bash scripts/baselines.sh check      # chỉ kiểm tra, không cài gì
bash scripts/baselines.sh stop       # dừng cả lượt chạy
```

Tùy chọn: `GPU=1` (GPU của setup/smoke), `GPUS="0 1"` (chia 9 run cho nhiều GPU), `REINSTALL="cfin"` (cài lại env),
`SMOKE=0`, `FEATURES=0`, `VARIANTS="x59"` (bỏ orig khi setup), `CFIN_TF=tf|nvidia`. Log setup: `outputs/logs/setup_<stamp>/`.
Phần dưới là các lệnh tay tương đương, từng baseline một.

---

Mỗi baseline có ba phần: **Chạy** · **Xong chưa** · **Xem log**.
Các run chạy nền bằng `nohup`, nên thoát SSH và tắt máy cá nhân vẫn chạy tiếp.

---

## 0. Chuẩn bị (một lần, trước khi chạy)

```bash
cd <thư mục project>
git pull
STAMP=$(date +%d-%m-%Y_%H-%M)
L=outputs/logs/rerun_$STAMP                 # log của lần chạy này
OLD=outputs/_old_last_epoch_$STAMP          # kết quả cũ (chấm epoch cuối) cất vào đây
mkdir -p $L $OLD/baselines $OLD/oulad/baselines
```

Lần sau đăng nhập lại (terminal mới), lấy lại `L` trước khi kiểm tra:

```bash
cd <thư mục project>
L=$(ls -dt outputs/logs/rerun_* | head -1); echo $L
```

Hàm in tiến độ dùng chung, dán một lần vào mỗi terminal mới. Hàm đếm số seed đã xong (cần 5/5) và in epoch được chọn cùng test AUC của từng seed:

```bash
progress() {
  for d in "$@"; do
    n=$(tail -n +2 $d/results.csv 2>/dev/null | wc -l)
    echo "== $d: $n/5 seed"
    [ "$n" -gt 0 ] && awk -F, 'NR==1{for(i=1;i<=NF;i++)h[$i]=i; next}
      {printf "   seed %-6s best_epoch %-3s / %-3s  test_auc %s\n", $h["seed"], $h["best_epoch"], $h["epochs_run"], $h["test_auc"]}' $d/results.csv
  done
}
```

---

## 1. CFIN (27 epoch)

**Chạy**
```bash
conda activate cfin
mv outputs/baselines/CFIN outputs/baselines/CFIN_orig $OLD/baselines/ 2>/dev/null
mv outputs/oulad/baselines/CFIN $OLD/oulad/baselines/ 2>/dev/null
bash baseline/CFIN/run_cfin.sh setup
VARIANT=orig bash baseline/CFIN/run_cfin.sh setup
nohup bash baseline/CFIN/run_cfin.sh full               > $L/cfin.log       2>&1 &
DATASET=oulad nohup bash baseline/CFIN/run_cfin.sh full > $L/cfin_oulad.log 2>&1 &
VARIANT=orig  nohup bash baseline/CFIN/run_cfin.sh full > $L/cfin_orig.log  2>&1 &
```

**Xong chưa**
```bash
pgrep -fc "run_cfin.sh full"        # số run CFIN còn chạy (0 = xong cả 3)
progress outputs/baselines/CFIN outputs/oulad/baselines/CFIN outputs/baselines/CFIN_orig
```

**Xem log**
```bash
tail -f $L/cfin.log                              # theo dõi trực tiếp (Ctrl-C để thoát, run không dừng)
tail -n 5 $L/cfin*.log                           # dòng cuối của cả 3 run
grep -h "valid-result\|best epoch\|test:" $L/cfin.log | tail -n 30   # AUC val từng epoch, epoch chọn, test
grep -il "error\|traceback" $L/cfin*.log         # run nào lỗi (không in gì = không lỗi)
```

---

## 2. CA-TFHN (15 epoch; OULAD 103)

**Chạy**
```bash
conda activate catfhn
mv outputs/baselines/CA-TFHN outputs/baselines/CA-TFHN_orig $OLD/baselines/ 2>/dev/null
mv outputs/oulad/baselines/CA-TFHN $OLD/oulad/baselines/ 2>/dev/null
bash baseline/CA-TFHN/run_catfhn.sh setup
VARIANT=orig bash baseline/CA-TFHN/run_catfhn.sh setup
nohup bash baseline/CA-TFHN/run_catfhn.sh full               > $L/catfhn.log       2>&1 &
DATASET=oulad nohup bash baseline/CA-TFHN/run_catfhn.sh full > $L/catfhn_oulad.log 2>&1 &
VARIANT=orig  nohup bash baseline/CA-TFHN/run_catfhn.sh full > $L/catfhn_orig.log  2>&1 &
```

**Xong chưa**
```bash
pgrep -fc "run_catfhn.sh full"
progress outputs/baselines/CA-TFHN outputs/oulad/baselines/CA-TFHN outputs/baselines/CA-TFHN_orig
```

**Xem log**
```bash
tail -f $L/catfhn.log
tail -n 5 $L/catfhn*.log
grep -h "valid-auc\|best epoch\|dead model\|test:" $L/catfhn.log | tail -n 30
grep -il "error\|traceback" $L/catfhn*.log
```
Dòng `dead model ... restart` là bình thường: mô hình bị chết lúc khởi tạo thì tự khởi tạo lại với seed khác.

---

## 3. MST-GCN (8 epoch)

**Chạy**
```bash
conda activate graph
mv outputs/baselines/MST-GCN outputs/baselines/MST-GCN_orig $OLD/baselines/ 2>/dev/null
mv outputs/oulad/baselines/MST-GCN $OLD/oulad/baselines/ 2>/dev/null
bash baseline/MST-GCN/run_mstgcn.sh setup
VARIANT=orig bash baseline/MST-GCN/run_mstgcn.sh setup
nohup bash baseline/MST-GCN/run_mstgcn.sh full               > $L/mstgcn.log       2>&1 &
DATASET=oulad nohup bash baseline/MST-GCN/run_mstgcn.sh full > $L/mstgcn_oulad.log 2>&1 &
VARIANT=orig  nohup bash baseline/MST-GCN/run_mstgcn.sh full > $L/mstgcn_orig.log  2>&1 &
```

**Xong chưa**
```bash
pgrep -fc "run_mstgcn.sh full"
progress outputs/baselines/MST-GCN outputs/oulad/baselines/MST-GCN outputs/baselines/MST-GCN_orig
```

**Xem log**
```bash
tail -f $L/mstgcn.log
tail -n 5 $L/mstgcn*.log
grep -h "valid-auc\|best epoch\|test:" $L/mstgcn.log | tail -n 30
grep -il "error\|traceback" $L/mstgcn*.log
```
Log có thanh tiến trình `tqdm` theo batch, nên `tail -f` sẽ cuộn nhanh. Muốn xem gọn thì dùng lệnh `grep`.

---

## 4. B3: XGBoost + thống kê nhóm

**Chạy**
```bash
conda activate hypergraph_nn
python -c "import xgboost" || pip install xgboost
nohup python baseline/ML/XGBoost.py --group-stats course user object \
  --output-dir outputs/baselines/XGBoost_group > $L/b3_xuetangx.log 2>&1 &
nohup python baseline/ML/XGBoost.py --x-dir data/processed/oulad --x-name x55 --group-stats course user object \
  --output-dir outputs/oulad/baselines/XGBoost_group > $L/b3_oulad.log 2>&1 &
```

**Xong chưa**
```bash
pgrep -fc "XGBoost.py"
progress outputs/baselines/XGBoost_group outputs/oulad/baselines/XGBoost_group   # best_epoch để trống: XGBoost ghi best_round
grep -h "results and predictions" $L/b3_*.log    # dòng cuối khi một dataset xong
```

**Xem log**
```bash
tail -n 5 $L/b3_*.log
grep -hF "[test]" $L/b3_*.log                 # test AUC từng seed
grep -il "error\|traceback" $L/b3_*.log
```

---

## 5. Tất cả xong → bảng tổng hợp

```bash
pgrep -fc "run_cfin.sh full|run_catfhn.sh full|run_mstgcn.sh full|XGBoost.py"   # 0 = xong hết
conda activate hypergraph_nn
python baseline/summary.py
python baseline/summary.py --results-dir outputs/oulad/baselines --x-dir data/processed/oulad --x-name x55
```

## Ghi chú

- Lệnh `setup` của một baseline phải xong trước các lệnh `full` của baseline đó, vì run XuetangX và OULAD dùng chung clone. Chạy đúng thứ tự trong khối là được.
- Chọn GPU: thêm `CUDA_VISIBLE_DEVICES=1` vào đầu dòng `nohup`.
- Dừng một baseline: `pkill -f "run_cfin.sh full"`, rồi `pkill -f "dropout_prediction.*main.py"` nếu python còn chạy. Kiểm tra lại bằng `nvidia-smi`.
- Kết quả cũ (chấm epoch cuối) nằm trong `outputs/_old_last_epoch_<STAMP>/`.
