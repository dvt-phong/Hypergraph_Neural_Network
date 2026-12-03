# Các baseline: đã làm gì, bật gì, tắt gì

Tổng hợp từ code và patch trong `baseline/` (commit a87739f, 2026-12-03).
Mỗi baseline học sâu có **hai biến thể**:

- **X59** (mặc định, `VARIANT=x59`): chỉ đưa vào ma trận hành vi X (X59 trên XuetangX, X55 trên OULAD), giống M. Đây là các số trong Bảng kết quả chính của bài.
- **orig** (`VARIANT=orig`, chỉ XuetangX): giữ mọi đầu vào của tác giả, "không tắt gì". Dùng để trả lời câu hỏi "baseline có bị làm yếu đi không".

---

## 1. Phần chung cho mọi baseline

| Hạng mục | Cách làm | Ghi chú |
|---|---|---|
| Chia dữ liệu | 60 / 10 / 30 (train / val / test), phân tầng theo nhãn, đọc từ `x59_s<seed>.npz` | Cùng enrollment, cùng nhãn với M. Bản gốc của tác giả: CFIN dùng official train/test, MST-GCN lấy 80% đầu / 20% cuối, CA-TFHN dùng official split |
| Seed | 1, 11, 111, 1111, 11111; báo mean ± std (ddof = 1) | Riêng CFIN: seed chỉ chọn split, model giữ `random_seed=12345`, numpy không seed (như gốc) |
| Ngưỡng | ŷ = 1[p ≥ 0,5] | Như M. `baseline/summary.py --threshold val` cho phép chọn ngưỡng theo F1 trên val |
| Độ đo | AUC, Precision, Recall, F1 của lớp bỏ học (nhãn 1) | Tính lại từ file dự đoán `seed<s>_{validation,test}.csv` bằng `baseline/summary.py` |
| Chọn epoch | **LR, SVM, XGBoost**: early stopping theo val AUC. **CFIN, CA-TFHN, MST-GCN**: chạy đủ số epoch cố định của tác giả (không early stopping), chấm checkpoint có val AUC tốt nhất, như M | Đổi ngày 2026-12-03; trước đó chấm epoch cuối như code gốc. Kết quả cũ chuyển sang `outputs/_old_last_epoch_<stamp>/` |
| Transductive | Đặc trưng X59 chuẩn hoá bằng μ, σ của train. Đồ thị (nếu có) dựng trên toàn bộ enrollment | Bản orig: đặc trưng của tác giả (feat_augment, enroll_num, scaler) tính trên **mọi** enrollment, như bài gốc |

### X59 / X55 là gì

| Dataset | X | Cột |
|---|---|---|
| XuetangX | X59 | 35 số sự kiện theo ngày · tổng sự kiện · số object khác nhau · 22 số đếm theo loại hành động |
| OULAD | X55 | 35 số click theo ngày · tổng click · số site khác nhau · 18 số click theo loại hoạt động |

Mọi số đếm c → `log(1 + c)`, rồi z-score bằng μ, σ của tập train. Không có nhân khẩu học, không có thuộc tính khoá học.

---

## 2. Bảng tổng quan bật / tắt

✅ = dùng · ❌ = tắt / đặt 0 · — = mô hình gốc không có

| Thành phần | LR / SVM / XGB | CFIN X59 | CFIN orig | CA-TFHN X59 | CA-TFHN orig | MST-GCN X59 | MST-GCN orig |
|---|---|---|---|---|---|---|---|
| Hoạt động của chính enrollment | ✅ X59 | ✅ X59 | ✅ đặc trưng của tác giả | ✅ X59 + 35 ngày × 1 | ✅ 35 ngày × 22 hành động | ✅ X59 | ✅ đặc trưng của tác giả (cùng kiểu 59 cột) |
| Thống kê theo user (mean / max) | — | ❌ (=0) | ✅ | — | — | — | — |
| Thống kê theo course (mean / max) | — | ❌ (=0) | ✅ | — | — | — | — |
| Nhân khẩu học (tuổi, giới tính, học vấn) | — | ❌ | ✅ tuổi, giới tính | ❌ | ✅ tuổi, giới tính, học vấn | — | — |
| cluster người dùng, user_enroll_num | — | ❌ | ✅ | ❌ | ✅ | — | — |
| course_category, course_enroll_num | — | ❌ | ✅ | ❌ | ✅ | — | — |
| Nhánh ngữ cảnh của mô hình | — | ❌ (gỡ khỏi model.py) | ✅ | — | — | — | — |
| Ngữ cảnh link-prediction (ID user/course, 32 cột) | — | — | — | ❌ (=0) | ✅ | — | — |
| Đồ thị giữa enrollment | — | — | — | ✅ strong-classmates | ✅ strong-classmates | — (không có cạnh enrollment–enrollment) | — |
| Đồ thị enrollment–object–course | — | — | — | — | — | ✅ (cấu trúc) | ✅ |
| Đặc trưng nút object (22 cột) | — | — | — | — | — | ❌ (=0) | ✅ |
| Đặc trưng nút course (4 cột) | — | — | — | — | — | ❌ (=0) | ✅ |
| Có trên OULAD | ✅ (X55) | ✅ (X55) | ❌ | ✅ (X55) | ❌ | ✅ (X55) | ❌ |

Hai biến thể thêm của XGBoost (không thuộc tiêu chí "chỉ X", dùng để phân tích phần lợi của M):

- **B2 = XGBoost `--with-course`**: X + one-hot course id. Đo phần lợi đến từ ngữ cảnh khoá học.
- **B3 = XGBoost `--group-stats course user object`**: X + trung bình X trên các siêu cạnh của node, mỗi nhóm một khối: `S_f = Dv_f⁻¹·H_f·De_f⁻¹·H_fᵀ·X`. Course, User: trung bình X của cả khoá / mọi enrollment của người học (gồm chính node). Object: trung bình các trung bình siêu cạnh object của node. Dùng đúng `hypergraph.npz` của M, không dùng nhãn: là một bước lan truyền của M nhưng không học. Node không có siêu cạnh của nhóm đó (người học chỉ có 1 enrollment, node không có object) nhận NaN, XGBoost coi là thiếu. Trả lời câu hỏi: lợi thế của M có đến từ việc *học* lan truyền, hay chỉ cần thống kê nhóm là đủ.

---

## 2b. Kiểm tra công bằng theo tiêu chí "chỉ X, giữ siêu tham số" (biến thể X59)

Tiêu chí: (1) đặc trưng đầu vào chỉ là X; (2) mọi đặc trưng khác tắt; (3) siêu tham số giữ như tác giả.
Cấu trúc đồ thị **không** tính là đặc trưng đầu vào: M cũng dùng quan hệ course / user / object để dựng H. Với mô hình đồ thị, điều kiện là cấu trúc phải dựng từ cùng loại thông tin mà M được dùng.

| Mô hình | (1) Đặc trưng = X | (2) Ngoài X đã tắt | Cấu trúc dùng | (3) Siêu tham số | Chọn epoch | Kết luận |
|---|---|---|---|---|---|---|
| LR | ✅ X | ✅ | — | Lưới alpha, chọn theo val | Tốt nhất theo val AUC | ✅ Công bằng |
| SVM | ✅ X | ✅ | — | Lưới alpha, chọn theo val | Tốt nhất theo val AUC | ✅ Công bằng |
| XGBoost | ✅ X | ✅ | — | Lưới max_depth, chọn theo val | Tốt nhất theo val AUC | ✅ Công bằng |
| CFIN | ✅ X (nhóm `[x_j,0,0,0,0]`) | ✅ ngữ cảnh user/course, feat_augment | — | ✅ của tác giả (27 epoch) | Tốt nhất theo val (đã sửa) | ✅ Công bằng |
| CA-TFHN | ✅ X (org_context = X, seq_feat = 35 cột ngày của X) | ✅ ngữ cảnh 7 cột, enhanced_context = 0, đặc trưng nút link-prediction = 0 | ⚠️ Strong-classmates: cạnh trong cùng khoá khi cosine **embedding ID user** (học từ bảng đăng ký user–course) ≥ 0,95 | ✅ XuetangX 15 epoch; ⚠️ OULAD 103 epoch | Tốt nhất theo val (đã sửa) | ⚠️ Gần đạt; cạnh đồ thị suy từ embedding ID |
| MST-GCN | ✅ X | ✅ đặc trưng nút course, object = 0 | ✅ enrollment–object–course từ `events.csv` của M; không có student edge (xem 3.6) | ✅ của tác giả (8 epoch) | Tốt nhất theo val (đã sửa) | ✅ Công bằng; ghi rõ không có tín hiệu User |
| M (HG-SDP) | ✅ X | — | Course, Object, User, Self-loop | Tinh chỉnh trên val | Tốt nhất theo val AUC (patience 200) | — |

### Ba điểm chưa đều

1. **Chọn epoch (CFIN, CA-TFHN, MST-GCN)**: ~~ba baseline lấy epoch cuối, M lấy epoch tốt nhất theo val~~. **Đã sửa (2026-12-03)**: vẫn chạy đúng số epoch của tác giả, nhưng giữ và chấm checkpoint có val AUC tốt nhất. Sửa cả bản X59 và orig. CFIN lưu checkpoint TF (gồm cả thống kê batch norm), CA-TFHN và MST-GCN giữ `state_dict`. Cột `best_epoch` của `results.csv` ghi epoch được chọn. Cần chạy lại: `bash scripts/run_baselines_rerun.sh`.
2. **Cạnh đồ thị của CA-TFHN**: classifier chỉ nhận X, nhưng cạnh strong-classmates được chọn bằng embedding học từ ID user và ID course (có cả đăng ký về sau). Thông tin này cùng loại với hai siêu cạnh User + Course của M, nên giữ được nếu viết rõ là "cấu trúc riêng của CA-TFHN, dựng từ bảng đăng ký như H của M". Nếu muốn nghiêm hơn: tính cosine trên X thay cho embedding ID. Cách này đổi quy tắc dựng đồ thị của tác giả, nên phải báo như một biến thể riêng.
3. **CA-TFHN trên OULAD 103 epoch thay vì 15**: lý do là giữ cùng số lần cập nhật (OULAD ít batch hơn 7 lần). Đây vẫn là lệch so với "giữ siêu tham số". Phải ghi rõ trong bài, hoặc chạy thêm bản 15 epoch để đối chiếu.

Những điểm đã đều: cùng X (cùng log1p + z-score theo train), cùng split và seed, cùng ngưỡng 0,5. Đồ thị của mọi mô hình đều dựng trên toàn bộ enrollment (transductive, như M). Không baseline nào X59 còn nhân khẩu học, loại khoá học, số đăng ký hay thống kê theo user / course.

---

## 3. Chi tiết từng baseline

### 3.1 LR — `baseline/ML/LR.py`

- `SGDClassifier(loss="log_loss", penalty="l2")`, mỗi epoch xáo lại thứ tự train theo seed.
- Lưới alpha: 1e-6 … 1 (7 giá trị). Tối đa 200 epoch, patience 10 theo val AUC.
- Chọn alpha và epoch theo val AUC; chấm val / test một lần.
- OULAD: `--x-dir data/processed/oulad --x-name x55`.

### 3.2 SVM — `baseline/ML/SVM.py`

- SVM tuyến tính, hinge loss, cũng bằng `SGDClassifier`; cùng lưới alpha, 200 epoch, patience 10.
- SVM không có xác suất: p = σ(score). AUC không đổi; p ≥ 0,5 ⇔ score ≥ 0 (đúng luật quyết định SVM), p không hiệu chỉnh.

### 3.3 XGBoost — `baseline/ML/XGBoost.py`

- learning rate 0,05, max_depth ∈ {3, 4, 6, 8, 10}, tối đa 3000 cây, patience 50 vòng theo val AUC.
- subsample 0,8, colsample 0,8, seed = seed của split.
- `--with-course` (B2): nối one-hot course id vào X → `outputs/baselines/XGBoost_course`.

### 3.4 CFIN — `baseline/CFIN/run_cfin.sh`

Code gốc: github.com/wzfhaha/dropout_prediction @ a99db2e (Python 3.7, TF 1.15).
Siêu tham số giữ nguyên: embedding 32, **27 epoch**, chấm checkpoint có val AUC tốt nhất trong 27 epoch.

**Biến thể X59** (`cfin_changes.patch`, ra `outputs/baselines/CFIN`):

| Tắt | Cách tắt |
|---|---|
| Ngữ cảnh user (age, gender, cluster, user_enroll_num) và course (category, course_enroll_num) | Không đọc; gỡ nhánh ngữ cảnh khỏi `model.py` (embedding u_*, c_*, context pooling, dropout_attn). Attention chỉ đọc các conv của hoạt động |
| `feat_augment` (mean / max của mỗi cột theo cùng user và cùng course) | Thay bằng `feat_x59_only`: mỗi nhóm 5 field (conv kernel 5, stride 5) thành `[x_j, 0, 0, 0, 0]`, nên kiến trúc conv giữ nguyên nhưng chỉ thấy X59 |

Giữ nguyên: phần còn lại của model, kể cả batch norm (dựng ngoài `tf.cond`, nên mỗi lần predict vẫn cập nhật moving statistics như gốc).

**Biến thể orig** (`cfin_orig_changes.patch`, clone `dropout_prediction_orig/`, ra `outputs/baselines/CFIN_orig`):

- Bật mọi thứ: `feat_extract.py` + `preprocess.py` từ log thô, `feat_augment` theo user / course, gender, cluster, age, user_enroll_num, course_category, course_enroll_num, nhánh ngữ cảnh.
- Chỉ đổi: split 60/10/30 của seed; in val AUC thay cho test AUC sau mỗi epoch; ghi dự đoán.
- Sửa lỗi của code gốc:
  - **gender**: code so `'m'/'f'` nhưng `user_info.csv` ghi `male/female` → gốc cho gender = 0 với mọi người. Đã sửa.
  - **course_category**: gốc index `course_info` theo cột số `id` rồi tra bằng chuỗi `course_id` → không bao giờ khớp, category = 0 cho mọi khoá. Đã sửa (index theo `course_id`).
  - `pickle` mở bằng `'rb'` (file pickle của Python 2); `self.sess` thay `sess` chưa định nghĩa khi save.
  - `feat_extract.py` chỉ đọc 5 cột, cột chữ dạng category (gốc tốn ~40 GB RAM); đặc trưng không đổi.

### 3.5 CA-TFHN — `baseline/CA-TFHN/run_catfhn.sh`

Code gốc: github.com/codeds27/CA-TFHN @ f8ef659 (Python 3.9, PyG 2.1).
Giữ nguyên `param_dict`, lr 1e-4, **15 epoch** trên XuetangX, chấm checkpoint có val AUC tốt nhất.
OULAD: **103 epoch** = cùng số lần cập nhật với 15 epoch XuetangX (15 × 529 batch / 77 batch).

Pipeline: (1) đặc trưng ngữ cảnh → (2) mapping → (3) link prediction user–course → (4) đồ thị strong-classmates (trong cùng khoá, nối hai enrollment khi cosine của embedding link-prediction ≥ 0,95) → (5) thêm thông tin vào đồ thị → train.

**Biến thể X59** (`catfhn_changes.patch`, ra `outputs/baselines/CA-TFHN`):

| Thành phần | Gốc | X59 |
|---|---|---|
| `org_context` | 7 cột ngữ cảnh (age, gender, education, cluster, user_enroll_num, mean course context) | X59 (59 cột; OULAD 55) |
| `seq_feat` | 35 ngày × 22 hành động | 35 ngày × 1 (35 cột đếm theo ngày của X59), `activity_num = 1` |
| `lstm_input_features` | (7+1)·(22+1) = 184 | (7+1)·(1+1) = 16 |
| Đặc trưng nút user / course trong link prediction | age, gender, … / enroll_num, category | 0 (giữ 5 / 2 cột). Encoder **vẫn học embedding theo ID** user và course |
| `enhanced_context` (embedding link-prediction, 32 cột) đưa vào classifier | ✅ | ❌ đặt 0 trong `train.py` (giữ 32 cột) |
| Đồ thị strong-classmates | ✅ | ✅ giữ |

Lý do tắt `enhanced_context`: nó học từ "ai đăng ký khoá nào" trên mọi presentation, kể cả đăng ký về sau, nên mang danh tính khoá học và các đăng ký tương lai của người học, thứ X không có.

**Lưu ý cần nhớ**: trong X59, đồ thị strong-classmates vẫn dựng từ cosine của embedding link-prediction (học theo ID). Nghĩa là `enhanced_context` bị tắt ở đầu vào classifier, nhưng **cấu trúc cạnh vẫn suy ra từ thông tin ID / đăng ký**. Nếu reviewer hỏi "X only có thật sự là X only", đây là chỗ cần nói rõ.

**Biến thể orig** (`catfhn_orig_changes.patch`, clone `code_orig/`, ra `outputs/baselines/CA-TFHN_orig`):

- Bật mọi thứ: 35 × 22 số đếm hành động từ log thô, ngữ cảnh 7 cột, ngữ cảnh link-prediction 32 cột, đồ thị strong-classmates, `param_dict` gốc, 15 epoch.
- Sửa lỗi của code gốc:
  - **cluster_label** không được dựng nhưng các bước sau đọc nó (KeyError) → dựng như CFIN (cùng tác giả dữ liệu: `cluster/user_dict`, `label_5_10time.npy`).
  - **gender**, **course_category**: cùng hai lỗi như CFIN, đã sửa.
  - `0_process_user_activity_logs.py`: vòng 22 × 35 (hàng giờ trên 43M dòng) thay bằng một lần đếm theo (enrollment, hành động, ngày), cột và thứ tự giữ nguyên; đã kiểm tra bằng với vòng gốc trên mẫu log.

**Sửa lỗi kỹ thuật chung cho cả X59 và orig** (không đổi mô hình):

- Link prediction: bỏ `edge_label` truyền vào loader. Với negative sampling, PyG 2.1 dịch nhãn đã cho thêm 1, nên nhãn dương thành 2 và BCE giảm không giới hạn (−4,7e9 ở epoch 7).
- `models.py` (LGB): `if i == 1` → `if i == 0`; gốc crash vì `torch.cat((None, x))` ở tuần 0.
- Đặt `num_nodes` cho đồ thị (PyG không suy ra được khi nút cuối không có cạnh; lỗi ở split 111).
- `-r` vừa là seed split vừa là seed train (gốc nhận `-r` nhưng không dùng); seed cả torch, numpy, random cho link prediction.
- **Khởi tạo lại mô hình chết**: classifier 16 → 16 → 8 → 4 → 1 với ReLU; với vài seed mọi unit của một tầng = 0 cho mọi enrollment (seed 1: 4/4 unit tầng cuối), AUC kẹt 0,5. Kiểm tra lúc khởi tạo và sau epoch 1 (std của p trên val ≥ 1e-6); nếu chết thì khởi tạo lại với seed r + 1000·k.

### 3.6 MST-GCN — `baseline/MST-GCN/run_mstgcn.sh`

Code gốc: github.com/wudongze9/MST-GCN @ 7350a7e, nhánh `src_xuet` (torch + DGL).
Siêu tham số gốc: hidden 128, 2 tầng, lr 1e-4, batch 256, dropout 0,3, **8 epoch**, chấm checkpoint có val AUC tốt nhất.
OULAD chạy cùng đường code `src_xuet` (object = site VLE).

Đồ thị dị thể: enrollment ↔ object ↔ course. Readout = nối embedding của enrollment đích với nút course của nó.

**Student edge (kiểm tra 2026-12-03)**: trong `src_xuet` (code XuetangX của chính tác giả), student edge **không có tác dụng**:

- `__getitem__` có thêm các enrollment cùng người học (`e_with_student`) vào subgraph, nhưng chỉ dưới dạng **nút**. Đồ thị chỉ có 4 quan hệ: `e_observes_o`, `o_observed_by_e`, `o_belongs_to_c`, `c_contains_o` (cũng là `rel_names` của `model.py`). Không có quan hệ enrollment–enrollment.
- Subgraph chỉ giữ object của enrollment đích và course của nó. Enrollment anh em thuộc khoá khác nên không nối với nút nào trong subgraph: chúng là nút cô lập, không truyền tin và không vào readout.
- Social edge cần `friends.csv`, file này không có trong dữ liệu XuetangX nên bị bỏ qua (code in cảnh báo).
- Ba "snapshot" thời gian `g1, g2, g3` mà mô hình nhận đều là cùng một subgraph (`return subgraph, subgraph, subgraph, label`).
- Student edge thật chỉ có trong `src_kdd` (`graph_builder.py`): nối mọi cặp enrollment của cùng username, **loại cạnh = nhãn thật của enrollment nguồn** (8 = bỏ học, 9 = không). Cạnh của chính node đích bị che, nhưng nhãn của enrollment anh em (kể cả anh em trong tập test) vẫn đi vào. Đưa phần này sang thì vi phạm tiêu chí "chỉ X" vì dùng nhãn làm đầu vào.

Kết luận: MST-GCN của chúng tôi chạy đúng code XuetangX của tác giả, và code đó không dùng tín hiệu người học. Giữ nguyên, ghi rõ trong bài: "MST-GCN (bản XuetangX của tác giả) không có cạnh nối các enrollment của cùng người học". Nếu muốn thêm student edge không mang nhãn thì phải thêm một quan hệ mới vào mô hình, tức sửa kiến trúc của tác giả; khi đó phải báo như một biến thể riêng.

**Biến thể X59** (`mstgcn_changes.patch`, ra `outputs/baselines/MST-GCN`):

| Thành phần | Gốc | X59 |
|---|---|---|
| Log dựng đồ thị | `prediction_log/` thô | `events.csv` của M (ngày khoá học 0–34, 22 hành động) |
| Đặc trưng enrollment | 59 cột tác giả tự tính (35 ngày, tổng, số object, 22 hành động) | X59 của M (cùng kiểu cột, nhưng log1p + z-score theo train) |
| Đặc trưng course (total_actions, num_enrollments, num_users, density) | ✅ | ❌ = 0 |
| Đặc trưng object (22 số đếm hành động) | ✅ | ❌ = 0 |
| Enrollment không có sự kiện nào | bị `dropna` loại | giữ lại làm nút (cho số nút từng loại), để khớp tập enrollment của M |

**Biến thể orig** (`mstgcn_orig_changes.patch`, clone `code_orig/`, ra `outputs/baselines/MST-GCN_orig`):

- Bật mọi thứ: graph builder của tác giả trên log thô, đặc trưng enrollment, course (4 cột), object (22 cột).
- Chỉ đổi: split 60/10/30 của seed (gốc: 80% đầu / 20% cuối của train + test gộp); đặt số nút từng loại; không đọc `session_id` (tiết kiệm RAM).
- Giữ hành vi gốc: các dòng log có object rỗng được gộp vào **một** nút object NaN chung.

Chung cho cả hai: không vẽ các biểu đồ stability, t-SNE, gate, correlation của bản gốc; ghi dự đoán và độ đo như `baseline/ML`.

---

## 4. Lệnh chạy

```bash
# ML (XuetangX; thêm --x-dir data/processed/oulad --x-name x55 --output-dir outputs/oulad/baselines/<M> cho OULAD)
python baseline/ML/LR.py
python baseline/ML/SVM.py
python baseline/ML/XGBoost.py
python baseline/ML/XGBoost.py --with-course --output-dir outputs/baselines/XGBoost_course   # B2
python baseline/ML/XGBoost.py --group-stats course user object --output-dir outputs/baselines/XGBoost_group   # B3

# Chạy lại 9 run học sâu cùng lúc (checkpoint tốt nhất theo val), mỗi run một cửa sổ tmux
bash scripts/run_baselines_rerun.sh            # GPUS="0 1" để chia GPU

# Học sâu, biến thể X59 (thêm DATASET=oulad cho OULAD)
bash baseline/CFIN/run_cfin.sh       setup | smoke | full
bash baseline/CA-TFHN/run_catfhn.sh  setup | features | smoke | full
bash baseline/MST-GCN/run_mstgcn.sh  setup | features | smoke | full

# Biến thể orig (chỉ XuetangX; cần prediction_data.tar.gz, course_info.csv; tự tải user_info.csv)
VARIANT=orig bash baseline/CFIN/run_cfin.sh      setup | features | smoke | full
VARIANT=orig bash baseline/CA-TFHN/run_catfhn.sh setup | features | smoke | full
VARIANT=orig bash baseline/MST-GCN/run_mstgcn.sh setup | features | smoke | full

# Bảng tổng hợp
python baseline/summary.py                                    # XuetangX, gồm cả *_orig
python baseline/summary.py --results-dir outputs/oulad/baselines --x-dir data/processed/oulad --x-name x55
```

Thư mục kết quả: `outputs/baselines/<model>/` (XuetangX), `outputs/oulad/baselines/<model>/` (OULAD), `<model>_orig` cho biến thể orig.

---

## 5. Kết quả hiện có (test, mean ± std, 5 seed, ngưỡng 0,5)

Biến thể X59 (số trong bản thảo):

| Mô hình | XuetangX AUC | OULAD AUC |
|---|---|---|
| LR | 0,8370 ± 0,0015 | 0,7620 ± 0,0034 |
| SVM | 0,8451 ± 0,0014 | 0,7493 ± 0,0030 |
| XGBoost | 0,8629 ± 0,0015 | 0,7801 ± 0,0038 |
| XGBoost + course (B2) | 0,8709 ± 0,0014 | 0,8033 ± 0,0028 |
| CFIN | 0,8609 ± 0,0014 | 0,7784 ± 0,0049 |
| CA-TFHN | 0,8569 ± 0,0060 | 0,8046 ± 0,0029 |
| MST-GCN | 0,8550 ± 0,0016 | 0,7750 ± 0,0032 |
| **HG-SDP (M)** | **0,8760 ± 0,0009** | **0,8059 ± 0,0008** |

Biến thể orig (CFIN_orig, CA-TFHN_orig, MST-GCN_orig): số chạy trên server chưa có trong repo; chạy `python baseline/summary.py` trên server để lấy.

---

## 6. Những điểm nên nói trong bài

1. Bảng chính dùng X59: mọi mô hình nhận cùng X, cùng split. Đặc trưng nhân khẩu học / ngữ cảnh khoá học / ID bị tắt có chủ đích, để so khả năng khai thác quan hệ.
2. Bản orig trả lời câu hỏi "baseline bị làm yếu": nên báo cả hai dòng.
3. Hai lỗi âm thầm trong code tác giả (gender và course_category luôn = 0) đáng một câu trong bài: bản orig của chúng tôi đã sửa, nên còn mạnh hơn bản công bố.
4. CA-TFHN X59 vẫn dùng đồ thị strong-classmates dựng từ embedding theo ID (xem 3.5).
5. MST-GCN (`src_xuet`) không có cạnh người học, nên không dùng tín hiệu User; enrollment chỉ nhận thông tin bạn cùng khoá gián tiếp qua object.
6. Ba baseline học sâu chạy đủ số epoch cố định của tác giả (không early stopping) và chấm checkpoint có val AUC tốt nhất, như M; ba baseline ML chọn siêu tham số và số vòng theo val AUC.
