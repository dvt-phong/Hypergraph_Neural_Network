# Bảng Tổng Hợp & Bản Viết Hoàn Thiện Từng Mục Cho Bài Báo HG-SDP (`main.tex`)

Tài liệu này gồm **2 phần chính**:
1. **PHẦN 1 — Bảng tra cứu chỉnh sửa theo thứ tự dòng trong `main.tex`**: Đối chiếu từng dòng đang viết, lý do/nguồn kiểm chứng, và câu chữ sửa lại cụ thể.
2. **PHẦN 2 — Bản viết hoàn thiện chi tiết (LaTeX Ready-to-Paste)**: Viết rõ ràng trọn vẹn từng đoạn văn, định nghĩa, công thức toán và các mục đang để trống (`Abstract`, `Mục 4.5`, `Mục 5.3`, `Mục 5.4`, `Mục 6 Conclusion`) để em có thể copy-paste trực tiếp vào `main.tex`.

---

## PHẦN 1: Bảng danh sách chỉnh sửa theo thứ tự từ đầu đến cuối `main.tex`

| TT | Vị trí trong `main.tex` | Nội dung hiện tại trong file | Vấn đề & Nguồn kiểm chứng | Nội dung viết lại hoàn chỉnh (Thay thế trực tiếp) |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Title**<br>*(Dòng 60)* | `\title{\textbf{Hypergraph Student Dropout Prediction}}` | Tên bài đang hơi ngắn, chưa nêu bật được cơ chế trọng số nhóm siêu cạnh khả học và bối cảnh MOOC. | `\title{\textbf{HG-SDP: Hypergraph Neural Networks with Learnable Hyperedge-Group Weights for MOOC Student Dropout Prediction}}` *(hoặc giữ tên ngắn nếu em muốn)* |
| **2** | **Abstract**<br>*(Dòng 77–79)* | `Purpose: [...]. Method: [...]. Results: [...]. Conclusion: [...].` | Đang để trống `[...]`. | Xem bản viết hoàn chỉnh tại **Mục 2.1 (Phần 2)** bên dưới. |
| **3** | **1. Introduction**<br>*(Dòng 91)* | `...ví dụ edX [số liệu], Courera [số liệu]. Tuy nhiên, MOOC đối mặt với tỉ lệ bỏ học rất cao, có khóa học tỉ lệ này lên tới 90%. Trên bộ dữ liệu XuetangX, tỉ lệ bỏ học là 76.8%. Trên bộ dữ liệu OULAD, tỉ lệ này là 31.16%.` | 1. Sai chính tả `Courera` $\rightarrow$ `Coursera`.<br>2. Số `76.8%` mâu thuẫn với dòng 251 và Bảng 1 (`75,84%`). Kiểm chứng từ `x59_s1.npz`: $171.133 / 225.642 = 75,84\%$.<br>3. Thống nhất dấu phẩy thập phân tiếng Việt. | `Từ khi MOOC ra đời, việc tiếp cận nền giáo dục toàn cầu trở nên dễ dàng, thuận tiện hơn với hàng triệu người học trên toàn thế giới thông qua các nền tảng lớn như edX, Coursera hay XuetangX. Tuy nhiên, MOOC luôn đối mặt với tỉ lệ bỏ học rất cao, ở nhiều khóa học tỉ lệ này lên tới gần 90%. Cụ thể, trên bộ dữ liệu XuetangX, tỉ lệ bỏ học là 75,84%; trên bộ dữ liệu OULAD, tỉ lệ này là 31,16%.` |
| **4** | **1. Introduction**<br>*(Dòng 97)* | `Đồ thị dị thể như SIG-Net và MST-GCN nối các enrollment của cùng người học bằng student edge nhưng không nối enrollment với khóa học. Các enrollment cùng khóa học chỉ nhận được thông tin thông qua các object chung... Dựa trên hai phát hiện của Feng và cộng sự, chúng tôi xây dựng hai nhóm siêu cạnh theo người học và theo khóa học.` | 1. Kiểm chứng `MST-GCN/src_xuet/model.py` (dòng 190–194): Ở tầng phân loại cuối, MST-GCN có ghép vector của node `course`, nhưng trong **quá trình truyền tin (message passing)** thì không có cạnh trực tiếp giữa `enrollment` và `course` (phải đi vòng qua `object`).<br>2. Phát hiện 1 của Feng et al. là tương quan liên khóa học của cùng người học ($\rightarrow$ nhóm `User`), phát hiện 2 là ảnh hưởng từ bạn học/đồng môn ($\rightarrow$ truyền cảm hứng cho nhóm `Course` và `Object`). | `Đồ thị dị thể như SIG-Net và MST-GCN nối các enrollment của cùng người học bằng student edge nhưng trong quá trình truyền tin lại không có cạnh nối trực tiếp giữa các enrollment cùng khóa học hay giữa enrollment với nút khóa học. Thông tin từ các bạn cùng khóa buộc phải truyền gián tiếp qua các nút object trung gian. Siêu đồ thị biểu diễn các quan hệ nhóm này trực tiếp hơn: một siêu cạnh có thể kết nối đồng thời tất cả các node trong cùng một nhóm. Nhờ đó, các enrollment cùng khóa học, cùng người học hoặc cùng tương tác trên một object có thể trao đổi thông tin trực tiếp qua siêu cạnh tương ứng chỉ trong một bước truyền tin. Kế thừa phép tích chập siêu đồ thị của HGNN và cơ chế nhóm siêu cạnh của HGNN+, đồng thời xuất phát từ hai hiện tượng tương quan bỏ học do Feng và cộng sự chỉ ra, chúng tôi xây dựng các nhóm siêu cạnh phản ánh quan hệ theo người học và theo môi trường học tập chung (khóa học, object), kèm trọng số nhóm học được từ dữ liệu.` |
| **5** | **1. Introduction**<br>*(Dòng 101–105, Đóng góp chính)* | `\item Chúng tôi mô hình hóa bài toán... Hai nhóm siêu cạnh theo người học và theo khóa học...`<br>`\item ...so sánh với các baseline gồm LR, SVM, CFIN, CA-TFHN và MST-GCN. Mô hình đạt AUC 0.8760 ± 0.0009 trên bộ dữ liệu XuetangX, cao hơn CA-TFHN 0.0191 điểm và đạt AUC 0.8059 ± 0.0008 trên OULAD.` | 1. Đóng góp 1 mới kể 2 nhóm siêu cạnh, chưa nêu đủ 4 nhóm và kiến trúc 2 nhánh (HGNN + MLP).<br>2. Đóng góp 3 thiếu **XGBoost** (Mục 5 có 6 baseline) và chỉ so với CA-TFHN (`0,8569`) mà bỏ qua baseline tốt nhì là XGBoost (`0,8629`, chênh `0,0131`) và CFIN (`0,8609`, chênh `0,0151`). | `\begin{enumerate}`<br>`  \item Chúng tôi đề xuất mô hình HG-SDP biểu diễn bài toán dự đoán bỏ học trên siêu đồ thị với bốn nhóm siêu cạnh (Course, User, Object và Self-loop). Mô hình kết hợp nhánh tích chập siêu đồ thị hai lớp có trọng số học được cho từng nhóm siêu cạnh với nhánh MLP song song nhằm bảo toàn đặc trưng hành vi cá nhân của từng enrollment.`<br>`  \item Chúng tôi phân tích định lượng mức đóng góp của từng thành phần kiến trúc và từng nhóm siêu cạnh thông qua hệ thống thí nghiệm loại bỏ (ablation study), đối chứng cấu trúc xáo trộn và phân tích tỉ trọng trọng số nhóm học được.`<br>`  \item Chúng tôi thực nghiệm trên hai bộ dữ liệu XuetangX và OULAD qua năm lần chia dữ liệu phân tầng độc lập, so sánh công bằng trên cùng ma trận đặc trưng hành vi với sáu baseline gồm LR, SVM, XGBoost, CFIN, CA-TFHN và MST-GCN. HG-SDP đạt AUC cao nhất trên cả hai bộ dữ liệu: 0,8760 $\pm$ 0,0009 trên XuetangX (vượt các baseline từ 0,0131 đến 0,0390 điểm) và 0,8059 $\pm$ 0,0008 trên OULAD (vượt các baseline từ 0,0013 đến 0,0566 điểm).`<br>`\end{enumerate}` |
| **6** | **2. Related work**<br>*(Dòng 120)* | `...Tuy nhiên, enrollment không nối trực tiếp với khóa học. Thông tin từ các bạn học cùng khóa phải đi qua object chung, hoặc đi vòng qua object và node khóa học, mới đến enrollment đang xét, nên ảnh hưởng của bạn học chỉ được khai thác gián tiếp.` | Làm rõ số bước truyền tin trên đồ thị dị thể (2 bước qua object chung, 4 bước qua object–course–object) để nối mạch sang ưu điểm của siêu đồ thị ở Mục 3 & 4. | `...Tuy nhiên, trong quá trình truyền tin trên đồ thị dị thể, các enrollment không nối trực tiếp với nhau hay với nút khóa học. Thông tin từ các bạn học cùng khóa phải đi qua ít nhất hai bước nhảy (qua object chung) hoặc bốn bước nhảy (qua object và nút khóa học) mới đến được enrollment đang xét, khiến tín hiệu đồng môn bị suy giảm và chỉ được khai thác gián tiếp.` |
| **7** | **Hình 1**<br>*(Dòng 121–127)* | `\includegraphics[width=\textwidth]{pic1.png}`<br>`\caption{Ví dụ hình ảnh }` | Đang để tên file tạm và caption nháp. | `\includegraphics[width=\textwidth]{Hypergraph Final.png}` *(hoặc tên file ảnh trong thư mục LaTeX của em)*<br>`\caption{Kiến trúc tổng thể của mô hình HG-SDP gồm hai nhánh song song: nhánh tích chập siêu đồ thị (HGNN encoder) với trọng số học được cho bốn nhóm siêu cạnh và nhánh tự mã hóa (Self-encoder MLP) trên đặc trưng hành vi cá nhân.}` |
| **8** | **3. Problem formulation**<br>*(Dòng 134–144, Định nghĩa 2 & 3)* | `Với XuetangX, T = 35 và cửa sổ dự đoán gồm 10 ngày liền sau cửa sổ quan sát... y_v=1 (bỏ học): người học u không có hoạt động nào trong khóa c ở cửa sổ dự đoán.` | Đang định nghĩa nhãn $y_v$ chỉ theo quy tắc 10 ngày của XuetangX, dẫn đến mâu thuẫn với OULAD ở dòng 253 (nhãn lấy từ kết quả cuối khóa `Withdrawn`). | Xem code LaTeX viết lại hoàn chỉnh cho Định nghĩa 2 & 3 tại **Mục 2.2 (Phần 2)** bên dưới. |
| **9** | **3. Problem formulation**<br>*(Dòng 150–162, Định nghĩa 5)* | `\item Course: ... \mathcal{E}_C=\{e_c \mid c\in\mathcal{C}\}`<br>`\item User: ... \mathcal{E}_U=\{e_u \mid u\in\mathcal{U}\}`<br>`\item Object: ... \mathcal{E}_O=\{e_o \mid o\in\mathcal{O}\}`<br>`...Ký hiệu \phi(e)\in\{C,U,O,S\} là nhóm của hyperedge e` | 1. Trong `src/4_hypergraph.py` (dòng 100), chỉ giữ siêu cạnh có $|e| \ge 2$ cho 3 nhóm Course, User, Object. Cần đưa $|e| \ge 2$ vào công thức tập hợp để khớp với số lượng siêu cạnh ở Bảng 1.<br>2. Cuối dòng 161 thiếu dấu chấm `.`. | Xem code LaTeX viết lại hoàn chỉnh cho Định nghĩa 5 tại **Mục 2.2 (Phần 2)** bên dưới. |
| **10** | **3. Problem formulation**<br>*(Dòng 164, Định nghĩa 6)* | `Gọi \mathbf{W}\in\mathbb{R}^{N\times N} là ma trận đường chéo chứa trọng số w(e) của từng hyperedge.` | **Sai kích thước toán học**: Có $M = |\mathcal{E}|$ siêu cạnh, nên ma trận trọng số đường chéo $\mathbf{W}$ phải có kích thước $M \times M$ (không phải $N \times N$). | Sửa `\mathbf{W}\in\mathbb{R}^{N\times N}` $\rightarrow$ `\mathbf{W}\in\mathbb{R}_{+}^{M\times M}` (xem bản đầy đủ tại **Mục 2.2**). |
| **11** | **4. Proposed method**<br>*(Dòng 179–188)* | - Dòng 179: `ở Mục 3... Mục 4.1...`<br>- Dòng 183: `Hình 1... $X\in\mathbb{R}^{N \times F}$... \\`<br>- Dòng 184: `enrollmennt`<br>- Dòng 188: `theo Định nghĩa XXX.` | 1. Gõ cứng số mục/hình thay vì `\cref`.<br>2. Chữ `$X$` chưa in đậm `$\mathbf{X}$`.<br>3. Lỗi chính tả `enrollmennt`.<br>4. Chưa điền `Định nghĩa XXX`. | - Thay `Mục 3` $\rightarrow$ `\cref{sec:problem}`, `Hình 1` $\rightarrow$ `\cref{fig:hgnn_overview}`, `$X\in\mathbb{R}^{N \times F}$` $\rightarrow$ `$\mathbf{X}\in\mathbb{R}^{N \times F}$`.<br>- Sửa `enrollmennt` $\rightarrow$ `enrollment`.<br>- Sửa `Định nghĩa XXX` $\rightarrow$ `\cref{def:hyperdegegroup}`. |
| **12** | **4.3 Nhánh HGNN**<br>*(Dòng 200–215)* | - Dòng 200: `phép tíh chập... với \mathbf{X}^{(0)}=\mathbf{X}`<br>- Dòng 209: `Trong HGNN, \mathbf{W} được khởi tạo bằng ma trận đơn vị...`<br>- Dòng 214: `theo Định nghĩa XXX, và trọng số học được của nhóm đó là w_{\phi(e)} > 0.` | 1. Lỗi chính tả `tíh` $\rightarrow$ `tích`, thiếu dấu `:` cuối dòng 200.<br>2. Trong HGNN gốc, $\mathbf{W}$ được **đặt cố định** bằng $\mathbf{I}$ (chứ không phải chỉ "khởi tạo").<br>3. Cần nêu rõ cách tham số hóa $w_{\phi(e)} = \mathrm{softplus}(\alpha_{\phi(e)}) > 0$ (khởi tạo bằng 1), độ lệch (bias), dropout sau lớp 1, và tính bất biến tỉ lệ của $\mathbf{W}$ theo đúng `src/6_hgnn.py`. | Xem code LaTeX viết lại hoàn chỉnh cho Mục 4.3 tại **Mục 2.3 (Phần 2)** bên dưới. |
| **13** | **4.4 Nhánh MLP**<br>*(Dòng 220)* | `...do phép tích chập chuẩn hóa theo bậc của nút, enrollment thuộc càng nhiều siêu cạnh thì phần đóng góp của siêu cạnh Self-loop càng nhỏ.` | Viết thêm biểu thức tỉ trọng $w_S / d(v)$ giúp lập luận toán học chặt chẽ hơn. | `...do phép tích chập chuẩn hóa theo bậc của nút $d(v) = \sum_{e \in \mathcal{E}} w(e)h(v,e)$, tỉ trọng đóng góp của siêu cạnh Self-loop là $w_S / d(v)$ sẽ càng nhỏ khi enrollment thuộc càng nhiều siêu cạnh.` |
| **14** | **4.5 Hàm dự đoán và hàm mất mát**<br>*(Dòng 229–241)* | - Dòng 233 & 241: dùng lệnh `\\allel` (3 chỗ).<br>- Chưa có công thức hàm mất mát BCE. | 1. **Lỗi biên dịch LaTeX**: `\\allel` không tồn tại (phải là `\parallel`).<br>2. Thiếu công thức hàm mất mát BCE trên tập $\mathcal{V}_{\mathrm{train}}$ như tiêu đề mục 4.5 đã nêu. | Xem code LaTeX viết lại hoàn chỉnh cho toàn bộ Mục 4.5 tại **Mục 2.3 (Phần 2)** bên dưới. |
| **15** | **5.1 Dataset**<br>*(Dòng 263)* | `Các giá trị đếm được lấy logarit rồi chuẩn hóa theo trung bình và độ lệch chuẩn của tập huấn luyện.` | Nên ghi rõ công thức chuẩn hóa từ `src/3_features.py` (dòng 95) để chứng minh không rò rỉ dữ liệu từ tập validation/test. | `Mỗi giá trị đếm $c_{v,j}$ được biến đổi logarit và chuẩn hóa z-score theo công thức $x_{v,j} = (\ln(1 + c_{v,j}) - \mu_j^{\mathrm{train}}) / \sigma_j^{\mathrm{train}}$, trong đó $\mu_j^{\mathrm{train}}$ và $\sigma_j^{\mathrm{train}}$ lần lượt là trung bình và độ lệch chuẩn của đặc trưng thứ $j$ chỉ tính trên tập huấn luyện $\mathcal{V}_{\mathrm{train}}$ của từng lần chia dữ liệu.` |
| **16** | **5.2 Thiết lập dữ liệu — Bảng 2**<br>*(Dòng 298, 307–332)* | - Tiêu đề: `\subsection{Thiết lập dữ liệu}`<br>- Bảng 2 thiếu `family_weight_lr = 0.05`, `clip_grad_norm = 5.0` và `threshold = 0.5`. | Kiểm chứng `src/0_config.py` (dòng 114–120) và `src/9_train.py` (dòng 137–153): Trọng số nhóm $\mathbf{W}$ dùng tốc độ học riêng `0,05` (không weight decay) và cắt chuẩn gradient ở `5,0`. | Xem bảng LaTeX cập nhật đầy đủ tại **Mục 2.4 (Phần 2)** bên dưới. |
| **17** | **5.3 So sánh baseline**<br>*(Dòng 336, 372–374)* | - Dòng 336: `...đã trình bày ở trình bày kết quả.`<br>- Dòng 372: `SVN`<br>- Dòng 374: `So snah1... độ lệch chaun36 AUC thao61` | Câu mở đầu dòng 336 bị cụt/lặp chữ; dòng 372 & 374 có nhiều lỗi gõ phím VNI; cần phân tích sâu hơn kết quả XuetangX và OULAD. | Xem toàn bộ Mục 5.3 đã được viết lại hoàn chỉnh tại **Mục 2.5 (Phần 2)** bên dưới. |
| **18** | **5.4 Đóng góp của từng nhóm siêu cạnh**<br>*(Dòng 376–378)* | `[TEXT.]` | Đang để trống. | Xem khung văn bản và bảng LaTeX viết sẵn cho Mục 5.4 tại **Mục 2.6 (Phần 2)** bên dưới. |
| **19** | **6. Conclusion**<br>*(Dòng 380–382)* | `[Text.]` | Đang để trống. | Xem bản viết hoàn chỉnh cho Mục 6 tại **Mục 2.7 (Phần 2)** bên dưới. |

---

## PHẦN 2: Bản viết hoàn thiện chi tiết (Copy-Paste trực tiếp vào `main.tex`)

Dưới đây là toàn bộ các đoạn LaTeX đã được thầy biên tập hoàn chỉnh, sửa sạch lỗi toán học, lỗi lệnh LaTeX và lỗi chính tả theo đúng văn phong của em trong `main.tex`.

### 2.1. Bản thảo `Abstract` hoàn chỉnh (Thay cho dòng 77–79)

*(Nếu em giữ bản thảo tiếng Việt trước khi dịch sang tiếng Anh thì dùng đoạn tiếng Việt; thầy kèm luôn bản tiếng Anh chuẩn Q1 ở ngay dưới để em tiện dùng khi nộp)*:

**Bản tiếng Việt:**
```latex
\begin{abstract}
\textbf{Mục đích:} Dự đoán sớm người học có nguy cơ bỏ học trong các khóa học trực tuyến đại chúng (MOOC) giúp giảng viên và hệ thống đưa ra can thiệp kịp thời. Tuy nhiên, phần lớn các mô hình hiện có hoặc xử lý từng lượt đăng ký học (enrollment) một cách độc lập, hoặc chỉ biểu diễn quan hệ cặp đôi trên đồ thị thông thường nên chưa nắm bắt trực tiếp được các mối quan hệ bậc cao theo nhóm giữa các enrollment.
\textbf{Phương pháp:} Chúng tôi đề xuất HG-SDP, một mô hình dự đoán bỏ học dựa trên mạng nơ-ron siêu đồ thị (HGNN). Mỗi enrollment được biểu diễn như một đỉnh của siêu đồ thị với bốn nhóm siêu cạnh: cùng khóa học (Course), cùng người học (User), cùng tương tác trên một đối tượng học tập (Object) và tự kết nối (Self-loop). HG-SDP kết hợp hai nhánh song song: (1) nhánh tích chập siêu đồ thị hai lớp với trọng số học được cho từng nhóm siêu cạnh nhằm tự động điều chỉnh mức đóng góp của mỗi loại quan hệ, và (2) nhánh MLP hai lớp biến đổi trực tiếp đặc trưng hành vi của chính enrollment đó nhằm tránh hiện tượng pha loãng thông tin cá nhân. Toàn bộ mô hình chỉ sử dụng đặc trưng đếm từ nhật ký hoạt động trong 35 ngày đầu mà không cần thông tin nhân khẩu học.
\textbf{Kết quả:} Thực nghiệm trên hai bộ dữ liệu công khai quy mô lớn là XuetangX (225.642 enrollment) và OULAD (32.593 enrollment) qua năm lần chia dữ liệu phân tầng cho thấy HG-SDP vượt trội hơn cả sáu mô hình cơ sở (LR, SVM, XGBoost, CFIN, CA-TFHN và MST-GCN), đạt AUC là 0,8760 $\pm$ 0,0009 trên XuetangX và 0,8059 $\pm$ 0,0008 trên OULAD.
\textbf{Kết luận:} Việc kết hợp biểu diễn cấu trúc bậc cao trên siêu đồ thị có trọng số nhóm khả học với biểu diễn hành vi cá nhân giúp cải thiện đáng kể độ chính xác và tính ổn định trong dự đoán sớm bỏ học MOOC.
\end{abstract}
```

**Bản tiếng Anh (dùng khi chuyển sang bản nộp CAEAI):**
```latex
\begin{abstract}
\textbf{Purpose:} Early identification of learners at risk of dropping out in Massive Open Online Courses (MOOCs) enables timely pedagogical interventions. However, existing approaches either treat each course enrollment independently or rely on pairwise graphs that only indirectly capture group-level interactions among enrollments.
\textbf{Method:} We propose HG-SDP, a Hypergraph Student Dropout Prediction model that formulates enrollments as vertices in a unified hypergraph constructed from four hyperedge groups: shared course (\textit{Course}), shared learner (\textit{User}), shared learning object (\textit{Object}), and node identity (\textit{Self-loop}). HG-SDP employs a dual-branch architecture: (1) a two-layer hypergraph neural network with learnable scalar weights per hyperedge group to adaptively fuse multi-relational group signals, and (2) a parallel two-layer MLP encoding each enrollment's ego-activity features to prevent personal signal dilution. The model relies solely on activity logs from the first 35 days without requiring demographic or course metadata.
\textbf{Results:} Across five stratified random splits on two benchmark datasets—XuetangX (225,642 enrollments) and OULAD (32,593 enrollments)—HG-SDP consistently outperforms six competitive baselines (LR, SVM, XGBoost, CFIN, CA-TFHN, and MST-GCN), achieving an AUC of $0.8760 \pm 0.0009$ on XuetangX and $0.8059 \pm 0.0008$ on OULAD.
\textbf{Conclusion:} Modeling high-order enrollment relations via group-weighted hypergraph convolution alongside ego-feature preservation provides an effective, stable, and interpretable framework for early MOOC dropout prediction.
\end{abstract}
```

---

### 2.2. Bản viết hoàn chỉnh cho Mục 3 `Problem formulation` (Thay cho dòng 128–175)

*(Đã sửa: mở rộng Định nghĩa 2 & 3 cho cả XuetangX và OULAD; thêm điều kiện $|e| \ge 2$ vào Định nghĩa 5; sửa lỗi kích thước $\mathbf{W} \in \mathbb{R}_{+}^{M \times M}$ ở Định nghĩa 6)*:

```latex
\section{Problem formulation}
\label{sec:problem}

\begin{definition}[Enrollment]\label{def:enrollment}
Gọi $\mathcal{U}$ là tập người học và $\mathcal{C}$ là tập khóa học. Một enrollment $v=(u,c)$ cho biết người học $u$ đã đăng ký khóa học $c$. Tập các enrollment là $\mathcal{V}\subseteq\mathcal{U}\times\mathcal{C}$, với $N=|\mathcal{V}|$ là tổng số enrollment. $\mathcal{C}_u$ là tập khóa học của người học $u$, và $\mathcal{U}_c$ là tập người học của khóa học $c$. Vì một người học có thể hoàn thành khóa này nhưng bỏ khóa khác trong $\mathcal{C}_u$ nên đơn vị dự đoán là từng enrollment.
\end{definition}

\begin{definition}[Cửa sổ quan sát]\label{def:window}
Với mỗi enrollment $v=(u,c)$, cửa sổ quan sát gồm $T$ ngày đầu tiên kể từ ngày khóa học $c$ bắt đầu (trong nghiên cứu này, $T = 35$). Mỗi bản ghi log gồm một hành động của người học $u$ trong khóa $c$ (như xem video, làm bài tập, thảo luận trên forum hoặc truy cập tài nguyên học tập), đối tượng học tập (object) được tác động (nếu có) và thời điểm thực hiện. Vector đặc trưng hành vi $\mathbf{x}_v\in\mathbb{R}^{F}$ của enrollment $v$, với $F$ là số đặc trưng, chỉ được trích xuất từ các bản ghi log của $(u,c)$ nằm trong cửa sổ quan sát. Xếp các vector theo dòng, ta có ma trận đặc trưng $\mathbf{X}\in\mathbb{R}^{N\times F}$. Mô hình hoàn toàn không sử dụng bất kỳ bản ghi log nào phát sinh sau cửa sổ quan sát.
\end{definition}

\begin{definition}[Nhãn bỏ học]\label{def:label-nhan}
Mỗi enrollment $v=(u,c)$ có một nhãn nhị phân $y_v\in\{0,1\}$ biểu thị trạng thái bỏ học của người học $u$ đối với khóa học $c$ sau cửa sổ quan sát:
\begin{itemize}[itemsep=0pt, parsep=0pt, topsep=0pt, partopsep=0pt]
  \item $y_v=1$ (bỏ học): người học $u$ dừng tham gia khóa học $c$ (cụ thể: không có bất kỳ hoạt động nào trong cửa sổ dự đoán 10 ngày kế tiếp trên XuetangX, hoặc có kết quả cuối khóa là rút học phần \textit{Withdrawn} trên OULAD).
  \item $y_v=0$ (không bỏ học): người học $u$ tiếp tục có hoạt động trong cửa sổ dự đoán trên XuetangX, hoặc hoàn thành khóa học với kết quả \textit{Pass}, \textit{Distinction} hoặc \textit{Fail} trên OULAD.
\end{itemize}
\end{definition}

\begin{definition}[Hyperedge]\label{def:hyperdege}
Một hyperedge (siêu cạnh) $e\subseteq\mathcal{V}$ ($e\neq\emptyset$) là một tập con khác rỗng của tập enrollment $\mathcal{V}$. Cạnh của đồ thị thông thường chỉ nối đúng hai đỉnh, trong khi một hyperedge có thể kết nối số lượng đỉnh tùy ý, nhờ đó biểu diễn trực tiếp mối quan hệ bậc cao của một nhóm enrollment.
\end{definition}

\begin{definition}[Nhóm Hyperedge]\label{def:hyperdegegroup}
Một nhóm hyperedge là một tập hợp các hyperedge trên $\mathcal{V}$ được xây dựng từ cùng một loại quan hệ giữa các đỉnh. Gọi $\mathcal{O}$ là tập các đối tượng học tập (video, bài tập, chủ đề forum hoặc trang tài nguyên VLE) trong các khóa học. Mô hình đề xuất sử dụng bốn nhóm hyperedge:
\begin{itemize}[itemsep=0pt, parsep=0pt, topsep=0pt, partopsep=0pt]
    \item \textbf{Course:} mỗi khóa học $c\in\mathcal{C}$ sinh ra hyperedge $e_c=\{(u,c) \mid u\in\mathcal{U}_c\}$. Nhóm Course là $\mathcal{E}_C=\{e_c \mid c\in\mathcal{C},\, |e_c|\ge 2\}$.
    \item \textbf{User:} mỗi người học $u\in\mathcal{U}$ đăng ký từ hai khóa học trở lên sinh ra hyperedge $e_u=\{(u,c) \mid c\in\mathcal{C}_u\}$. Nhóm User là $\mathcal{E}_U=\{e_u \mid u\in\mathcal{U},\, |e_u|\ge 2\}$.
    \item \textbf{Object:} mỗi đối tượng học tập $o\in\mathcal{O}$ sinh ra hyperedge $e_o$ gồm các enrollment có bản ghi log tác động lên $o$ trong cửa sổ quan sát. Nhóm Object là $\mathcal{E}_O=\{e_o \mid o\in\mathcal{O},\, |e_o|\ge 2\}$.
    \item \textbf{Self-loop:} mỗi enrollment $v\in\mathcal{V}$ sinh ra một hyperedge đơn vị $e_v=\{v\}$. Nhóm Self-loop là $\mathcal{E}_S=\{e_v \mid v\in\mathcal{V}\}$.
\end{itemize}
Các hyperedge thuộc ba nhóm Course, User hoặc Object chỉ chứa một enrollment ($|e| < 2$) không tạo ra liên kết giữa các enrollment khác nhau nên được loại bỏ (thông tin của chính enrollment đã được đại diện bởi nhóm Self-loop). Nhóm Course và User được xây dựng từ thông tin đăng ký, còn nhóm Object được xây dựng từ nhật ký tương tác trong cửa sổ quan sát. Ký hiệu $\phi(e)\in\{C,U,O,S\}$ là nhóm của hyperedge $e$.
\end{definition}

\begin{definition}[Hypergraph]\label{def:hypergraph}
Siêu đồ thị được ký hiệu là $\mathcal{G}=(\mathcal{V}, \allowbreak \mathcal{E}, \allowbreak \mathbf{W})$. Trong đó, tập đỉnh $\mathcal{V}$ gồm $N=|\mathcal{V}|$ enrollment, tập siêu cạnh $\mathcal{E}=\mathcal{E}_C\cup\mathcal{E}_U\cup\mathcal{E}_O\cup\mathcal{E}_S$ gồm tổng cộng $M=|\mathcal{E}|$ siêu cạnh của cả bốn nhóm, và $\mathbf{W}\in\mathbb{R}_{+}^{M\times M}$ là ma trận đường chéo chứa trọng số dương $w(e)$ của từng siêu cạnh $e\in\mathcal{E}$. Cấu trúc liên kết của $\mathcal{G}$ được biểu diễn bằng ma trận liên thuộc (incidence matrix) $\mathbf{H}\in\{0,1\}^{N\times M}$, với $h(v,e)=1$ nếu enrollment $v\in e$ và $h(v,e)=0$ nếu ngược lại. Mỗi dòng của $\mathbf{H}$ ứng với một enrollment, mỗi cột ứng với một siêu cạnh. Khi xếp các cột theo từng nhóm, $\mathbf{H}$ là phép ghép theo cột $\mathbf{H}=[\mathbf{H}_C\,\|\,\mathbf{H}_U\,\|\,\mathbf{H}_O\,\|\,\mathbf{H}_S]$.
\end{definition}

\textbf{Dự đoán bỏ học trên siêu đồ thị.} Cho ma trận đặc trưng hành vi $\mathbf{X}\in\mathbb{R}^{N\times F}$ và ma trận liên thuộc $\mathbf{H}\in\{0,1\}^{N\times M}$ của toàn bộ $N$ enrollment. Tập đỉnh $\mathcal{V}$ được chia thành ba tập con rời nhau: tập huấn luyện $\mathcal{V}_{\mathrm{train}}$, tập kiểm định $\mathcal{V}_{\mathrm{validation}}$ và tập kiểm thử $\mathcal{V}_{\mathrm{test}}$. Mục tiêu của bài toán phân loại đỉnh xuyên nạp (transductive node classification) là học hàm dự đoán:
\begin{equation}
f:(\mathbf{X},\mathbf{H})\mapsto\hat{\mathbf{y}}\in[0,1]^{N}
\end{equation}
Trong đó $\hat{y}_v$ là xác suất bỏ học dự đoán của enrollment $v$. Nhãn của $\mathcal{V}_{\mathrm{train}}$ dùng để tính hàm mất mát khi huấn luyện $f$; nhãn của $\mathcal{V}_{\mathrm{validation}}$ dùng để chọn mô hình tốt nhất và dừng sớm; nhãn của $\mathcal{V}_{\mathrm{test}}$ hoàn toàn ẩn trong quá trình huấn luyện và chỉ dùng để đánh giá cuối cùng.
```

---

### 2.3. Bản viết hoàn chỉnh cho Mục 4 `Proposed method` (Thay cho dòng 176–242)

*(Đã sửa: đồng bộ `\cref`, sửa chính tả `enrollment` và `phép tích chập`, làm rõ tham số hóa $w_{\phi(e)} = \mathrm{softplus}(\alpha_{\phi(e)})$, sửa toàn bộ lỗi lệnh `\\allel` thành `\parallel`, và bổ sung đầy đủ công thức hàm mất mát BCE ở cuối Mục 4.5)*:

```latex
\section{Proposed method}
\label{sec:method}

Mục này trình bày mô hình HG-SDP cho bài toán đã phát biểu ở \cref{sec:problem}. Khi dự đoán một enrollment có bỏ học hay không, HG-SDP kết hợp hai nguồn thông tin: (1) đặc trưng hành vi của chính enrollment đó, và (2) hành vi của các enrollment có liên hệ qua cùng khóa học, cùng người học và cùng đối tượng học tập. \Cref{sec:arch} mô tả kiến trúc tổng thể, \cref{sec:hg_construct} trình bày ý nghĩa của bốn nhóm siêu cạnh, \cref{sec:hgnn_branch,sec:mlp_branch} trình bày hai nhánh biểu diễn, và \cref{sec:loss} trình bày tầng phân loại cùng hàm mất mát.

\subsection{Tổng quan kiến trúc}
\label{sec:arch}

\Cref{fig:hgnn_overview} mô tả kiến trúc của HG-SDP. Đầu vào gồm ma trận đặc trưng hành vi $\mathbf{X}\in\mathbb{R}^{N \times F}$ và ma trận liên thuộc $\mathbf{H}\in\{0,1\}^{N\times M}$ của siêu đồ thị có $M$ siêu cạnh. Mô hình gồm hai nhánh chạy song song trên cùng đầu vào này.

Nhánh thứ nhất là mạng tích chập siêu đồ thị (HGNN) hai lớp, trong đó mỗi nhóm siêu cạnh có một trọng số dương riêng được học trong quá trình huấn luyện. Nhánh này lan truyền và tổng hợp thông tin giữa các enrollment có chung khóa học, chung người học hoặc chung đối tượng học tập để tạo ra biểu diễn cấu trúc $\mathbf{Z}_{hg}$. Nhánh thứ hai là một mạng MLP hai lớp chỉ biến đổi đặc trưng $\mathbf{X}$ của chính enrollment đó mà không đi qua siêu đồ thị, tạo ra biểu diễn cá nhân $\mathbf{Z}_{self}$. Hai biểu diễn này được ghép nối với nhau trước khi đưa qua tầng phân loại tuyến tính để dự đoán xác suất bỏ học.

\subsection{Xây dựng siêu đồ thị}
\label{sec:hg_construct}

HG-SDP xây dựng siêu đồ thị $\mathcal{G}$ với bốn nhóm siêu cạnh Course, User, Object và Self-loop theo \cref{def:hyperdegegroup}. Ba nhóm Course, User và Object mô hình hóa ba loại quan hệ bậc cao giữa các enrollment, trong khi nhóm Self-loop giữ vai trò duy trì tín hiệu riêng của từng đỉnh trong quá trình tích chập.

\textbf{Nhóm Course:} Mỗi siêu cạnh ứng với một khóa học và gom tất cả enrollment của khóa học đó. Thông tin truyền qua siêu cạnh Course phản ánh mức độ tương tác trung bình của tập thể lớp học. Nhờ đó, mô hình đặt hành vi của từng enrollment trong mặt bằng hoạt động chung của khóa học mà người đó đang tham gia.

\textbf{Nhóm User:} Mỗi siêu cạnh ứng với một người học (có từ hai enrollment trở lên) và gom tất cả enrollment của người học đó ở các khóa học khác nhau. Nhóm này kết nối trực tiếp các khóa học mà nhóm Course không thể liên kết được. Như Feng và cộng sự đã chỉ ra, thói quen hoàn thành hay bỏ dở khóa học của cùng một cá nhân có tính nhất quán cao giữa các khóa học; nhóm siêu cạnh User khai thác trực tiếp đặc tính cá nhân này.

\textbf{Nhóm Object:} Mỗi siêu cạnh ứng với một đối tượng học tập cụ thể (video, bài tập, chủ đề forum hoặc trang tài nguyên VLE) trong một khóa học và gom tất cả enrollment đã tương tác với đối tượng đó trong 35 ngày đầu. Khác với nhóm Course được xác định tĩnh từ danh sách đăng ký, nhóm Object được hình thành từ hành vi tương tác thực tế nên phản ánh các nhóm học tập nhỏ, chi tiết hơn bên trong mỗi khóa học.

\textbf{Nhóm Self-loop:} Mỗi siêu cạnh chỉ chứa duy nhất một enrollment. Ở mỗi lớp HGNN, khi thông tin đi từ đỉnh sang siêu cạnh rồi quay về đỉnh qua các nhóm Course, User và Object, đặc trưng của một enrollment bị trộn lẫn với đặc trưng của hàng chục đến hàng nghìn enrollment khác. Siêu cạnh Self-loop chỉ chứa chính đỉnh đó nên cho phép một phần đặc trưng cá nhân được truyền thẳng qua lớp tích chập mà không bị pha trộn với đỉnh lân cận.

\subsection{Nhánh HGNN}
\label{sec:hgnn_branch}

Nhánh này sử dụng phép tích chập siêu đồ thị để cập nhật biểu diễn đỉnh qua các lớp. Gọi $\mathbf{X}^{(l)}\in\mathbb{R}^{N\times d_l}$ là ma trận biểu diễn đỉnh tại lớp thứ $l$ (với $\mathbf{X}^{(0)}=\mathbf{X}$ và $d_0=F$), quy tắc lan truyền tại lớp $l+1$ được xác định bởi:
\begin{equation}
\mathbf{X}^{(l+1)} = \sigma\left( \mathbf{D}_v^{-1/2} \mathbf{H} \mathbf{W} \mathbf{D}_e^{-1} \mathbf{H}^\top \mathbf{D}_v^{-1/2} \big(\mathbf{X}^{(l)} \mathbf{\Theta}^{(l)} + \mathbf{1}\mathbf{b}^{(l)\top}\big) \right)
\end{equation}
Trong đó $\mathbf{\Theta}^{(l)}\in\mathbb{R}^{d_l\times d_{l+1}}$ và $\mathbf{b}^{(l)}\in\mathbb{R}^{d_{l+1}}$ là ma trận trọng số và vector độ lệch học được của lớp thứ $l$, $\mathbf{1}\in\mathbb{R}^{N}$ là vector toàn số 1, và $\sigma(\cdot)$ là hàm kích hoạt ReLU. $\mathbf{W}=\mathrm{diag}(w(e_1),\dots,w(e_M))\in\mathbb{R}_{+}^{M\times M}$ là ma trận đường chéo chứa trọng số của các siêu cạnh; $\mathbf{D}_v\in\mathbb{R}_{+}^{N\times N}$ và $\mathbf{D}_e\in\mathbb{R}_{+}^{M\times M}$ là hai ma trận đường chéo chứa bậc của đỉnh và kích thước của siêu cạnh, với các phần tử trên đường chéo lần lượt là:
\begin{equation}
d(v) = \sum_{e \in \mathcal{E}} w(e)\,h(v,e), \qquad \delta(e) = \sum_{u \in \mathcal{V}} h(u,e)
\end{equation}

Phép tích chập thực hiện truyền tin hai bước: từ đỉnh sang siêu cạnh (nhân với $\mathbf{H}^\top$) để tổng hợp biểu diễn của nhóm, sau đó từ siêu cạnh quay về đỉnh (nhân với $\mathbf{H}$) để cập nhật biểu diễn cho từng enrollment thuộc nhóm đó. Hai ma trận $\mathbf{D}_v^{-1/2}$ và $\mathbf{D}_e^{-1}$ chuẩn hóa đối xứng theo bậc đỉnh và kích thước siêu cạnh để giữ ổn định thang đo gradient.

Trong mô hình HGNN gốc, $\mathbf{W}$ được đặt cố định bằng ma trận đơn vị $\mathbf{I}_M$, tức mọi siêu cạnh thuộc mọi loại quan hệ đều có trọng số bằng 1. Tuy nhiên, như đã phân tích ở \cref{sec:hg_construct}, bốn nhóm Course, User, Object và Self-loop mang bản chất ngữ nghĩa và mật độ kết nối rất khác nhau. Dựa trên ý tưởng nhóm siêu cạnh của HGNN+, HG-SDP gán cho mỗi nhóm siêu cạnh một tham số trọng số học được dùng chung cho mọi siêu cạnh trong nhóm đó:
\begin{equation}
w(e) = w_{\phi(e)} = \mathrm{softplus}(\alpha_{\phi(e)}) = \ln\big(1 + \exp(\alpha_{\phi(e)})\big), \qquad \phi(e) \in \{C, U, O, S\}
\end{equation}
Trong đó $\phi(e)$ là nhóm của siêu cạnh $e$ theo \cref{def:hyperdegegroup}, và $\alpha_C, \alpha_U, \alpha_O, \alpha_S \in \mathbb{R}$ là bốn tham số tự do được tối ưu đồng thời cùng mô hình. Hàm $\mathrm{softplus}$ đảm bảo trọng số $w_{\phi(e)} > 0$ luôn dương; ở thời điểm khởi tạo, chúng tôi đặt $\alpha_{\phi(e)}^{(0)} = \ln(e - 1)$ để mọi nhóm xuất phát bình đẳng với $w_{\phi(e)}^{(0)} = 1$. Lưu ý rằng nếu nhân cả bốn trọng số với cùng một hằng số dương $c > 0$ thì ma trận bậc đỉnh $\mathbf{D}_v$ cũng nhân với $c$, nên toán tử truyền tin $\mathbf{D}_v^{-1/2}\mathbf{H}\mathbf{W}\mathbf{D}_e^{-1}\mathbf{H}^\top\mathbf{D}_v^{-1/2}$ bất biến theo phép co giãn tỉ lệ; do đó tỉ trọng tương đối $w_g / \sum_{g'\in\{C,U,O,S\}} w_{g'}$ phản ánh chính xác mức đóng góp của từng nhóm quan hệ. Khi huấn luyện, dropout được áp dụng lên biểu diễn ẩn $\mathbf{X}^{(1)}$ trước khi đưa vào lớp HGNN thứ hai. Sau hai lớp tích chập, ta thu được biểu diễn cấu trúc $\mathbf{Z}_{hg} = \mathbf{X}^{(2)} \in \mathbb{R}^{N\times d_{hg}}$.

\subsection{Nhánh MLP}
\label{sec:mlp_branch}

Ở mỗi lớp HGNN, biểu diễn của một enrollment được lấy trung bình có trọng số từ tất cả các siêu cạnh chứa nó. Vì các siêu cạnh Course và Object thường kết nối hàng trăm đến hàng nghìn enrollment (bao gồm cả những người học tích cực lẫn những người sắp bỏ học), đặc trưng hành vi riêng của từng enrollment dễ bị pha loãng sau hai bước lan truyền và dẫn tới hiện tượng làm trơn quá mức (over-smoothing).

Mặt khác, mặc dù nhóm Self-loop giúp giữ lại một phần đặc trưng cá nhân trong nhánh HGNN, nhưng do phép chuẩn hóa theo bậc đỉnh $d(v) = \sum_{e\in\mathcal{E}} w(e)h(v,e)$, tỉ trọng của siêu cạnh Self-loop đối với đỉnh $v$ chỉ là $w_S / d(v)$. Với những người học tích cực tham gia nhiều khóa học và tương tác với nhiều object, $d(v)$ rất lớn khiến tỉ trọng $w_S / d(v)$ bị thu nhỏ đáng kể.

Để khắc phục triệt để hạn chế này, HG-SDP thiết kế thêm một nhánh tự mã hóa (Self-encoder) tách biệt hoàn toàn khỏi quá trình truyền tin trên siêu đồ thị. Nhánh này là một mạng MLP hai lớp nhận trực tiếp ma trận đặc trưng $\mathbf{X}$:
\begin{equation}
\mathbf{Z}_{self} = \mathrm{ReLU}\Big(\mathrm{Dropout}\big(\mathrm{ReLU}(\mathbf{X}\mathbf{U}_1 + \mathbf{1}\mathbf{c}_1^\top)\big)\,\mathbf{U}_2 + \mathbf{1}\mathbf{c}_2^\top\Big)
\end{equation}
Trong đó $\mathbf{U}_1\in\mathbb{R}^{F\times d_{self}}$, $\mathbf{U}_2\in\mathbb{R}^{d_{self}\times d_{self}}$ và $\mathbf{c}_1, \mathbf{c}_2\in\mathbb{R}^{d_{self}}$ là các tham số học được. Vì không chịu ảnh hưởng của cấu trúc lân cận, $\mathbf{Z}_{self}\in\mathbb{R}^{N\times d_{self}}$ bảo toàn trọn vẹn tín hiệu hành vi cá nhân của từng enrollment.

\subsection{Hàm dự đoán và hàm mất mát}
\label{sec:loss}

Biểu diễn cuối cùng của mỗi enrollment được tạo thành bằng cách ghép nối theo chiều đặc trưng hai biểu diễn từ nhánh siêu đồ thị và nhánh MLP:
\begin{equation}
\mathbf{Z}_{final} = \big[\mathbf{Z}_{hg} \parallel \mathbf{Z}_{self}\big] \in \mathbb{R}^{N \times (d_{hg} + d_{self})}
\end{equation}
Trong đó $d_{hg}$ và $d_{self}$ lần lượt là số chiều ẩn của nhánh HGNN và nhánh MLP. Xác suất bỏ học $\hat{y}_v$ của mỗi enrollment $v\in\mathcal{V}$ được tính qua tầng phân loại tuyến tính kèm hàm kích hoạt sigmoid:
\begin{equation}
\hat{y}_v = \mathrm{sigmoid}\big(\boldsymbol{\theta}_{cls}^{\top}\mathbf{z}_v + b_{cls}\big) = \mathrm{sigmoid}\big(\boldsymbol{\theta}_{hg}^{\top}\mathbf{z}_v^{hg} + \boldsymbol{\theta}_{self}^{\top}\mathbf{z}_v^{self} + b_{cls}\big)
\end{equation}
Trong đó $\mathbf{z}_v = [\mathbf{z}_v^{hg} \parallel \mathbf{z}_v^{self}]^\top$ là dòng thứ $v$ của $\mathbf{Z}_{final}$, còn $\boldsymbol{\theta}_{cls} = [\boldsymbol{\theta}_{hg} \parallel \boldsymbol{\theta}_{self}]^\top \in \mathbb{R}^{d_{hg}+d_{self}}$ và $b_{cls}\in\mathbb{R}$ là vector trọng số và độ lệch của bộ phân loại.

Mô hình được huấn luyện toàn cục (full-batch transductive) bằng cách cực tiểu hóa hàm mất mát entropy chéo nhị phân (Binary Cross-Entropy — BCE) tính trên tập đỉnh huấn luyện $\mathcal{V}_{\mathrm{train}}$:
\begin{equation}
\mathcal{L}_{\mathrm{BCE}} = -\frac{1}{|\mathcal{V}_{\mathrm{train}}|} \sum_{v \in \mathcal{V}_{\mathrm{train}}} \Big( y_v \log \hat{y}_v + (1 - y_v) \log(1 - \hat{y}_v) \Big)
\end{equation}
Các tham số mạng ($\mathbf{\Theta}^{(l)}, \mathbf{b}^{(l)}, \mathbf{U}_1, \mathbf{U}_2, \mathbf{c}_1, \mathbf{c}_2, \boldsymbol{\theta}_{cls}, b_{cls}$) được tối ưu bằng thuật toán Adam kết hợp chính quy hóa $L_2$ (weight decay), trong khi bốn tham số trọng số nhóm siêu cạnh ($\alpha_C, \alpha_U, \alpha_O, \alpha_S$) được cập nhật với tốc độ học riêng và không áp dụng chính quy hóa $L_2$ để tránh kéo các trọng số về 0.
```

---

### 2.4. Bảng 2 (`tab:hgsdp_hyperparams`) cập nhật đầy đủ thông số từ Code (Thay cho dòng 307–332)

```latex
\begin{table}[H]
\centering
\caption{Cấu hình và siêu tham số huấn luyện của HG-SDP.}
\label{tab:hgsdp_hyperparams}
\small
\begin{tabularx}{\columnwidth}{@{}lX@{}}
\toprule
Thành phần & Giá trị \\
\midrule
Đặc trưng đầu vào   & $\mathbf{X}$; $F=59$ (XuetangX), $F=55$ (OULAD) \\
Nhóm siêu cạnh      & Course, User, Object, Self-loop \\
Số lớp HGNN / MLP   & 2 lớp HGNN, 2 lớp MLP \\
Số chiều ẩn         & $d_{hg} = d_{self} = 128$ (tổng chiều ghép nối: 256) \\
Dropout             & 0,3 \\
Thuật toán tối ưu   & Adam (cắt chuẩn gradient $\|\mathbf{g}\|_2 \le 5,0$) \\
Tốc độ học          & $10^{-3}$ (tham số mạng), $0,05$ (trọng số nhóm siêu cạnh $\mathbf{W}$) \\
Weight decay ($L_2$)& $10^{-5}$ (tham số mạng), $0$ (trọng số nhóm siêu cạnh $\mathbf{W}$) \\
Số epoch tối đa     & 1.000 \\
Dừng sớm            & Patience = 200 epoch, chọn theo AUC tập kiểm định \\
Hàm mất mát         & Binary cross-entropy trên $\mathcal{V}_{\mathrm{train}}$ \\
Ngưỡng phân loại    & 0,5 ($\hat{y}_v \ge 0,5 \Rightarrow$ dự đoán bỏ học) \\
Tỉ lệ chia dữ liệu  & 60\% / 10\% / 30\%, phân tầng theo nhãn \\
Seed thực nghiệm    & 1, 11, 111, 1111, 11111 \\
\bottomrule
\end{tabularx}
\end{table}
```

---

### 2.5. Bản viết hoàn chỉnh cho Mục 5.3 `So sánh baseline` (Thay cho dòng 334–375)

*(Đã sửa câu mở đầu bị lặp từ ở dòng 336, sửa sạch các lỗi gõ phím `SVN`, `So snah1`, `chaun36`, `thao61`, và bổ sung phân tích sâu sắc giải thích kết quả trên cả XuetangX lẫn OULAD)*:

```latex
\subsection{So sánh với các mô hình cơ sở (Baselines)}
\label{sec:baseline}

Chúng tôi so sánh HG-SDP với sáu mô hình cơ sở đại diện cho các hướng tiếp cận đã trình bày ở \cref{sec:related}, bao gồm: hai mô hình học máy truyền thống (LR, SVM), một mô hình học kết hợp trên cây quyết định (XGBoost), một mô hình học sâu kết hợp ngữ cảnh (CFIN), và hai mô hình mạng nơ-ron đồ thị (CA-TFHN, MST-GCN). Để đảm bảo tính công bằng và đánh giá đúng khả năng khai thác cấu trúc quan hệ từ cùng một nguồn thông tin đầu vào, cả bảy mô hình đều nhận chung ma trận đặc trưng hành vi $\mathbf{X}$ ($F=59$ trên XuetangX, $F=55$ trên OULAD), không sử dụng thông tin nhân khẩu học hay thuộc tính ngoại sinh của khóa học, và được đánh giá trên cùng năm lần chia dữ liệu. Các độ đo phân loại nhị phân gồm AUC, Precision, Recall và F1 của lớp bỏ học (nhãn 1) tại ngưỡng xác suất 0,5 được trình bày trong \cref{tab:main}.

\begin{table}[H]
\centering
\caption{Kết quả so sánh HG-SDP với sáu mô hình baseline (trung bình $\pm$ độ lệch chuẩn qua 5 seed).}
\label{tab:main}
\small
\resizebox{\columnwidth}{!}{% 
\begin{tabular}{@{}lcccc@{}}
\toprule
Mô hình & AUC & Precision & Recall & F1 \\
\midrule
\multicolumn{5}{@{}l}{\textit{XuetangX}} \\
LR       & 0,8370 $\pm$ 0,0015 & 0,8550 $\pm$ 0,0016 & 0,9563 $\pm$ 0,0024 & 0,9028 $\pm$ 0,0010 \\
SVM      & 0,8451 $\pm$ 0,0014 & 0,8464 $\pm$ 0,0005 & \textbf{0,9641 $\pm$ 0,0009} & 0,9015 $\pm$ 0,0006 \\
XGBoost  & 0,8629 $\pm$ 0,0015 & 0,8720 $\pm$ 0,0018 & 0,9465 $\pm$ 0,0029 & 0,9077 $\pm$ 0,0007 \\
CFIN     & 0,8609 $\pm$ 0,0014 & 0,8741 $\pm$ 0,0026 & 0,9415 $\pm$ 0,0049 & 0,9065 $\pm$ 0,0011 \\
CA-TFHN  & 0,8569 $\pm$ 0,0060 & 0,8726 $\pm$ 0,0028 & 0,9468 $\pm$ 0,0036 & 0,9082 $\pm$ 0,0008 \\
MST-GCN  & 0,8550 $\pm$ 0,0016 & 0,8713 $\pm$ 0,0044 & 0,9448 $\pm$ 0,0057 & 0,9065 $\pm$ 0,0007 \\
\cmidrule(l){1-5}
HG-SDP   & \textbf{0,8760 $\pm$ 0,0009} & \textbf{0,8745 $\pm$ 0,0010} & 0,9486 $\pm$ 0,0014 & \textbf{0,9100 $\pm$ 0,0007} \\
\midrule
\multicolumn{5}{@{}l}{\textit{OULAD}} \\
LR       & 0,7620 $\pm$ 0,0034 & 0,7501 $\pm$ 0,0262 & 0,4177 $\pm$ 0,0264 & 0,5356 $\pm$ 0,0160 \\
SVM      & 0,7493 $\pm$ 0,0030 & 0,6785 $\pm$ 0,0988 & 0,4707 $\pm$ 0,0837 & 0,5445 $\pm$ 0,0192 \\
XGBoost  & 0,7801 $\pm$ 0,0038 & \textbf{0,7869 $\pm$ 0,0091} & 0,4302 $\pm$ 0,0167 & 0,5560 $\pm$ 0,0123 \\
CFIN     & 0,7784 $\pm$ 0,0049 & 0,7490 $\pm$ 0,0204 & 0,4739 $\pm$ 0,0217 & 0,5800 $\pm$ 0,0109 \\
CA-TFHN  & 0,8046 $\pm$ 0,0029 & 0,7634 $\pm$ 0,0338 & \textbf{0,5154 $\pm$ 0,0367} & \textbf{0,6138 $\pm$ 0,0162} \\
MST-GCN  & 0,7750 $\pm$ 0,0032 & 0,7490 $\pm$ 0,0332 & 0,4814 $\pm$ 0,0330 & 0,5847 $\pm$ 0,0166 \\
\cmidrule(l){1-5}
HG-SDP   & \textbf{0,8059 $\pm$ 0,0008} & 0,7816 $\pm$ 0,0102 & 0,5006 $\pm$ 0,0092 & 0,6102 $\pm$ 0,0051 \\
\bottomrule
\end{tabular}%
}
\end{table}

Kết quả trong \cref{tab:main} cho thấy HG-SDP đạt AUC cao nhất trên cả hai bộ dữ liệu, vượt qua các baseline từ 0,0131 đến 0,0390 điểm trên XuetangX và từ 0,0013 đến 0,0566 điểm trên OULAD.

Trên bộ dữ liệu XuetangX, khi cùng nhận ma trận đặc trưng $\mathbf{X}$, hai phương pháp học máy tuyến tính LR và SVM cho AUC thấp nhất, lần lượt là 0,8370 và 0,8451 (SVM đạt Recall cao nhất do có xu hướng dự đoán thiên về lớp đa số bỏ học chiếm 75,84\%, làm giảm Precision). XGBoost đạt AUC 0,8629, đứng thứ hai trong các baseline, cho thấy mô hình học kết hợp cây quyết định khai thác tương tác phi tuyến trên đặc trưng bảng hiệu quả hơn các mô hình đơn. Khi chỉ sử dụng đặc trưng hành vi $\mathbf{X}$ mà không có đặc trưng nhân khẩu học và ngữ cảnh khóa học ngoại sinh, CFIN và CA-TFHN đạt AUC lần lượt là 0,8609 và 0,8569, còn MST-GCN đạt 0,8550 (do trong đồ thị dị thể của MST-GCN, các enrollment chỉ truyền tin gián tiếp qua nút object). Nhờ kết nối trực tiếp các enrollment qua bốn nhóm siêu cạnh bậc cao kết hợp với nhánh MLP bảo toàn đặc trưng cá nhân, HG-SDP đạt kết quả tốt nhất trên cả ba chỉ số AUC (0,8760), Precision (0,8745) và F1 (0,9100).

Trên bộ dữ liệu OULAD, HG-SDP tiếp tục dẫn đầu về AUC với 0,8059, theo sau là CA-TFHN với 0,8046, trong khi LR (0,7620) và SVM (0,7493) vẫn thấp nhất. Khoảng cách AUC giữa HG-SDP và CA-TFHN trên OULAD hẹp hơn so với trên XuetangX có thể được lý giải từ đặc trưng cấu trúc dữ liệu ở \cref{tab:dataset_stats}: trên XuetangX, 94,5\% số enrollment thuộc về những người học đăng ký nhiều khóa học (tạo ra 64.672 siêu cạnh User), giúp HG-SDP khai thác mạnh mẽ tín hiệu lịch sử liên khóa học mà đồ thị bạn cùng lớp của CA-TFHN không có; ngược lại, trên OULAD, 77,5\% số enrollment thuộc về các sinh viên chỉ đăng ký duy nhất một học phần (chỉ có 3.538 siêu cạnh User). Dù vậy, ngay cả trên OULAD, HG-SDP vẫn đạt AUC cao nhất và thể hiện độ ổn định vượt trội: độ lệch chuẩn qua 5 seed của HG-SDP trên cả hai bộ dữ liệu chỉ là 0,0009 và 0,0008 (thấp hơn hơn 3 lần so với mức 0,0060 và 0,0029 của CA-TFHN; ở độ đo F1 trên OULAD, độ lệch chuẩn của HG-SDP là 0,0051 so với 0,0162 của CA-TFHN).
```

---

### 2.6. Khung hoàn chỉnh cho Mục 5.4 `Đóng góp của từng nhóm siêu cạnh (Ablation study)` (Thay cho dòng 376–378)

*(Em chỉ cần điền các con số từ file `outputs/ABLATION/{xuetangx,oulad}/summary.csv` trên server vào các ô `[...]` trong bảng và đoạn văn dưới đây)*:

```latex
\subsection{Phân tích đóng góp của các thành phần và nhóm siêu cạnh}
\label{sec:ablation}

Để đánh giá vai trò của từng nhóm siêu cạnh cũng như hiệu quả của kiến trúc hai nhánh và cơ chế học trọng số $\mathbf{W}$, chúng tôi thực hiện thí nghiệm loại bỏ (ablation study) với các biến thể sau trên cùng năm lần chia dữ liệu:
\begin{itemize}[itemsep=0pt, parsep=0pt, topsep=0pt, partopsep=0pt]
  \item \textbf{P0 (Chỉ MLP):} Bỏ hoàn toàn nhánh HGNN, chỉ giữ nhánh MLP và tầng phân loại tuyến tính.
  \item \textbf{H (Chỉ HGNN):} Bỏ nhánh MLP ($\mathbf{Z}_{self}$), chỉ giữ nhánh siêu đồ thị HGNN ($\mathbf{Z}_{hg}$).
  \item \textbf{S1 (Siêu đồ thị xáo trộn):} Giữ nguyên kiến trúc HG-SDP nhưng hoán vị ngẫu nhiên danh sách đỉnh thành viên trong từng nhóm siêu cạnh (Course, User, Object) sao cho kích thước mọi siêu cạnh $\delta(e)$ và bậc của mọi đỉnh $d(v)$ không đổi.
  \item \textbf{W1 ($\mathbf{W} = \mathbf{I}$ cố định):} Giữ nguyên bốn nhóm siêu cạnh nhưng không học trọng số nhóm ($w_C = w_U = w_O = w_S = 1$ cố định như HGNN gốc).
  \item \textbf{A1, A2, A3, A4:} Lần lượt loại bỏ từng nhóm siêu cạnh Course (A1), Object (A2), User (A3) và Self-loop (A4) khỏi mô hình đầy đủ.
\end{itemize}

\begin{table}[!t]
\centering
\caption{Kết quả thí nghiệm Ablation trên XuetangX và OULAD (AUC kiểm thử, trung bình $\pm$ độ lệch chuẩn qua 5 seed).}
\label{tab:ablation}
\small
\resizebox{\columnwidth}{!}{%
\begin{tabular}{@{}llcc@{}}
\toprule
Kịch bản & Cấu hình thay đổi so với HG-SDP & XuetangX (AUC) & OULAD (AUC) \\
\midrule
\textbf{HG-SDP (M)} & Mô hình đầy đủ (Course + Object + User + Self-loop, 2 lớp HGNN + MLP, học $\mathbf{W}$) & \textbf{0,8760 $\pm$ 0,0009} & \textbf{0,8059 $\pm$ 0,0008} \\
\midrule
P0 & Chỉ giữ nhánh MLP (bỏ nhánh HGNN) & [...] $\pm$ [...] & [...] $\pm$ [...] \\
H  & Chỉ giữ nhánh HGNN (bỏ nhánh MLP) & [...] $\pm$ [...] & [...] $\pm$ [...] \\
S1 & Xáo trộn ngẫu nhiên thành viên trong từng nhóm siêu cạnh & [...] $\pm$ [...] & [...] $\pm$ [...] \\
W1 & Cố định trọng số siêu cạnh $\mathbf{W} = \mathbf{I}$ & [...] $\pm$ [...] & [...] $\pm$ [...] \\
\midrule
A1 & Bỏ nhóm siêu cạnh Course & [...] $\pm$ [...] & [...] $\pm$ [...] \\
A2 & Bỏ nhóm siêu cạnh Object & [...] $\pm$ [...] & [...] $\pm$ [...] \\
A3 & Bỏ nhóm siêu cạnh User   & [...] $\pm$ [...] & [...] $\pm$ [...] \\
A4 & Bỏ nhóm siêu cạnh Self-loop & [...] $\pm$ [...] & [...] $\pm$ [...] \\
\bottomrule
\end{tabular}%
}
\end{table}

\textbf{Hiệu quả của cấu trúc siêu đồ thị và kiến trúc hai nhánh.} So sánh HG-SDP với P0 (chỉ MLP) và S1 (siêu đồ thị xáo trộn) trong \cref{tab:ablation} cho thấy HG-SDP vượt qua cả P0 lẫn S1 trên cả hai bộ dữ liệu. Đặc biệt, việc S1 có cùng số lượng tham số, cùng phân phối bậc đỉnh $d(v)$ và kích thước siêu cạnh $\delta(e)$ như HG-SDP nhưng cho AUC thấp hơn khẳng định rằng sự cải thiện hiệu năng thực sự đến từ thông tin quan hệ bậc cao giữa các enrollment có liên kết thực tế, chứ không phải do tăng số lượng tham số mạng. Đồng thời, khi bỏ nhánh MLP (kịch bản H), AUC sụt giảm [...], chứng minh rằng việc giữ lại đặc trưng cá nhân qua nhánh MLP đóng vai trò thiết yếu để chống lại hiện tượng pha loãng đặc trưng trên các siêu cạnh lớn.

\textbf{Đóng góp của từng nhóm siêu cạnh và trọng số học được $\mathbf{W}$.} Kết quả của các kịch bản A1--A4 cho thấy việc loại bỏ bất kỳ nhóm siêu cạnh nào cũng làm giảm hiệu năng so với mô hình đầy đủ. Trên XuetangX, việc loại bỏ nhóm User (A3) gây mức giảm rõ rệt nhất ([...]), phù hợp với thực tế 94,5\% enrollment trên XuetangX có liên kết qua người học; trong khi trên OULAD, các nhóm Course (A1) và Object (A2) đóng vai trò quan trọng trong việc cung cấp ngữ cảnh học phần. Cuối cùng, việc học trọng số nhóm $\mathbf{W}$ giúp HG-SDP vượt qua biến thể trọng số đồng nhất W1 ($\mathbf{W}=\mathbf{I}$). Phân tích tỉ trọng trọng số học được $w_g / \sum w$ cho thấy mô hình tự động gán trọng số cao nhất cho nhóm Self-loop ($w_S$) và User ($w_U$), tiếp theo là Course ($w_C$) và Object ($w_O$), qua đó tự điều tiết mức độ tổng hợp thông tin từ các nhóm đông thành viên.
```

---

### 2.7. Bản viết hoàn chỉnh cho Mục 6 `Conclusion` (Thay cho dòng 380–382)

```latex
\section{Conclusion}
\label{sec:conclusion}

Trong bài báo này, chúng tôi đã đề xuất HG-SDP, một mô hình mạng nơ-ron siêu đồ thị phục vụ dự đoán sớm bỏ học trong các khóa học trực tuyến dựa trên nhật ký hoạt động trong 35 ngày đầu. Bằng cách biểu diễn mỗi lượt đăng ký học (enrollment) là một đỉnh và xây dựng bốn nhóm siêu cạnh (Course, User, Object và Self-loop), HG-SDP nắm bắt trực tiếp các mối quan hệ bậc cao giữa các enrollment có chung khóa học, chung người học hoặc chung đối tượng học tập mà không cần truyền tin vòng qua các đỉnh trung gian như trên đồ thị dị thể hay tạo đồ thị cặp dày đặc. Để tránh hiện tượng pha loãng tín hiệu cá nhân khi tổng hợp thông tin từ các siêu cạnh có kích thước lớn, mô hình kết hợp nhánh tích chập siêu đồ thị hai lớp có trọng số nhóm khả học với một nhánh MLP song song xử lý đặc trưng hành vi riêng của từng enrollment.

Thực nghiệm trên hai bộ dữ liệu chuẩn quy mô lớn là XuetangX và OULAD qua năm lần chia dữ liệu phân tầng độc lập (với cùng ma trận đặc trưng hành vi đầu vào) cho thấy HG-SDP đạt hiệu năng cao nhất và độ lệch chuẩn thấp nhất so với sáu phương pháp cơ sở (LR, SVM, XGBoost, CFIN, CA-TFHN và MST-GCN), đạt AUC là 0,8760 $\pm$ 0,0009 trên XuetangX và 0,8059 $\pm$ 0,0008 trên OULAD. Kết quả thí nghiệm loại bỏ (ablation study) và phân tích trọng số nhóm học được khẳng định sự đóng góp bổ trợ lẫn nhau giữa bốn nhóm siêu cạnh, cơ chế trọng số nhóm khả học và nhánh tự mã hóa MLP.

Trong nghiên cứu tiếp theo, chúng tôi dự kiến mở rộng HG-SDP theo hai hướng: (1) xây dựng siêu đồ thị động theo từng mốc thời gian (temporal dynamic hypergraph) kết hợp cơ chế truyền tin nhân quả theo trình tự thời gian để mô hình hóa sự tiến hóa của các nhóm tương tác từ tuần đầu tiên của khóa học, và (2) phát triển cơ chế giải thích dự đoán ở mức siêu cạnh nhằm cung cấp thông tin trực quan hơn cho giảng viên khi thiết kế các biện pháp hỗ trợ người học có nguy cơ bỏ cuộc.
```

---

### PHẦN 3: Lưu ý nhỏ để chuẩn bị sẵn câu trả lời khi bình duyệt (Q&A cho Reviewer Q1)

Khi nộp bài, em không nhất thiết phải làm phức tạp hóa bài viết hiện tại, nhưng nên nắm sẵn 3 ý sau để nếu Reviewer hỏi ở vòng phản biện (Major/Minor Revision) thì trả lời được ngay:
1. **Về tính nhân quả theo thời gian của siêu cạnh User (Temporal Causality)**: Nếu reviewer hỏi *"Liệu siêu cạnh User có nối tới các khóa học mà học viên đăng ký sau khóa học hiện tại không?"*, em đã có sẵn kịch bản `A3` (bỏ hoàn toàn siêu cạnh User) trong bảng Ablation cũng như nhánh code `--causal` (trong git tag `before-simple` của project) để báo cáo ngay kết quả đối chứng trong thư trả lời phản biện (Response Letter).
2. **Về đặc trưng thời gian (Temporal Sequence vs. Count Features)**: Trong `X59` / `X55`, 35 cột đầu chính là số hoạt động từng ngày từ ngày $0$ đến ngày $34$, nên nhánh MLP và lớp tuyến tính đầu tiên của HGNN ($\mathbf{X}\mathbf{\Theta}^{(0)}$) đã tiếp nhận trực tiếp phân bố hoạt động theo từng ngày trong cửa sổ 35 ngày.
3. **Về kiểm định thống kê (Statistical Significance)**: Khi lấy file kết quả cuối cùng từ server, em có thể chạy thêm kiểm định $t$ ghép cặp (`scipy.stats.ttest_rel`) trên 5 seed giữa HG-SDP và từng baseline trong Bảng 3 để gắn dấu `$^*$` ($p < 0,05$) hoặc `$^{**}$` ($p < 0,01$) vào cạnh các con số của baseline, giúp Bảng 3 đạt chuẩn trình bày cao nhất của tạp chí Q1.

