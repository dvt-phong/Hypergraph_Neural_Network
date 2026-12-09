# WHATsNet (Choe và cs., KDD 2023) và HG-SDP (M5_base)

Choe, M., Kim, S., Yoo, J., Shin, K. *Classification of Edge-dependent Labels of Nodes in Hypergraphs.* KDD '23. DOI 10.1145/3580305.3599274, arXiv 2306.03032. Mã nguồn: github.com/young917/EdgeDependentNodeLabel.

Nguồn đọc: bản HTML v1 trên arXiv. Chưa đọc phần phụ lục và danh mục tài liệu (bản HTML bị cắt). Bài không ghi rõ hàm mất mát. Các số liệu dưới đây lấy từ Bảng 2, 3, 6 của bản HTML; nên đối chiếu lại với bản PDF trước khi trích dẫn.

## 1. Tóm tắt theo 6 mục

| Mục | WHATsNet |
|---|---|
| Bài toán | Nhãn gắn với từng cặp (đỉnh v, siêu cạnh e), gọi là *edge-dependent node label*: cùng một đỉnh có thể có nhãn khác nhau ở các siêu cạnh khác nhau. Cho siêu đồ thị và nhãn của một phần siêu cạnh, dự đoán nhãn mọi cặp (v, e) của các siêu cạnh còn lại. 3 lớp. |
| Động cơ | Các mạng nơ-ron siêu đồ thị có sẵn chỉ cho mỗi đỉnh một biểu diễn chung, trong khi vai trò của đỉnh thay đổi theo siêu cạnh (tác giả đầu/cuối, người gửi/nhận, người hỏi/trả lời). |
| Phương pháp | Mỗi lớp truyền tin hai bước, từ đỉnh sang siêu cạnh rồi từ siêu cạnh sang đỉnh. Mỗi bước dùng **WithinATT** (attention trong một siêu cạnh, theo kiểu Set Transformer với m = 4 điểm cảm sinh) và **WithinOrderPE** (thứ hạng của đỉnh trong siêu cạnh theo 4 độ đo trung tâm: degree, coreness, eigenvector, PageRank, chia cho \|e\|). Bộ phân loại là ψ([X_v ‖ H_e]), với ψ là một lớp tuyến tính và softmax. |
| Dữ liệu | Coauth-DBLP, Coauth-AMiner (tác giả đầu/cuối/khác), Email-Enron, Email-Eu (gửi/nhận/CC), Stack-Biology, Stack-Physics (người hỏi/người trả lời được chọn/người trả lời khác). Không có đặc trưng ngoài: đặc trưng đỉnh là embedding sinh từ random walk bậc 2. Chia ngẫu nhiên **theo siêu cạnh** thành 60/20/20. |
| Kết quả | Micro-F1 cao nhất trên 5/6 bộ dữ liệu và hòa trên Email-Eu. Mức tăng so với baseline mạnh nhất (HST) từ +0,015 đến +0,048. Baseline: HNHN, HGNN, HCHA, HAT, UniGCNII, HNN, HST, AllSetTransformer, cùng hai baseline ngẫu nhiên. Trong ablation, bỏ WithinATT làm giảm nhiều nhất (DBLP 0,605 → 0,581), còn bỏ WithinOrderPE thì tác động không đều (Enron gần như không đổi). Bài còn có ba ứng dụng: tổng hợp xếp hạng, phân cụm, dự đoán trả hàng. |
| Hạn chế | Bài không có mục hạn chế. Từ phần nội dung có thể thấy: (1) chỉ dùng đặc trưng theo đỉnh, không có đặc trưng theo cặp; (2) không xét thời gian; (3) WithinOrderPE chỉ có ích khi nhãn tương quan với thứ hạng trung tâm (yếu trên Enron); (4) bài không nói thiết lập là transductive hay inductive, nhưng toàn bộ siêu đồ thị kể cả siêu cạnh test đều được đưa vào. |

## 2. So sánh với HG-SDP

| | WHATsNet | HG-SDP (M5_base) |
|---|---|---|
| Đỉnh / siêu cạnh | tác giả, người dùng / bài báo, email, bài đăng | người học / khóa học |
| Đơn vị có nhãn | cặp (v, e) | cặp (v, e) = một lượt đăng ký |
| Nhãn | 3 lớp, vai trò trong siêu cạnh | 2 lớp, bỏ học hay không |
| Đặc trưng đầu vào | theo **đỉnh** (embedding cấu trúc), không có đặc trưng theo cặp | theo **cặp**: x_{v,e} là hoạt động 35 ngày của người học v trong khóa e |
| Nguồn phụ thuộc vào siêu cạnh | do mô hình tạo ra (attention, thứ hạng trong siêu cạnh) | có sẵn trong dữ liệu (x_{v,e}) |
| Đỉnh → siêu cạnh | WithinATT + MAB | trung bình: q_e = mean_{u∈e} h[u,e] |
| Siêu cạnh → đỉnh | WithinATT trên mọi siêu cạnh của v | trung bình trên các khóa khác: p[v,−e], bỏ chính e |
| Bộ phân loại | ψ([X_v ‖ H_e]), một lớp | MLP trên [h[v,e] ‖ q_e ‖ p[v,−e]] |
| Số lớp | L (1–2), hai khối attention | 1, mã hóa tuyến tính |
| Thời gian | không xét | có bản causal (chỉ dùng khóa mở trước hoặc cùng lúc) |
| Cách chia | theo siêu cạnh | theo lượt đăng ký (bản chính), theo người học (độ vững) |
| Độ đo | Micro/Macro-F1, JSD | AUC, AUPR, F1, within-course AUC |

## 3. Hệ quả cho cách viết đóng góp

1. **Không được gọi bài toán là mới.** Dự đoán bỏ học theo cặp (người học, khóa) chính là bài toán *edge-dependent node label classification* của WHATsNet, chỉ khác ở chỗ nhãn có 2 lớp. Phần Introduction và Related Work cần trích WHATsNet và đặt HG-SDP vào khung này. Nếu reviewer biết bài này mà ta không trích, đó là lỗi nặng.
2. **Điểm khác thật sự, có thể viết thành đóng góp:**
   - *Đặc trưng theo cặp.* Ở WHATsNet, mô hình phải tự tạo ra sự phụ thuộc vào siêu cạnh. Ở bài toán bỏ học, mỗi cặp đã có sẵn đặc trưng hành vi riêng. M5_base dùng trực tiếp đặc trưng này: h[v,e] = x[v,e]·W0 là biểu diễn của cặp, không phải của đỉnh.
   - *Ngữ cảnh bỏ chính e* (p[v,−e]). WHATsNet tổng hợp mọi siêu cạnh của v. M5_base loại siêu cạnh đang dự đoán ra khỏi ngữ cảnh người học.
   - *Thời gian và rò rỉ.* WHATsNet không xét thứ tự thời gian giữa các siêu cạnh. HG-SDP có bản causal, và số liệu cho thấy phần tăng nhờ ngữ cảnh người học đến từ các khóa mở sau. Đây vừa là hạn chế cần nói rõ, vừa là một quan sát có giá trị cho mảng EDM.
   - *Mô hình đơn giản hơn mà đủ tốt.* Trên dữ liệu của ta, attention (M5) không giúp gì, trong khi ở WHATsNet attention là thành phần quan trọng nhất. Lời giải thích hợp lý: nhãn bỏ học phụ thuộc chủ yếu vào hành vi của chính cặp đó, không phụ thuộc vào vị trí tương đối của người học trong khóa. Kết quả XGBoost-C4 và phép xáo trộn sẽ cho biết lập luận này có đứng vững không.
3. **Câu hỏi reviewer có thể đặt ra từ WHATsNet:**
   - *Chia theo siêu cạnh*, tức chia theo khóa: dự đoán cho một khóa chưa thấy. Đây là kịch bản thứ ba, khác chia theo lượt và theo người học. Chưa làm; ghi vào phần hạn chế, hoặc chạy nếu reviewer yêu cầu.
   - *WHATsNet làm baseline.* Mã có sẵn, nhưng mô hình nhận đặc trưng theo đỉnh. Muốn so công bằng phải sửa đầu vào thành đặc trưng theo cặp (ví dụ cộng x_{v,e} vào V_{e,⊞}). Thầy đã xếp việc này vào ưu tiên 2 nếu nhắm tạp chí học máy, và chỉ làm khi reviewer yêu cầu nếu nhắm tạp chí EDM.
   - *Thứ hạng trong siêu cạnh* (WithinOrderPE) tương ứng với hướng "hành vi tương đối" M8–M10 mà thầy đã gác lại. Bài có thể viết: thử ACM cho kết quả không đổi, khớp với nhận xét của WHATsNet rằng PE chỉ có ích khi nhãn tương quan với thứ hạng.

## 4. Câu gợi ý cho Related Work (nháp, cần sửa văn)

> Choe et al. (2023) formalised the classification of edge-dependent node labels, where a node may carry a different label in each hyperedge it belongs to, and proposed WHATsNet, which builds within-hyperedge attention and order-based positional encodings on node features. Dropout prediction in MOOCs is an instance of this problem: the label of a learner depends on the course. Unlike the benchmarks of Choe et al., every learner–course pair in our setting already carries its own behavioural features, and the hyperedges have a time order, which lets a hyperedge that starts later leak information into an earlier one.
