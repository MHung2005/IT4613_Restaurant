# BÁO CÁO ĐỒ ÁN MÔN HỆ GỢI Ý (IT4613)

## Hệ gợi ý nhà hàng trên Yelp Open Dataset — website “Ăn gì ở Philly”

*Nhóm: (điền họ tên, MSSV, email các thành viên) · Giảng viên: (điền) · Học kỳ 2026.1 · SOICT – HUST*

---

## 1. Giới thiệu và mô tả bài toán

### 1.1. Bài toán thực tế

Một người ở thành phố lớn có hàng nghìn nhà hàng để chọn, nhưng thường chỉ xem vài chục kết quả xếp theo điểm
trung bình hoặc quảng cáo. Danh sách đó không phản ánh khẩu vị riêng, vị trí hiện tại, ngân sách hay thời điểm ăn.

**Bài toán:** với một người dùng và ngữ cảnh (vị trí, thời điểm, ràng buộc), xếp hạng và trả về Top-K nhà hàng
mà người đó có khả năng ghé và đánh giá cao nhất; giải thích vì sao gợi ý; hỗ trợ người dùng chưa có lịch sử.

### 1.2. Kịch bản ứng dụng

| Kịch bản | Đầu vào | Kỹ thuật chính |
|---|---|---|
| Người dùng quen mở trang chủ | lịch sử đánh giá, vị trí, giờ | hybrid switching (CF + content + vị trí), đa dạng hoá, lọc ngữ cảnh |
| Người dùng mới | sở thích chọn khi đăng ký, vài quán chấm điểm | knowledge-based + content + ALS fold-in |
| Đang xem một quán | quán hiện tại | content-based (“tương tự”), item-kNN (“người thích quán này cũng thích”) |
| Vừa xem liên tiếp vài quán | chuỗi click trong phiên | session-kNN |
| Có yêu cầu cụ thể | ràng buộc (bán kính, giá, đang mở, tiện ích…) | knowledge-based: lọc, nới lỏng, MAUT, critiquing |

### 1.3. Đầu vào / đầu ra của hệ thống

- **Đầu vào:** định danh người dùng (hoặc lịch sử tương tác trong web), vị trí (chọn trên bản đồ), thời điểm,
  ràng buộc tuỳ chọn, chuỗi quán vừa xem trong phiên, câu truy vấn tự do.
- **Đầu ra:** các danh sách Top-K nhà hàng; mỗi mục có tên, loại món, sao, mức giá, khoảng cách, trạng thái mở cửa
  và **lý do gợi ý**; vị trí trên bản đồ; với tìm kiếm có thêm gợi ý nới lỏng ràng buộc.

## 2. Dữ liệu

### 2.1. Phân tích dữ liệu thực (Pha 0)

Toàn bộ số liệu dưới đây được tính trực tiếp từ dữ liệu thô bằng `scripts/eda.py` (chi tiết: `docs/eda/EDA_REPORT.md`).

- 5 file JSON: 150.346 doanh nghiệp, 6.990.280 review, 1.987.897 user, 908.915 tip, 13,4 triệu lượt check-in;
  thời gian 2005-02 → 2022-01-19. Không có bộ ảnh (gói tải riêng).
- 52.268 doanh nghiệp có category `Restaurants`. Vùng đô thị được xác định bằng toạ độ (gom các ô lưới 0,5° dày
  đặc), vì trường `state` bị nhiễu. **Philadelphia** lớn nhất: 16.944 nhà hàng, 1,32 triệu review, k-core (5,10)
  còn 751 nghìn tương tác (gấp 1,8 lần vùng thứ hai) → chọn Philadelphia.
- Rất thưa: mật độ ma trận 0,020%; **57,6% user chỉ có 1 review**; sao lệch dương (66% ≥ 4★).
- `attributes` là chuỗi nhiều kiểu (`True`, `u'free'`, `'none'`, dict Python dạng chuỗi) → viết parser riêng;
  giá trị thiếu nghĩa là *không rõ*, không phải *False*.
- **Timestamp là UTC**: check-in đạt đỉnh lúc 17h và 23h (= 12h và 18h giờ Philadelphia).
- 25% cặp review liên tiếp của một user cách nhau dưới 15 phút → user viết review hàng loạt; “phiên” trên Yelp
  không phản ánh thứ tự ghé quán.
- Các trường ảnh chụp cuối kỳ (`business.stars`, `review_count`, `user.average_stars`…) rò rỉ thông tin tương lai
  → không dùng làm đặc trưng, tính lại từ phần huấn luyện.
- Từ 2020 lượng review giảm khoảng 45% do COVID → tập test chính đặt trước COVID, giai đoạn COVID dùng làm thí nghiệm riêng.

Các quyết định chốt từ phân tích trên được ghi trong `docs/DATA_DECISIONS.md` (D1–D11).

### 2.2. Dữ liệu sau xử lý

| Bảng | Một dòng | Kích thước |
|---|---|---|
| restaurants | một nhà hàng, thuộc tính và giờ mở đã parse | 16.944 |
| reviews / interactions | một review / một cặp (user, quán) giữ review mới nhất | 1.320.592 / 1.271.694 |
| reviews_text, tips | văn bản cho content-based | 1,32 triệu / 172 nghìn |
| checkin_hist | quán × thứ × giờ (giờ địa phương) | 2,17 triệu check-in |

## 3. Phương pháp

### 3.1. Giao thức đánh giá

- **Chia theo thời gian toàn cục:** train < 2019-01-01 · validation 01–06/2019 · test 07–12/2019. Tinh chỉnh trên
  validation với model học trên train; kết quả cuối với model học lại trên train + validation.
- **Không gian item:** quán có ≥ 10 người đánh giá trong giai đoạn huấn luyện (khoảng 12 nghìn quán). **Giữ mọi user**
  (kể cả user chỉ có 1 tương tác) để đo đúng bài toán khởi đầu lạnh.
- **Relevant** = review ≥ 4★ trong giai đoạn test với quán user chưa đánh giá trước đó.
- **Xếp hạng toàn bộ catalog** (không lấy mẫu negative, vì metric lấy mẫu có thể đảo thứ hạng mô hình — Krichene & Rendle, 2020).
- Metric: Recall@K, Precision@K, HR@K, NDCG@K, MAP@K (K = 10, 20); RMSE/MAE cho dự đoán sao; coverage,
  novelty, ILD (đa dạng theo loại món), ARP (độ phổ biến trung bình). Phân tích riêng user lạnh (≤ 4 tương tác)
  và user quen; kiểm định Wilcoxon trên NDCG@10 từng user.

### 3.2. Baseline

Popularity; Bayesian rating `(C·m + Σr)/(C + n)`; **GeoPop** = log(1 + độ phổ biến) − khoảng cách/σ, vị trí user
lấy là tâm các quán trong lịch sử (offline) hoặc vị trí chọn trên bản đồ (online).

### 3.3. Lọc cộng tác cơ bản

- **Item-kNN:** cosine trên phản hồi ẩn hoặc adjusted cosine (trừ trung bình user), shrinkage
  `sim·n_co/(n_co + λ)`, giữ k láng giềng; điểm `s(u,i) = Σ_j sim(i,j)·x_uj`.
- **User-kNN:** cosine giữa user có shrinkage, top-k láng giềng bỏ phiếu.

### 3.4. Lọc cộng tác nâng cao

- **Funk SVD (biased MF)** và **SVD++** tự cài đặt bằng SGD (numba), tối ưu sai số bình phương trên sao.
- **ALS phản hồi ẩn** (Hu, Koren & Volinsky, 2008), độ tin cậy `c = 1 + α·w`; **BPR** (Rendle và cs., 2009) tối ưu
  xếp hạng theo cặp (thư viện `implicit`).
- **EASE** (Steck, 2019): mô hình tuyến tính item-item có nghiệm đóng `B = I − P·diag(1/diag(P))`, `P = (XᵀX + λI)⁻¹`.
- **Fold-in** người dùng mới (tự cài đặt): `x_u = (VᵀV + V_Iᵀ(C_I − I)V_I + λI)⁻¹ V_Iᵀ c_I`. Nhờ đó web cá nhân hoá
  ngay sau vài lượt thích mà không cần huấn luyện lại.

### 3.5. Gợi ý dựa trên nội dung

Biểu diễn mỗi quán bằng 4 khối đặc trưng, xây cho **toàn bộ** 16.944 quán (bao gồm quán ít review):
TF-IDF loại món; one-hot thuộc tính (giá, đồ uống, độ ồn, không khí, bữa ăn…); TF-IDF 1–2-gram trên 30 review +
tip gần nhất **trước mốc huấn luyện**; embedding câu `all-MiniLM-L6-v2` (ONNX) của 3 review gần nhất.
Hồ sơ người dùng = Σ (sao − 2,5)·vector quán (quán bị chê đẩy hồ sơ ra xa); điểm = tổng có trọng số cosine theo từng khối.
Cùng không gian embedding được dùng cho **tìm kiếm ngữ nghĩa** (“cozy ramen late night”).

### 3.6. Gợi ý dựa trên tri thức

- Truy vấn là tập ràng buộc; ràng buộc **bắt buộc** dùng để lọc (giá trị *không rõ* bị loại), ràng buộc **ưu tiên**
  chỉ cộng utility (*không rõ* = nửa điểm).
- Khi quá ít kết quả: liệt kê các **tập ràng buộc tối thiểu** cần bỏ (tìm chẩn đoán tối thiểu bằng duyệt tập con theo
  kích thước, loại tập chứa chẩn đoán đã tìm), cộng với nới lỏng số (bán kính ×1,5…5, giá cao hơn, sao thấp hơn).
- Xếp hạng **MAUT**: tổng có trọng số của khoảng cách, điểm, độ phổ biến, độ hợp giá và tỉ lệ ràng buộc ưu tiên thoả;
  người dùng chỉnh trọng số trên giao diện.
- **Critiquing:** “rẻ hơn / gần hơn / điểm cao hơn / nổi tiếng hơn / loại món khác” so với quán đang xem; kết quả xếp theo
  utility + độ tương tự nội dung với quán tham chiếu.

### 3.7. Gợi ý dựa trên phiên

Phiên offline = chuỗi review cách nhau ≤ 1 ngày (điểm gãy của phân bố khoảng cách). Các mô hình: S-Pop, Markov bậc 1,
**SKNN** (Jannach & Ludewig, 2017), **V-SKNN** (trọng số tăng dần theo vị trí), và Item-kNN trên tiền tố phiên.
Online: phiên là chuỗi trang chi tiết đã xem, cắt khi không hoạt động quá 30 phút; V-SKNN sinh hàng “Tiếp tục khám phá”.

### 3.8. Kết hợp (hybrid)

- **Weighted:** tổng có trọng số các điểm đã chuẩn hoá z-score theo từng user; trọng số tìm bằng coordinate ascent trên validation.
- **Switching:** hai bộ trọng số riêng cho user lạnh (≤ 4 tương tác) và user quen.
- **Feature combination / meta-level (LambdaMART):** mỗi nguồn (ALS, EASE, Item-kNN, User-kNN, Content, GeoPop)
  đề xuất 100 ứng viên; LightGBM LambdaMART xếp hạng lại hợp các ứng viên bằng: z-score và thứ hạng của từng nguồn,
  độ phổ biến, điểm Bayes, tỉ lệ được thích, giá, số loại món (tính từ train), số tương tác và sao trung bình của user,
  **khoảng cách**, độ lệch giá so với thói quen. Ranker học trên nhãn validation với nguồn học trên train (không rò rỉ);
  khi test, nguồn được học lại trên train + validation và ranker được giữ nguyên.
- **Đa dạng hoá MMR** và **giải thích**: lý do lấy từ láng giềng item-kNN trong lịch sử (“Vì bạn thích X”), độ tương tự
  embedding (“Phong cách giống X”), thứ hạng ALS (“Người có khẩu vị giống bạn…”), khoảng cách và điểm.

## 4. Kết quả thực nghiệm

Toàn bộ bảng và biểu đồ sinh lại được bằng `python -m recsys.experiments.run` và
`python -m recsys.experiments.report` (chi tiết đầy đủ: `docs/RESULTS.md`). Tập test: 11.774 user có ít nhất một quán
được thích trong 07–12/2019 (6.271 user lạnh), 23.246 cặp relevant, xếp hạng trên 12.216 quán.

### 4.1. So sánh tổng thể (E1, E5)

| Mô hình | NDCG@10 | Recall@20 | HR@10 | NDCG@10 lạnh | NDCG@10 quen | Coverage@10 | Novelty |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Hybrid Switching** | **0,0257** | 0,0739 | 0,0794 | 0,0227 | **0,0291** | 0,410 | 9,77 |
| Hybrid Weighted | 0,0256 | **0,0749** | **0,0798** | 0,0226 | 0,0291 | 0,419 | 9,78 |
| ALS (implicit MF) | 0,0251 | 0,0731 | 0,0762 | 0,0232 | 0,0272 | 0,347 | 10,09 |
| Hybrid LambdaMART | 0,0247 | 0,0731 | 0,0773 | **0,0239** | 0,0257 | 0,476 | 10,11 |
| EASE | 0,0241 | 0,0649 | 0,0740 | 0,0217 | 0,0268 | 0,509 | 9,68 |
| User-kNN | 0,0216 | 0,0582 | 0,0645 | 0,0199 | 0,0235 | 0,605 | 9,60 |
| Item-kNN | 0,0211 | 0,0564 | 0,0681 | 0,0184 | 0,0242 | 0,675 | 10,06 |
| GeoPop | 0,0185 | 0,0523 | 0,0566 | 0,0207 | 0,0159 | 0,104 | 8,34 |
| BPR | 0,0126 | 0,0432 | 0,0424 | 0,0109 | 0,0147 | 0,826 | 12,15 |
| Popularity | 0,0097 | 0,0270 | 0,0350 | 0,0101 | 0,0092 | 0,003 | 6,75 |
| Content-based | 0,0074 | 0,0186 | 0,0216 | 0,0073 | 0,0074 | 0,696 | 11,82 |
| Bayesian rating | 0,0072 | 0,0215 | 0,0228 | 0,0078 | 0,0065 | 0,002 | 8,61 |
| FunkSVD (RMSE 1,215) | 0,0011 | 0,0058 | 0,0045 | 0,0010 | 0,0012 | 0,003 | 12,73 |
| SVD++ (RMSE 1,221) | 0,0011 | 0,0045 | 0,0041 | 0,0009 | 0,0013 | 0,005 | 12,28 |

![NDCG@10 trên tập test](figures/e1_ndcg10.png)

- Hybrid switching tốt nhất về NDCG@10, nhưng chỉ hơn ALS 2,4%. **Kiểm định Wilcoxon không thấy khác biệt có ý nghĩa
  với ALS (p = 0,28)**, trong khi khác biệt với EASE (p < 0,001) và các mô hình còn lại (p < 10⁻⁹) đều có ý nghĩa.
- Phản hồi ẩn thắng rõ: ALS/EASE gấp khoảng 2,5 lần Popularity và hơn GeoPop 30–36%.
- **Vị trí là tín hiệu mạnh:** chỉ riêng GeoPop đã gấp đôi Popularity, và với user lạnh thì GeoPop (0,0207)
  gần bằng các mô hình CF.
- Switching tăng mạnh nhất ở **user quen** (0,0291 so với 0,0272 của ALS); LambdaMART tốt nhất cho **user lạnh**.

![NDCG@10 theo nhóm người dùng](figures/e5_cold_warm.png)

### 4.2. Lọc cộng tác lân cận (E2)

Item-kNN tốt nhất với k = 200, shrinkage 10 (NDCG@10 validation 0,0222). Shrinkage giúp ổn định: bỏ shrinkage
làm giảm 9–12%. Adjusted cosine trên sao kém hơn hẳn cosine trên phản hồi ẩn (0,0113 so với 0,0222): việc *ghé quán*
mang nhiều tín hiệu hơn *số sao cho quán*. User-kNN tăng đều theo k (50 → 300: 0,0147 → 0,0236).
EASE tốt nhất với λ = 200 nhưng mất khoảng 90 giây vì phải nghịch đảo ma trận 11,7k × 11,7k.

### 4.3. Tối ưu RMSE và tối ưu xếp hạng (E3)

| Mô hình (validation) | RMSE | NDCG@10 |
|---|---:|---:|
| Chỉ bias (μ + b_u + b_i) | 1,2196 | 0,0009 |
| FunkSVD, 64 nhân tố, λ = 0,1 | 1,2192 | 0,0010 |
| SVD++, 64 nhân tố, λ = 0,1 | 1,2241 | 0,0009 |
| ALS (phản hồi ẩn) | — | 0,0269 |

Hai kết luận: (1) khi chia theo thời gian, nhân tố tiềm ẩn **gần như không cải thiện RMSE** so với mô hình chỉ có bias,
do dữ liệu quá thưa và sở thích trôi theo thời gian; (2) xếp hạng theo sao dự đoán gần như vô dụng cho Top-K (thấp hơn
cả Popularity). Lý do: mô hình dự đoán sao *nếu* user đến quán, nhưng không mô hình hoá việc user *có đến hay không*,
nên ưu tiên các quán ít người biết có điểm cao. Đây là minh hoạ rõ cho việc lệch giữa mục tiêu RMSE và mục tiêu Top-K.

### 4.4. Đặc trưng nội dung (E4) và tip (D2)

| Khối đặc trưng (validation) | NDCG@10 | Coverage@10 |
|---|---:|---:|
| Loại món | 0,0022 | 0,93 |
| Thuộc tính | 0,0021 | 0,83 |
| **TF-IDF review** | **0,0079** | 0,72 |
| Embedding MiniLM | 0,0015 | 0,73 |
| Tất cả | 0,0038 | 0,82 |

Văn bản review là đặc trưng mạnh nhất, vì chứa tên món và đặc điểm cụ thể. Embedding câu yếu do chỉ dùng một đoạn
700 ký tự mỗi quán (giới hạn CPU) và mã hoá cảm xúc nhiều hơn món ăn. Ghép các khối với trọng số bằng nhau *kém hơn*
dùng riêng TF-IDF. Content-based đứng một mình yếu hơn CF nhiều, nhưng có coverage và novelty cao, và trong hybrid
switching được gán trọng số cao (2,0 cho user quen) vì bổ sung thông tin mà CF thiếu.
Thêm **tip** làm tín hiệu ẩn cho ALS tăng NDCG@10 validation từ 0,0269 lên 0,0293 (+9%).

### 4.5. Gợi ý theo phiên (E6)

| Ngưỡng phiên 1 ngày (test) | HR@20 | MRR@20 |
|---|---:|---:|
| S-Pop | 0,074 | 0,021 |
| Markov bậc 1 | 0,106 | **0,040** |
| SKNN | 0,109 | 0,037 |
| V-SKNN | 0,109 | 0,038 |
| **Item-kNN trên tiền tố** | **0,125** | 0,039 |
| Markov — thứ tự test bị xáo trộn | 0,099 | 0,038 |
| V-SKNN — thứ tự test bị xáo trộn | 0,107 | 0,036 |

Các mô hình phiên hơn S-Pop khoảng 45%. Khi xáo trộn thứ tự quán trong phiên, V-SKNN giảm dưới 2% và Markov giảm 7%:
**thứ tự trong phiên Yelp mang rất ít tín hiệu**, đúng như phân tích D6 (review viết hàng loạt). Item-kNN học trên toàn
bộ lịch sử thắng SKNN vì phiên Yelp quá ngắn (trung bình 2,8 quán). Ngưỡng 6 giờ hay 1 ngày cho kết quả tương đương,
ngưỡng 7 ngày làm giảm HR.

### 4.6. Hybrid (E7)

Trọng số tối ưu (validation): weighted = ALS 2, EASE 1, User-kNN 1, Content 1, Pop 0,5; switching dùng **GeoPop 0,5
cho user lạnh** và **Content 2, GeoPop 1 cho user quen**. Item-kNN nhận trọng số 0 vì thông tin của nó đã được EASE bao trùm.

LambdaMART kém hơn hybrid tuyến tính trên tập test, dù đặc trưng quan trọng nhất của nó rất hợp lý (điểm Bayes của quán,
z-score ALS, **khoảng cách**, độ phổ biến, z-score Content). Ablation cho thấy nguyên nhân: **bỏ đặc trưng GeoPop lại làm
NDCG tăng** (0,0247 → 0,0257). Ranker học quá khớp mối quan hệ vị trí của giai đoạn validation (3.747 user có positive)
và không tổng quát sang giai đoạn test. Bỏ ALS làm giảm nhiều nhất (−5,3%), bỏ Content giảm 4,5%.
Vì vậy website dùng **hybrid switching**: tốt nhất, đơn giản, ổn định; LambdaMART vẫn có mặt trong trang Lab.

### 4.7. Độ chính xác và độ đa dạng (E8)

| MMR λ | NDCG@10 | ILD (loại món) | Coverage |
|---|---:|---:|---:|
| 1,0 (không đa dạng hoá) | 0,0257 | 0,885 | 0,410 |
| 0,75 | 0,0257 | 0,891 | 0,412 |
| 0,5 | 0,0252 | 0,900 | 0,416 |
| 0,25 | 0,0212 | 0,922 | 0,409 |

λ = 0,75 tăng đa dạng mà không mất độ chính xác; website dùng λ = 0,8. Popularity có ARP cao gấp khoảng 5 lần hybrid,
cho thấy cá nhân hoá giảm thiên lệch về quán nổi tiếng. BPR có coverage và novelty cao nhất nhưng độ chính xác thấp.

![Đánh đổi MMR](figures/e8_mmr.png)

### 4.8. Dịch chuyển phân phối: COVID (E10)

Huấn luyện trước 2020-03, test 03/2020–01/2022: thứ tự các mô hình **giữ nguyên** (Switching 0,0306 > ALS 0,0295 >
EASE 0,0283 > User-kNN 0,0257 > Item-kNN 0,0243 > GeoPop 0,0230 > Pop 0,0101). NDCG tuyệt đối cao hơn vì giai đoạn
test dài gấp 4 lần (nhiều positive hơn mỗi user), nên chỉ so sánh tương đối giữa các mô hình. Kết luận về cách chọn
mô hình vẫn đúng khi hành vi thay đổi.

## 5. Hệ thống thử nghiệm

### 5.1. Kiến trúc

```
OFFLINE  recsys/                                         ONLINE  backend/ + frontend/
Yelp JSON ─ DuckDB ─ ETL ─ Parquet ─ thực nghiệm ─ tham số tốt nhất + ranker
                                  └─ serving.build ─ artifacts/serving ─► FastAPI (RecService trong bộ nhớ)
                                                                            │   ▲
                                React (Vite, Tailwind, Leaflet) ◄── REST ──┘   │ phản hồi, click (SQLite/PostgreSQL)
```

- **Thư viện `recsys`** dùng chung cho thực nghiệm và web: mọi mô hình có cùng giao diện `fit / score / score_history`.
  `score_history` cho phép chấm điểm một lịch sử bất kỳ (fold-in), nên người dùng web mới được cá nhân hoá mà không
  cần huấn luyện lại.
- **Backend FastAPI**: xác thực JWT (bcrypt), SQLAlchemy (SQLite mặc định, PostgreSQL trong Docker), lưu ba loại
  dữ liệu: tài khoản và sở thích; phản hồi tường minh (chấm sao, thích, lưu, không quan tâm); sự kiện click theo phiên.
  Mô hình được nạp một lần khi khởi động; mỗi yêu cầu trang chủ tính 5 danh sách gợi ý.
- **Mô hình phục vụ web** học trên dữ liệu trước 2019-07-01 với siêu tham số đã chọn trên validation. Nhờ vậy trang
  Lab có thể đối chiếu gợi ý với hành vi thật của user trong 6 tháng sau đó.
- **Frontend React + TypeScript**: bản đồ OpenStreetMap; vị trí và thời điểm chỉnh trực tiếp trong câu đầu trang.

### 5.2. Chức năng chính và cách sử dụng

| Trang | Chức năng | Kỹ thuật |
|---|---|---|
| Trang chủ | “Dành cho bạn” (có lý do gợi ý, đa dạng hoá MMR), “Tiếp tục khám phá” theo phiên, “Gần bạn và đang mở”, “Vì bạn thích X”, “Đang được quan tâm gần bạn”; nút Thích / Lưu / Không quan tâm cập nhật danh sách ngay | hybrid switching + MMR, V-SKNN, KB + utility, item-kNN + content, popularity theo thời gian |
| Đăng ký / Onboarding | chọn loại món, ngân sách, tiện ích; chấm 18 quán được chọn đa dạng | knowledge-based, MMR trên embedding, ALS fold-in |
| Tìm theo yêu cầu | truy vấn tự do (ngữ nghĩa), ràng buộc bắt buộc/ưu tiên, trọng số utility, gợi ý nới lỏng, critiquing | knowledge-based, embedding + TF-IDF |
| Chi tiết nhà hàng | thông tin, giờ mở, tiện ích, trích review; “Người thích quán này cũng thích”; “Nhà hàng tương tự”; chấm sao | item-kNN, content-based |
| Hồ sơ | lịch sử phản hồi trên web và lịch sử Yelp | — |
| Lab đánh giá | chọn user Yelp mẫu (lạnh / quen / rất tích cực), so sánh 8 thuật toán, tô màu quán user thực sự đến sau mốc; đăng nhập với tư cách user đó; biểu đồ kết quả offline | mọi mô hình |

## 6. Phương pháp, gói phần mềm và tài nguyên của bên thứ ba

- **Dữ liệu:** Yelp Open Dataset (Dataset User Agreement, chỉ dùng cho học thuật).
- **Mô hình pretrained:** `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0), chạy bằng ONNX qua `fastembed`.
- **Thư viện dùng nguyên trạng:** `implicit` (ALS, BPR), `lightgbm` (LambdaMART), `scikit-learn` (TF-IDF),
  DuckDB / pandas / PyArrow / NumPy / SciPy / numba; FastAPI, SQLAlchemy, PyJWT, bcrypt; React, Vite, Tailwind CSS,
  Leaflet; bản đồ OpenStreetMap; font Be Vietnam Pro.
- **Tự cài đặt:** Item-kNN, User-kNN, EASE, FunkSVD, SVD++, fold-in cho ALS/MF, content-based đa khối, toàn bộ engine
  knowledge-based, SKNN/V-SKNN/Markov, weighted/switching hybrid, pipeline đặc trưng và ứng viên cho LambdaMART,
  MMR, sinh lý do gợi ý, metric và giao thức đánh giá, toàn bộ backend và frontend.
- Bảng đầy đủ kèm giấy phép: README mục 4. Không dùng lại mã nguồn đồ án nào khác.

## 7. Khó khăn và cách giải quyết

| Khó khăn | Cách giải quyết |
|---|---|
| Dữ liệu 9,3 GB JSON, máy 16 GB RAM | DuckDB đọc theo luồng; chỉ trích phần Philadelphia ra Parquet; văn bản review tách bảng riêng |
| Trường `attributes` lẫn nhiều định dạng chuỗi | parser `ast.literal_eval` + chuẩn hoá; phân biệt *không rõ* với *False*; unit test |
| Không có thông tin múi giờ | suy ra UTC từ phân bố giờ check-in (đỉnh 17h/23h), đổi sang America/New_York |
| Rò rỉ dữ liệu (thống kê ảnh chụp cuối kỳ) | không dùng làm đặc trưng; tính lại từ phần huấn luyện; văn bản cho content-based chỉ lấy trước mốc |
| 58% user chỉ có 1 review | giữ mọi user khi đánh giá, báo cáo riêng nhóm lạnh; switching hybrid; onboarding knowledge-based; fold-in |
| Yelp không có clickstream; review viết hàng loạt | định nghĩa phiên bằng điểm gãy 1 ngày, dùng SKNN không phụ thuộc thứ tự, thí nghiệm đối chứng xáo trộn thứ tự |
| COVID làm thay đổi hành vi từ 2020 | giao thức chính trước COVID, giai đoạn COVID là thí nghiệm riêng |
| Embedding trên CPU quá chậm (ước tính vài giờ) | mỗi quán chỉ một đoạn văn bản ngắn (3 review, 700 ký tự): khoảng 6 phút, có cache |
| `threadpoolctl` lỗi với đường dẫn có dấu tiếng Việt trên Windows | đặt `OPENBLAS_NUM_THREADS=1` qua biến môi trường, bỏ bước kiểm tra BLAS của `implicit` |
| Ma trận EASE dày khoảng 600 MB khi phục vụ | giữ 300 trọng số lớn nhất mỗi cột (ma trận thưa) |
| Shrinkage = 0 tạo NaN (0/0) trong Item-kNN | thêm epsilon; phát hiện nhờ cảnh báo khi chạy grid, đã chạy lại toàn bộ |

## 8. Thảo luận, kết luận và hướng phát triển

### 8.1. Thảo luận

- **Con số tuyệt đối thấp là bình thường** với giao thức này: xếp hạng trên toàn bộ 12 nghìn quán, chia theo thời
  gian, giữ cả 53% user chỉ có 1–4 tương tác. HR@10 ≈ 8% nghĩa là cứ 12–13 user thì có một người thấy trong 10 gợi ý
  đầu một quán mà 6 tháng sau họ thật sự đến và thích. Các con số này không so trực tiếp được với kết quả dùng mẫu
  negative trong nhiều bài báo.
- **Phản hồi ẩn quan trọng hơn số sao.** Mô hình tối ưu RMSE thất bại ở Top-K; cosine trên dữ liệu “có ghé” thắng
  adjusted cosine trên sao; thêm tip (không có sao) lại giúp ích.
- **Ngữ cảnh vị trí** giải thích một phần lớn hành vi; ở user lạnh, GeoPop gần bằng CF. Nhưng chính đặc trưng này lại
  gây quá khớp trong LambdaMART: một mô hình phức tạp hơn không tự động tốt hơn khi dữ liệu nhãn ít và có dịch chuyển
  theo thời gian.
- **Hybrid chỉ nhỉnh hơn ALS** và khác biệt chưa có ý nghĩa thống kê. Giá trị thực của hybrid trong sản phẩm nằm ở chỗ
  khác: xử lý user chưa có lịch sử (knowledge-based, GeoPop), giải thích được (item-kNN, content), đa dạng và ràng buộc
  ngữ cảnh. Đó là những thứ metric offline không đo được.
- **Session-based trên Yelp có giới hạn rõ:** không có clickstream thật, thứ tự review không đáng tin. Phần phiên
  trên website (click thật) mới đúng tinh thần session-based, nhưng chỉ kiểm chứng được định tính.

### 8.2. Hạn chế

- Đánh giá offline đo khả năng dự đoán hành vi quá khứ, không đo trực tiếp sự hài lòng; chưa thực hiện khảo sát người dùng.
- Trạng thái mở/đóng và giờ mở cửa là ảnh chụp 2022, không phải 2019.
- Embedding dùng mô hình nhỏ trên văn bản ngắn do giới hạn CPU.
- Chỉ một vùng đô thị; chưa thử khả năng chuyển giao sang thành phố khác.

### 8.3. Hướng phát triển

1. Đưa tip (và check-in) vào ALS phục vụ web (+9% trên validation).
2. Mô hình tuần tự học sâu (SASRec, GRU4Rec) và mô hình đồ thị (LightGCN); học tương phản cho user lạnh.
3. LambdaMART với nhiều nhãn hơn (gộp nhiều giai đoạn validation) và đặc trưng vị trí được điều chuẩn.
4. Gợi ý theo ngữ cảnh thời gian từ histogram check-in (quán đông vào giờ đang chọn).
5. Đánh giá trực tuyến: interleaving giữa hybrid và ALS trên người dùng thật của website; khảo sát mức hài lòng.
6. Tận dụng mạng bạn bè (42,8% user có bạn trong cùng vùng) cho gợi ý dựa trên độ tin cậy.

### 8.4. Kết luận

Nhóm đã xây dựng một hệ gợi ý nhà hàng hoạt động thật trên dữ liệu Yelp, gồm đủ năm họ kỹ thuật của môn học và được
kiểm chứng bằng một giao thức đánh giá chặt chẽ (chia theo thời gian, xếp hạng toàn bộ catalog, kiểm định thống kê,
phân tích nhóm lạnh/quen, kiểm tra dịch chuyển phân phối). Mọi quyết định đều xuất phát từ phân tích dữ liệu thực: chọn
vùng, đổi múi giờ, xử lý rò rỉ, định nghĩa phiên. Mô hình phục vụ web (hybrid switching) tốt nhất trong 14 mô hình đã
thử, phản hồi trong khoảng 200 ms, cá nhân hoá ngay từ lượt thích đầu tiên, và có thể kiểm chứng trực quan trên trang Lab.

## Tài liệu tham khảo

1. D. Jannach, M. Zanker, A. Felfernig, G. Friedrich. *Recommender Systems: An Introduction.* Cambridge University Press, 2010.
2. F. Ricci, L. Rokach, B. Shapira (eds.). *Recommender Systems Handbook*, 2nd ed. Springer, 2015.
3. C. C. Aggarwal. *Recommender Systems: The Textbook.* Springer, 2016.
4. Y. Hu, Y. Koren, C. Volinsky. Collaborative Filtering for Implicit Feedback Datasets. *ICDM*, 2008.
5. Y. Koren. Factorization Meets the Neighborhood: a Multifaceted Collaborative Filtering Model (SVD++). *KDD*, 2008.
6. S. Rendle, C. Freudenthaler, Z. Gantner, L. Schmidt-Thieme. BPR: Bayesian Personalized Ranking from Implicit Feedback. *UAI*, 2009.
7. H. Steck. Embarrassingly Shallow Autoencoders for Sparse Data (EASE). *WWW*, 2019.
8. D. Jannach, M. Ludewig. When Recurrent Neural Networks meet the Neighborhood for Session-Based Recommendation. *RecSys*, 2017.
9. C. J. C. Burges. From RankNet to LambdaRank to LambdaMART: An Overview. Microsoft Research TR, 2010.
10. J. Carbonell, J. Goldstein. The Use of MMR, Diversity-Based Reranking. *SIGIR*, 1998.
11. W. Krichene, S. Rendle. On Sampled Metrics for Item Recommendation. *KDD*, 2020.
12. U. Junker. QuickXplain: Preferred Explanations and Relaxations for Over-Constrained Problems. *AAAI*, 2004.
13. N. Reimers, I. Gurevych. Sentence-BERT. *EMNLP*, 2019.
