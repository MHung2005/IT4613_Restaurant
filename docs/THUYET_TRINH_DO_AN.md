# NỘI DUNG SLIDE BÁO CÁO ĐỒ ÁN MÔN HỌC
## Đề tài: Hệ gợi ý nhà hàng 
### Môn học: Hệ gợi ý (IT4613) — Trường CNTT&TT (SOICT), Đại học Bách khoa Hà Nội (HUST)

> **Mục tiêu tài liệu:**
> * Cấu trúc chuẩn hóa gồm đúng **13 slide** theo yêu cầu bảo vệ đồ án trước hội đồng SOICT.
> * Tập trung hoàn toàn vào **logic xử lý vấn đề**, **bản chất toán học / khoa học**, **lập luận thiết kế** và **kết quả thực nghiệm**, lược bỏ toàn bộ chi tiết triển khai mã nguồn và lời thoại.

---

## Slide 1: Trang bìa

* **ĐỒ ÁN MÔN HỌC: HỆ GỢI Ý (IT4613)**
* **Đề tài**:Hệ gợi ý nhà hàng
* **Sinh viên thực hiện**: [Họ và tên sinh viên] — MSSV: [MSSV] — Lớp: [Lớp]
* **Đơn vị đào tạo**: Bộ môn Khoa học Máy tính — Trường Công nghệ Thông tin & Truyền thông (SOICT), ĐHBK Hà Nội
* **Thời gian thực hiện**: Học kỳ 2026.1

---

## Slide 2: Nội dung trình bày

* **1. Đặt vấn đề & Phát biểu bài toán**
* **2. Dữ liệu: Phân tích, Chuyển đổi & Khám phá EDA** 
* **3. Các phương pháp gợi ý** 
* **4. Thực nghiệm offline & Đánh giá**

---

## Slide 3: Giới thiệu bài toán

* **Bối cảnh thực tế**: Một thành phố lớn có hàng nghìn nhà hàng, nhưng người dùng chỉ xem vài chục kết quả đầu — thường xếp theo điểm trung bình hoặc quảng cáo.
* **DANH SÁCH CHUNG BỎ QUA**:
  1. **Khẩu vị riêng**: Mỗi người thích một kiểu món, một không khí khác nhau
  2. **Vị trí hiện tại**: Quán ngon ở xa ít giá trị với người đang đói.
  3. **Ngân sách**: Mức giá , cùng các tiện ích cần có
  4. **Thời điểm ăn**: Bữa sáng, trưa, tối hay khuya; quán có đang mở cửa.
* **Đặt ra nhu cầu**: Cá nhân hóa kết quả thay vì chỉ hiển thị danh sách nhà hàng phổ biến

---

## Slide 4: Phát biểu bài toán

* **Không gian đầu vào của hệ thống**:
  * Tập người dùng và tập nhà hàng.
  * Ma trận đánh giá kèm thời điểm đánh giá.
  * Tập văn bản review và tip của từng quán ăn.
  * Toạ độ địa lý thực tế.
  * Tập thuộc tính tri thức của quán (mức giá, giờ mở cửa, danh mục ẩm thực, tiện ích phục vụ).
  * Ngữ cảnh truy vấn của người dùng gồm ràng buộc bắt buộc, ràng buộc tuỳ chọn, vị trí và thời điểm truy vấn.
* **Đầu ra bài toán**:
  * Danh sách xếp hạng Top-$K$ nhà hàng

---

## Slide 5: Tập dữ liệu gốc

* **Nguồn dữ liệu**: **Yelp Open Dataset**.
* **Quy mô tập tin gốc thô**:
  * `business.json`: 150.346 cơ sở kinh doanh trên 8 vùng đô thị Bắc Mỹ.
  * `review.json`: 6.990.280 đánh giá kèm số sao và văn bản chi tiết.
  * `user.json`: 1.987.897 hồ sơ người dùng.
  * `tip.json`: 1.162.119 đoạn mẹo ngắn (tip) của khách hàng.
  * `checkin.json`: Lịch sử thời điểm check-in thực tế.
* **Khoảng thời gian**: 2005-02 → 2022-01.
* **Vị trí**: 11 vùng đô thị của Mỹ và Canada.
* **Trong đó**: có 52.268 nhà hàng chiếm 34,8% số doanh nghiệp.
---

## Slide 6: Tập dữ liệu sau chuyển đổi

* **Tập dữ liệu sử dụng**:
* **4 Bảng dữ liệu chuẩn hoá**:
  * `restaurants` (16.944 quán, 49 cột): Toạ độ, giá, danh mục, tiện ích boolean, giờ mở cửa, số review và trích đoạn trước mốc.
  * `users.parquet` (321.734 user): Mã định danh và tên hiển thị.
  * `interactions.parquet` (1.145.567 dòng): Tương tác dạng số (`user_id`, `business_id`, `stars`, `date`) trước năm 2020.
  * `item_text.parquet` (16.944 quán): Gộp 30 review và 30 tip gần nhất trước mốc (phục vụ riêng mô hình HFT).

* **Phân chia theo trục thời gian thực**:
    * $\text{Train} < \text{2019-07-01}$: Toàn bộ mô hình chỉ được học trên dữ liệu trước mốc này.
    * $\text{Test} \in [\text{2019-07-01}, \text{2020-01-01}]$: Giai đoạn đánh giá kéo dài 6 tháng.
---

## Slide 7: EDA tập dữ liệu sau chuyển đổi

* **Các phát hiện thực nghiệm cốt lõi**:
  1. **Độ thưa cực lớn (Extreme Sparsity)**:
     * Mật độ ma trận người dùng – quán chỉ đạt **0,021%**.
     * 56,7% người dùng chỉ có đúng 1 tương tác; 85,6% người dùng có $\le 4$ tương tác $\to$ khẳng định Cold-start là trạng thái phổ biến nhất của hệ thống.
  2. **Phân bố số sao hình chữ J (J-shaped Rating Distribution)**:
     * 38,7% là 5★; 65,9% đạt $\ge 4\star$ $\to$ cơ sở xác định nhãn dương (relevant item) là $\ge 4\star$ trong bài toán xếp hạng.
  3. **Tín hiệu không gian có năng lực phân biệt mạnh**:
     * Bán kính di chuyển trung vị của khách hàng chỉ là **2,3 km**; 41,9% quán ăn được thích nằm trong bán kính 5 km quanh tâm thói quen của họ.
---

## Slide 8: Các phương pháp sẽ được sử dụng

```
                     [Yêu cầu & Lịch sử người dùng]
                                   │
                                   ▼
        ┌─────────────────────────────────────────────────────┐
        │  Bộ lọc ràng buộc Tri thức (3-Valued Knowledge Filter)│
        └──────────────────────────┬──────────────────────────┘
                                   │ (Nếu < 5 quán ──> Nới lỏng tối thiểu)
                                   ▼
        ┌─────────────────────────────────────────────────────┐
        │       Trục tiến hoá bước Xếp hạng (Ranking)         │
        ├─────────────────────────────────────────────────────┤
        │ PP 1: Gợi ý dựa trên tri thức  ──> Hàm xếp hạng MAUT │
        │ PP 2: Hybrid Item-kNN ──> Lọc cộng tác cá nhân hoá     │
        │ PP 3: Hybrid HFT      ──> Biểu diễn ẩn kết hợp Topic review│
        │ PP 4: Hybrid ST-HFT   ──> Tích hợp Time-Decay + 2D KDE  │
        └─────────────────────────────────────────────────────┘
```
---

## Slide 9: Gợi ý dựa trên tri thức

* **Logic đánh giá ràng buộc 3 giá trị**:
  * Thuộc tính trong Yelp có tỷ lệ khuyết (NULL) cao; định nghĩa 3 trạng thái: $\text{True}$, $\text{False}$, và $\text{Unknown}$.
  * **Ràng buộc bắt buộc (`required = True`)**: Thuộc tính $\text{Unknown} \to$ **Trượt (False)** nhằm đảm bảo an toàn tuyệt đối cho người dùng (ví dụ: bắt buộc có chỗ đỗ xe hoặc lối đi xe lăn).
  * **Ràng buộc tuỳ chọn (`required = False`)**: Thuộc tính $\text{Unknown} \to$ **Tính $0.5$ điểm thưởng** (không loại bỏ nhưng chịu thiệt thòi so với quán có thông tin minh bạch).
* **Thuật toán Nới lỏng tối thiểu**:
  * Bài toán: Khi người dùng đặt ràng buộc quá chặt dẫn đến số kết quả $< 5$.
  * Giải pháp: Duyệt tìm tập con các ràng buộc nhỏ nhất cần loại bỏ hoặc nới lỏng biên (mở rộng bán kính, nâng trần giá, hạ mức sao tối thiểu) để đảm bảo luôn cung cấp đủ kết quả khả dĩ cho người dùng.
* **Hàm thoả dụng đa thuộc tính (MAUT - Multi-Attribute Utility Theory)**:
  $$\text{Utility}(i) = w_{\text{dist}} U_{\text{dist}} + w_{\text{rating}} U_{\text{rating}} + w_{\text{pop}} U_{\text{pop}} + w_{\text{price}} U_{\text{price}} + w_{\text{opt}} U_{\text{opt}}$$
* **Cơ chế phản biện tương tác (Critiquing)**:
  * Cho phép người dùng điều chỉnh truy vấn dựa trên một quán tham chiếu: *"Rẻ hơn"*, *"Gần hơn"*, *"Đổi loại món"*.

---

## Slide 10: Hybrid – Item-kNN

* **Động lực**: MAUT sử dụng cần sử dụng nhiều siêu tham số cố định cho mọi người dùng. Item-kNN thay thế bước này bằng việc cá nhân hoá xếp hạng dựa trên lịch sử tương tác đồng thời của cộng đồng.
* **Độ tương đồng Cosine có hệ số thu hẹp (Shrinkage)**:
  $$\text{sim}(i, j) = \frac{\mathbf{f}_i \cdot \mathbf{f}_j}{\|\mathbf{f}_i\|_2 \|\mathbf{f}_j\|_2 + \epsilon} \times \frac{n_{ij}}{n_{ij} + \lambda_{\text{shrink}}}$$
  * $\mathbf{f}_i = \mathbf{X}_{:,i}$: cột số sao (1–5) của quán $i$ trong ma trận rating người dùng × quán (0 = chưa đánh giá). Mô hình **không nhị phân hoá** ma trận: hai quán được cùng những người chấm số sao tương tự nhau có cosine lớn hơn hai quán cũng được những người đó ghé nhưng chấm ngược nhau (một quán 5★, quán kia 1★).
  * $n_{ij}$: Số người dùng cùng đánh giá cả hai quán $i$ và $j$.
  * **Bản chất của $\lambda_{\text{shrink}} = 10.0$**: Phạt nặng các cặp quán có độ tương đồng Cosine cao nhưng chỉ do 1–2 người chấm ngẫu nhiên; chỉ công nhận độ tương đồng cao khi có nhiều người cùng trải nghiệm.
* **Xếp hạng & Tỉa láng giềng (Top-$k$ Pruning)**:
  * Chỉ giữ lại $k = 200$ láng giềng có trọng số tương đồng cao nhất cho mỗi quán $\to$ tạo ma trận tương đồng thưa $\mathbf{S}$.
  * Điểm dự đoán cho người dùng $u$:
    $$\text{score}(u, i) = \sum_{j \in \mathcal{H}_u} \mathbf{S}_{ji} \cdot x_{uj}$$
  * $x_{uj} \in \{1, \dots, 5\}$: số sao người dùng $u$ chấm quán $j$. Quán được chấm 5★ đẩy các láng giềng của nó lên mạnh gấp 5 lần quán bị chấm 1★, nên 1★ và 5★ không được coi như nhau.
* **Khả năng giải thích**: Tự động trích xuất láng giềng tương đồng nhất trong lịch sử: *"Gợi ý vì bạn đã từng thích quán X (độ tương đồng 0.42)"*.

---

## Slide 11: Hybrid – HFT

* **Động lực**: Item-kNN chỉ nhìn vào ma trận số sao thưa thớt và bỏ qua hoàn toàn kho tàng ngữ nghĩa phong phú trong văn bản review của người dùng.
* **Kiến trúc mô hình kết hợp**:
  * Dự đoán số sao: $\hat{r}_{ui} = \mu + b_u + b_i + \mathbf{U}_u^T \mathbf{V}_i$.
  * **Liên kết Softmax**: Ánh xạ vector nhân tố ẩn của quán $\mathbf{V}_i \in \mathbb{R}^K$ sang phân bố chủ đề review $\boldsymbol{\theta}_i \in \Delta^K$:
    $$\theta_{i, k} = \frac{\exp(\kappa V_{i, k})}{\sum_{k'=1}^K \exp(\kappa V_{i, k'})}$$
* **Hàm mất mát kết hợp**:
  $$\mathcal{L} = \sum_{(u, i) \in \mathcal{R}} (\hat{r}_{ui} - r_{ui})^2 + \lambda_{\text{reg}} (\|\mathbf{U}\|^2 + \|\mathbf{V}\|^2 + \|\mathbf{b}\|^2) - \lambda_{\text{text}} \sum_{i} \sum_{w \in \mathcal{D}_i} \log \left( \sum_{k=1}^K \theta_{ik} \phi_{kw} \right)$$
  * Cân bằng giữa sai số bình phương đánh giá (Rating MSE) và độ hợp lý cực đại của văn bản review (Text Likelihood).

---

## Slide 12: Hybrid – ST- HFT

* **Động lực**: HFT thuần là mô hình tĩnh, coi mọi đánh giá trong quá khứ có giá trị như nhau và hoàn toàn không biết vị trí địa lý của người dùng.
* **3 Thành phần nâng cấp Không gian & Thời gian**:
  1. **Trọng số tin cậy suy giảm theo thời gian**:
     $$c_{ui} = 1 + \alpha |r_{ui} - \text{pivot}| \cdot w_{\text{time}}(\Delta t) \quad \text{với} \quad w_{\text{time}}(\Delta t) = \exp\left(-\frac{\ln 2}{H} \Delta t\right)$$
     * Bán rã $H = 365$ ngày; $\alpha = 15.0, \text{pivot} = 3.0$: ưu tiên đánh giá gần đây và phân cực mạnh (1★ hoặc 5★).
  2. **Ước lượng mật độ hạt nhân không gian 2D Gaussian KDE**:
     $$p_{\text{KDE}}(\mathbf{x}_i) = \frac{1}{\sum w_j} \sum_{j \in \mathcal{L}_u} w_j \exp\left(-\frac{\|\mathbf{x}_i - \mathbf{x}_j\|^2}{2 h^2}\right) \quad (\text{băng thông } h = 1.5\text{ km})$$
     * Đo lường mức độ phù hợp của quán $i$ với "địa bàn quen thuộc" của người dùng.
  3. **Cơ chế trộn chuẩn hoá z-score độc lập**:
     $$\text{score}(u, i) = (1 - \beta) \cdot z(\hat{r}_{ui}) + \beta \cdot z(\log(p_{\text{KDE}} + \epsilon)) \quad (\beta = 0.25)$$
     * Đưa hai thang đo khác biệt (điểm số sao và log mật độ) về cùng phân phối chuẩn tắc trên tập quán chưa ghé.

---

## Slide 13: Kết quả thực nghiệm

* **Giao thức thực nghiệm chuẩn mực**: Xếp hạng trên toàn bộ **12.216 quán** của tập huấn luyện, 11.774 user kiểm thử, nhãn dương $r \ge 4\star$.

#### Bảng 1: So sánh tổng thể hiệu năng các phương pháp
| Mô hình | NDCG@10 | Recall@10 | Precision@10 | Coverage@10 | Novelty@10 | ILD@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phổ biến nhất (Baseline)** | 0.0097 | 0.0163 | 0.0040 | 0.0025 | 6.75 | 0.8820 |
| **Lọc cộng tác Item-kNN (PP 2)** | **0.0211** | **0.0351** | **0.0076** | **0.6753** | 10.06 | 0.8537 |
| **HFT thuần (PP 3)** | 0.0034 | 0.0052 | 0.0013 | 0.1159 | 9.60 | 0.8854 |
| **ST-HFT đầy đủ (PP 4)** | 0.0117 | 0.0215 | 0.0035 | 0.4298 | **10.68** | **0.8963** |

#### Bảng 2: Phân tích bóc tách thành phần của ST-HFT
| Bước thêm thành phần | NDCG@10 | Recall@10 | RMSE |
| :--- | :---: | :---: | :---: |
| HFT | 0.0034 | 0.0052 | **1.2790** |
| + Trọng số tin cậy $c_{ui}$ | 0.0017 | 0.0033 | 1.4199 |
| + Trọng số tin cậy + Time-Decay | 0.0033 | 0.0057 | 1.3743 |
| **ST-HFT** | **0.0117** | **0.0215** | 1.3743 |

* **Các nhận định học thuật then chốt**:
  1. **Item-kNN dẫn đầu về xếp hạng Top-K**: NDCG@10 cao hơn gấp đôi baseline và độ phủ danh mục đạt 67,5%, khẳng định tín hiệu đồng tương tác giữa các quán ăn rất mạnh.
  2. **Bản chất của HFT**: HFT thuần tối ưu hàm lỗi bình phương số sao (RMSE 1.279) chứ không trực tiếp tối ưu thứ hạng; đổi lại, HFT học được các chủ đề ngữ nghĩa từ review để phục vụ giải thích gợi ý.
  3. **Bước nhảy vọt từ thành phần Không gian**: Việc tích hợp 2D Gaussian KDE giúp **NDCG@10 của ST-HFT tăng vọt 344%** (từ 0.0034 lên 0.0117).
  4. **Kiểm định ý nghĩa thống kê Paired Bootstrap (1000 lần lấy mẫu lại)**: Sự vượt trội của ST-HFT so với HFT thuần có ý nghĩa thống kê vững chắc ($\Delta\text{NDCG}@10 = +0.0083$, CI 95%: $[0.0068, 0.0099]$, $p = 0.0020 < 0.05$).
