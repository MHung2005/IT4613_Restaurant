# Tài liệu Đặc tả Thuật toán: MVNR-Rating (Multi-View Neural Recommender for Rating & Ranking)

## 1. Tổng quan & Động lực thiết kế

**MVNR-Rating** là mô hình gợi ý nhà hàng dựa trên học sâu thuộc lớp **Content-aware Neural Recommender**. Thuật toán kế thừa khung kiến trúc 3 khối (**Item Encoder** $\rightarrow$ **User Encoder** $\rightarrow$ **Predictor**) từ hai mô hình tiêu biểu trong gợi ý tin tức là **NAML** (Wu et al., IJCAI 2019 — mã hóa đa góc nhìn nội dung) và **NRMS** (Wu et al., EMNLP 2019 — mã hóa người dùng bằng Multi-Head Self-Attention không phụ thuộc `userID`), đồng thời điều chỉnh chuyên biệt cho dữ liệu đánh giá nhà hàng:

- **Không phụ thuộc `userID` (Inductive / Fold-in):** Biểu diễn người dùng được sinh trực tiếp từ lịch sử quán đã đánh giá, giúp xử lý tự nhiên nhóm người dùng ít tương tác (cold-start) và suy luận tức thì cho người dùng mới mà không cần huấn luyện lại.
- **Khai thác trọn vẹn lịch sử đánh giá 1–5 sao:** Thay vì chỉ giữ các quán thích ($\ge 4$ sao), `User Encoder` tiếp nhận toàn bộ các quán người dùng từng đánh giá kèm **Rating Embedding** để phân biệt rõ gu yêu thích (4–5★) và xu hướng né tránh (1–2★).
- **Tối ưu đồng thời dự đoán Rating và xếp hạng Top-K:** Đầu ra dự đoán điểm đánh giá chuẩn hóa trên $(0, 1)$ kết hợp cơ chế **lấy mẫu âm có trọng số (Weighted Negative Sampling)** nhằm giữ chính xác thứ tự mức sao nhưng vẫn khắc phục thiên lệch phơi bày (exposure bias) khi xếp hạng toàn tập.

## 2. Phát biểu bài toán & Ký hiệu

Cho tập người dùng $\mathcal{U}$ và tập nhà hàng $\mathcal{I}$ với $N = |\mathcal{I}|$. Tập tương tác huấn luyện được biểu diễn bằng ma trận thưa $X \in \{0, 1, \dots, 5\}^{|\mathcal{U}| \times N}$, trong đó $X_{u,i} = s_{u,i} \in \{1, 2, 3, 4, 5\}$ là số sao người dùng $u$ đánh giá nhà hàng $i$ (và $0$ nếu chưa tương tác). Mỗi nhà hàng $i \in \mathcal{I}$ đi kèm 3 góc nhìn nội dung: danh mục ẩm thực (`categories`), thuộc tính & mức giá (`attributes & price`), và văn bản đánh giá/mẹo (`review & tip text` được trích lọc chặt trước mốc thời gian cắt để đảm bảo không rò rỉ dữ liệu tương lai).

| Ký hiệu | Kích thước / Miền | Ý nghĩa |
| :--- | :--- | :--- |
| $\mathcal{H}_u$ | Tối đa $L$ cặp $(i_m, s_m)$ | Lịch sử các quán đã đánh giá và số sao $s_m \in \{1..5\}$ của user $u$ |
| $d$ | Số nguyên dương (vd: $64, 128$) | Số chiều không gian nhúng dùng chung cho quán và người dùng |
| $R \in \mathbb{R}^{N \times d}$ | Ma trận thực | Ma trận vector biểu diễn của toàn bộ $N$ nhà hàng sau `Item Encoder` |
| $u \in \mathbb{R}^d$ | Vector thực | Vector biểu diễn sở thích người dùng sau `User Encoder` |
| $b_i, b_0 \in \mathbb{R}$ | Số thực | Hệ số thiên lệch (bias) riêng của nhà hàng $i$ và bias toàn cục |
| $K, \alpha$ | $K \in \mathbb{Z}^+,\ \alpha \ge 0$ | Số mẫu âm trên mỗi tương tác quan sát và trọng số nhánh mẫu âm |

## 3. Kiến trúc mô hình

```mermaid
flowchart TB
    subgraph ITEM_ENC["1. Multi-View Item Encoder (NAML)"]
        direction TB
        V1["View 1: Categories -> Linear + ReLU"]
        V2["View 2: Attributes & Price -> MLP"]
        V3["View 3: Review & Tip Text -> Sentence-BERT (all-MiniLM-L6-v2, 384d) -> Linear + ReLU"]
        V_ATT["View-level Additive Attention"]
        R_OUT["Item Vector r_i ∈ R^d & Item Bias b_i"]
        V1 --> V_ATT
        V2 --> V_ATT
        V3 --> V_ATT
        V_ATT --> R_OUT
    end

    subgraph USER_ENC["2. Rating-Aware User Encoder (NRMS — không dùng userID)"]
        direction TB
        HIST["Lịch sử H_u: tối đa L cặp (i_m, s_m ∈ {1..5})"]
        STAR["Rating Embedding: s_m -> e_{s_m} ∈ R^d"]
        COMB["r_tilde_m = LayerNorm(r_{i_m} + e_{s_m})"]
        MHSA["Multi-Head Self-Attention + Residual + LayerNorm"]
        U_ATT["Additive Attention Pooling"]
        U_OUT["User Vector u ∈ R^d"]
        HIST --> COMB
        HIST --> STAR --> COMB
        COMB --> MHSA --> U_ATT --> U_OUT
    end

    subgraph PRED["3. Rating & Ranking Predictor"]
        direction TB
        SCORE["y_hat_{u,c} = Sigmoid(u^T · r_c + b_c + b_0) ∈ (0, 1)"]
        RATING["Đánh giá Rating: r_hat = clip(5 * y_hat, 1, 5)"]
        RANK["Đánh giá Top-K: xếp hạng toàn tập theo y_hat (che quán đã xem)"]
        SCORE --> RATING
        SCORE --> RANK
    end

    R_OUT -. "Tra cứu [r_{i_1}, ..., r_{i_L}]" .-> COMB
    U_OUT --> SCORE
    R_OUT -. "Vector r_c & bias b_c" .-> SCORE
```

### 3.1. Multi-View Item Encoder (Mã hóa nhà hàng)

Mỗi nhà hàng $i \in \mathcal{I}$ được mã hóa độc lập qua 3 nhánh chiếu về cùng không gian $\mathbb{R}^d$:

- **View 1 (Categories):** Vector đặc trưng danh mục $x_i^{(\text{cat})}$ (multi-hot hoặc TF-IDF) đi qua tầng tuyến tính và kích hoạt phi tuyến:
  $$v_i^{(\text{cat})} = \text{ReLU}\big(W_{\text{cat}} x_i^{(\text{cat})} + b_{\text{cat}}\big) \in \mathbb{R}^d$$
- **View 2 (Attributes & Price):** Vector đặc trưng thuộc tính tĩnh và khung giá $x_i^{(\text{attr})}$ đi qua mạng MLP 2 tầng kèm Dropout:
  $$v_i^{(\text{attr})} = \text{MLP}\big(x_i^{(\text{attr})}\big) \in \mathbb{R}^d$$
- **View 3 (Review & Tip Text — Sentence-BERT):** Văn bản tổng hợp (review & tip trước mốc cắt thời gian) của mỗi nhà hàng được mã hóa trước một lần (offline) bằng mô hình **Sentence-BERT (`all-MiniLM-L6-v2`)** — kiến trúc Transformer Encoder 6 tầng Multi-Head Self-Attention kèm Mean Pooling — để thu được vector ngữ nghĩa $x_i^{(\text{txt})} \in \mathbb{R}^{384}$ (đóng băng trọng số). Trong quá trình huấn luyện `MVNR-Rating`, vector này được chiếu về không gian chung $\mathbb{R}^d$:
  $$v_i^{(\text{txt})} = \text{ReLU}\big(W_{\text{txt}} x_i^{(\text{txt})} + b_{\text{txt}}\big) \in \mathbb{R}^d$$

Ba vector góc nhìn $\{v_i^{(m)}\}_{m \in \{\text{cat, attr, txt}\}}$ được tổng hợp bằng **View-level Additive Attention** nhằm tự động học tầm quan trọng của từng loại thông tin đối với từng quán:

$$e_i^{(m)} = q_v^T \tanh\big(W_v v_i^{(m)} + b_v\big), \qquad \alpha_i^{(m)} = \frac{\exp\big(e_i^{(m)}\big)}{\sum_{m'} \exp\big(e_i^{(m')}\big)}$$

$$r_i = \sum_{m \in \{\text{cat, attr, txt}\}} \alpha_i^{(m)} v_i^{(m)} \in \mathbb{R}^d$$

### 3.2. Rating-Aware User Encoder (Mã hóa người dùng)

Với lịch sử $\mathcal{H}_u = \{(i_1, s_1), \dots, (i_L, s_L)\}$ (được đệm padding nếu $|\mathcal{H}_u| < L$), bộ mã hóa người dùng thực hiện 3 bước:

1. **Tích hợp mức sao (Rating-Aware Fusion):** Ánh xạ từng số sao rời rạc $s_m \in \{1, 2, 3, 4, 5\}$ qua bảng nhúng $E_{\text{star}} \in \mathbb{R}^{5 \times d}$ để thu được $e_{s_m}$, sau đó hợp nhất với vector nhà hàng $r_{i_m}$:
   $$\tilde{r}_m = \text{LayerNorm}\big(r_{i_m} + e_{s_m}\big) \in \mathbb{R}^d$$
2. **Tương tác giữa các quán (Multi-Head Self-Attention):** Cho chuỗi $\tilde{R}_u = [\tilde{r}_1, \dots, \tilde{r}_L]$ đi qua khối Multi-Head Self-Attention với $H$ đầu chú ý (kèm mặt nạ padding để bỏ qua vị trí trống), giúp mô hình nhận diện mối liên hệ giữa các trải nghiệm trong lịch sử (ví dụ: người dùng khen các quán đồ Á 5★ nhưng chê quán đồ ăn nhanh 1★):
   $$h_m = \text{LayerNorm}\Big(\tilde{r}_m + \text{MultiHead}\big(\tilde{r}_m, \tilde{R}_u, \tilde{R}_u\big)\Big) \in \mathbb{R}^d$$
3. **Tổng hợp lịch sử (Additive Attention Pooling):** Tính trọng số chú ý cho từng quán hợp lệ trong lịch sử để gom thành một vector đại diện duy nhất cho người dùng:
   $$a_m = q_u^T \tanh(W_u h_m + b_u), \qquad \beta_m = \frac{\exp(a_m)}{\sum_{m'=1}^{|\mathcal{H}_u|} \exp(a_{m'})}$$
   $$u = \sum_{m=1}^{|\mathcal{H}_u|} \beta_m h_m \in \mathbb{R}^d$$

Trong trường hợp biên người dùng chưa có tương tác nào ($|\mathcal{H}_u| = 0$), đặt $u = \mathbf{0} \in \mathbb{R}^d$.

### 3.3. Bộ dự đoán (Predictor)

Với cặp người dùng $u$ và nhà hàng ứng viên $c$, điểm dự đoán chuẩn hóa được tính bằng tích vô hướng kèm bias:

$$\hat{y}_{u,c} = \sigma\big(u^T r_c + b_c + b_0\big) \in (0, 1)$$

- **Khi đánh giá xếp hạng (Top-K Ranking):** Sử dụng trực tiếp $\hat{y}_{u,c}$ để sắp xếp toàn bộ $N$ nhà hàng (sau khi che các quán đã tương tác).
- **Khi đánh giá dự đoán điểm (RMSE/MAE):** Quy đổi về thang 1–5 sao bằng $\hat{r}_{u,c} = \text{clip}(5 \cdot \hat{y}_{u,c},\ 1,\ 5)$.

## 4. Cơ chế huấn luyện & Lấy mẫu âm có trọng số

Huấn luyện dựa trên từng tương tác quan sát $(u, c, s_{u,c})$ trong tập train mà **không lọc bỏ các đánh giá thấp**:

1. **Che mục tiêu (Target Masking):** Loại bỏ quán đích $c$ khỏi lịch sử đầu vào $\mathcal{H}_u \setminus \{c\}$ trước khi chạy `User Encoder` nhằm tránh rò rỉ nhãn mục tiêu.
2. **Chuẩn hóa nhãn quan sát:** Chuyển số sao thực tế sang $y_{\text{obs}} = s_{u,c} / 5 \in \{0.2, 0.4, 0.6, 0.8, 1.0\}$. Cách chuẩn hóa này giữ trọn khoảng cách đều giữa 5 mức sao, đồng thời tách biệt rạch ròi quán đã ghé dù chỉ 1★ ($0.2$) khỏi quán chưa từng ghé ($0.0$).
3. **Lấy mẫu âm (Negative Sampling):** Với mỗi cặp $(u, c)$, bốc ngẫu nhiên $K$ nhà hàng chưa xuất hiện trong lịch sử của $u$: $\mathcal{N}_{u,c} = \{n_1, \dots, n_K\} \subset \mathcal{I} \setminus \mathcal{H}_u$, gán nhãn $y_{\text{neg}} = 0.0$.
4. **Hàm mất mát tổng hợp (Weighted Rating + Negative Loss):** Sử dụng cùng một vector $u$ tính điểm cho 1 quán đích $c$ và $K$ quán âm, sau đó tối ưu:
   $$\mathcal{L}(u, c) = \ell\big(\hat{y}_{u,c},\ y_{\text{obs}}\big) + \frac{\alpha}{K} \sum_{k=1}^{K} \ell\big(\hat{y}_{u, n_k},\ 0\big) + \lambda \|\Theta\|_2^2$$
   trong đó $\ell(\hat{y}, y)$ là Binary Cross-Entropy (BCE) hoặc Mean Squared Error (MSE), và $\lambda$ là hệ số điều chuẩn $L_2$.

Khi lan truyền ngược (`backpropagation`), gradient từ cả hai nhánh đồng thời cập nhật toàn bộ tham số dùng chung $\Theta$ của `User Encoder`, `Rating Embedding`, `Item Encoder` và các hệ số bias ($b_c, b_{n_k}, b_0$): quán quan sát tạo **lực hút** theo đúng cường độ sao, còn $K$ quán âm tạo **lực đẩy** giúp phân tách không gian đặc trưng và ngăn mô hình gán điểm cao tràn lan cho các quán chưa ghé.

## 5. Quy trình suy luận & Độ phức tạp

Lúc suy luận không sử dụng lấy mẫu âm mà thực hiện xếp hạng toàn tập (full-ranking) qua 2 pha:

1. **Tiền tính toán (Offline Item Caching):** Chạy `Item Encoder` một lần duy nhất trên toàn bộ $N$ nhà hàng để lưu ma trận $R \in \mathbb{R}^{N \times d}$ và vector bias $b \in \mathbb{R}^N$.
2. **Chấm điểm theo lô (Batch Scoring):** Với một lô $B$ người dùng, chạy `User Encoder` thu được ma trận $U \in \mathbb{R}^{B \times d}$, sau đó tính điểm toàn tập bằng một phép nhân ma trận:
   $$\hat{Y} = \sigma\big(U R^T + \mathbf{1}_B b^T + b_0\big) \in \mathbb{R}^{B \times N}$$
   Che các quán đã tồn tại trong lịch sử của từng người dùng rồi trích xuất Top-K.

**Độ phức tạp suy luận** cho mỗi lô $B$ người dùng là $\mathcal{O}\big(B \cdot L^2 d + B \cdot N \cdot d\big)$. Vì $L$ nhỏ (thường $L \le 30$) và phép nhân $U R^T$ được vector hóa hoàn toàn, tốc độ suy luận toàn tập rất nhanh ngay cả trên CPU.

## 6. Siêu tham số chính

| Siêu tham số | Khoảng giá trị đề xuất | Vai trò |
| :--- | :--- | :--- |
| Text Encoder | `all-MiniLM-L6-v2` (384d, đóng băng) | Trích xuất trước biểu diễn ngữ nghĩa review/tip cho từng nhà hàng |
| $d$ (embedding dim) | $64$ hoặc $128$ | Độ giàu biểu diễn của vector quán và người dùng |
| $H$ (số đầu MHSA) | $4$ (chia hết $d$) | Số không gian con học quan hệ giữa các quán trong lịch sử |
| $L$ (độ dài lịch sử tối đa) | $20$ – $30$ | Cân bằng giữa độ phủ lịch sử và chi phí Self-Attention |
| $K$ (số mẫu âm) | $4$ hoặc $8$ | Độ mạnh của tín hiệu phân tách quán chưa ghé |
| $\alpha$ (trọng số nhánh âm) | $0.0,\ 0.2,\ 0.5,\ 1.0$ | Điều chỉnh đánh đổi giữa RMSE/MAE và NDCG@K/Recall@K |
| Hàm loss $\ell$ | BCE hoặc MSE | BCE ổn định gradient với đầu ra `sigmoid`; MSE bám sát RMSE |
