# Tài liệu Đặc tả Thuật toán: ST-MVNR-Rating (Spatio-Temporal Multi-View Neural Recommender for Rating & Ranking)

## 1. Tổng quan & Động lực thiết kế

**ST-MVNR-Rating** là mô hình gợi ý nhà hàng học sâu tích hợp đồng thời **đa góc nhìn nội dung**, **suy giảm theo thời gian** và **chú ý theo khoảng cách địa lý**. Kiến trúc tách bạch vai trò của hai yếu tố không gian – thời gian trên nền khung 3 khối (**Base Item Encoder** $\rightarrow$ **Time-Aware User Encoder** $\rightarrow$ **Geo-Aware Item Re-Encoder & Predictor**):

* **Mã hóa nội dung đa góc nhìn thuần túy (NAML + Sentence-BERT):** `Base Item Encoder` chỉ học biểu diễn gốc $r_i$ từ 3 góc nhìn nội dung (`categories`, `attributes & price`, và văn bản review/tip qua `Sentence-BERT all-MiniLM-L6-v2`), tách biệt hoàn toàn khỏi yếu tố tọa độ ban đầu.

* **Không phụ thuộc `userID` & khai thác trọn vẹn lịch sử 1–5 sao (NRMS Rating-Aware):** `User Encoder` tiếp nhận toàn bộ các quán người dùng từng đánh giá kèm **Rating Embedding** để phân biệt rõ trải nghiệm tích cực (4–5★) và tiêu cực (1–2★), hỗ trợ tự nhiên nhóm người dùng ít tương tác (cold-start) và người dùng mới.

* **Khối Thời gian trong `User Encoder` (Time-Aware Attention Pooling):** Áp dụng suy giảm bán rã theo độ tuổi tương tác để ưu tiên gu ăn uống gần đây của người dùng khi tổng hợp vector $u$.

* **Khối Địa lý tính lại vector quán ứng viên ngay trước khi `dot` (Geo-Aware Item Re-Encoder):** Với mỗi quán ứng viên $c$, mạng dùng vector gốc $r_c$ làm truy vấn (Query) chú ý theo khoảng cách địa lý tới các quán trong lịch sử người dùng để cập nhật lại vector quán $r_c \rightarrow r_c^{\text{geo}}$ trước khi tính tích vô hướng với $u$.

* **Tối ưu đồng thời dự đoán Rating và xếp hạng Top-K:** Đầu ra chuẩn hóa trên $(0, 1)$ kết hợp **lấy mẫu âm có trọng số (Weighted Negative Sampling)** giúp giữ chính xác sai số dự đoán sao (RMSE/MAE) đồng thời ngăn thiên lệch phơi bày (exposure bias) khi xếp hạng.

## 2. Phát biểu bài toán & Ký hiệu

Cho tập người dùng $\mathcal{U}$ và tập nhà hàng $\mathcal{I}$ với $N = \vert{}\mathcal{I}\vert{}$. Tập tương tác huấn luyện gồm ma trận số sao thưa $X \in \{0, 1, \dots, 5\}^{\vert{}\mathcal{U}\vert{} \times N}$ và ma trận thời điểm tương tác tương ứng $T$ (tính theo ngày). Mỗi nhà hàng $i \in \mathcal{I}$ có 3 góc nhìn nội dung (`categories`, `attributes & price`, `review & tip text` trích lọc chặt trước mốc thời gian cắt) cùng tọa độ địa lý đã chiếu sang mặt phẳng khoảng cách tính bằng km $(x_i, y_i)$.

| Ký hiệu | Kích thước / Miền | Ý nghĩa | 
| ----- | ----- | ----- | 
| $\mathcal{H}_u$ | Tối đa $L$ bộ $(i_m, s_m, t_m)$ | Lịch sử các quán đã đánh giá, số sao $s_m \in \{1..5\}$ và thời điểm $t_m$ | 
| $t_{\text{ref}}$ | Số thực (ngày) | Mốc thời gian tham chiếu để tính độ tuổi tương tác $\Delta t_m$ | 
| $(x_i, y_i)$ | $\mathbb{R}^2$ (km) | Tọa độ chiếu phẳng của nhà hàng $i$, dùng tính $d(c, i_m)$ | 
| $d$ | Số nguyên dương (vd: $64, 128$) | Số chiều không gian nhúng dùng chung | 
| $R \in \mathbb{R}^{N \times d}$ | Ma trận thực | Ma trận vector quán gốc (thuần nội dung) sau `Base Item Encoder` | 
| $u \in \mathbb{R}^d$ | Vector thực | Vector sở thích gần đây của người dùng sau `Time-Aware User Encoder` | 
| $r_c^{\text{geo}} \in \mathbb{R}^d$ | Vector thực | Vector quán ứng viên $c$ sau khi được cập nhật bởi `Geo-Aware Item Re-Encoder` | 
| $b_i, b_0 \in \mathbb{R}$ | Số thực | Bias riêng của nhà hàng $i$ và bias toàn cục | 
| $H_t, \gamma$ | $H_t > 0,\ \gamma > 0$ | Chu kỳ bán rã thời gian (ngày) và hệ số suy giảm theo khoảng cách học được | 
| $K, \alpha, M$ | $K, M \in \mathbb{Z}^+,\ \alpha \ge 0$ | Số mẫu âm, trọng số nhánh âm và kích thước tập lọc Tầng 1 lúc suy luận | 

## 3. Kiến trúc mô hình

```
flowchart TB
    subgraph DATA["1. Đầu vào chuẩn hóa (N nhà hàng)"]
        direction LR
        D_CONTENT["Nội dung quán: Categories, Attributes/Price, Review & Tip Text"]
        D_HIST["Lịch sử Split.X: tối đa L cặp (item_m, star_m ∈ {1..5})"]
        D_TIME["Thời gian Split.T: t_m & mốc t_ref"]
        D_GEO["Tọa độ địa lý: (lat, lon) -> mặt phẳng km (x_i, y_i)"]
    end

    subgraph ITEM_ENC["2. Base Item Encoder (NAML — thuần 3 view nội dung)"]
        direction TB
        V1["View 1 (Categories): Multi-hot / TF-IDF -> Linear + ReLU"]
        V2["View 2 (Attributes & Price): One-hot -> MLP"]
        V3["View 3 (Text): Sentence-BERT (all-MiniLM-L6-v2, 384d) -> Linear + ReLU"]
        V_ATT["View-level Additive Attention"]
        R_BASE["Base Item Matrix R ∈ R^(N × d) & Item Bias b_i"]
        V1 --> V_ATT
        V2 --> V_ATT
        V3 --> V_ATT
        V_ATT --> R_BASE
    end

    subgraph USER_ENC["3. Time- & Rating-Aware User Encoder (NRMS — không dùng userID)"]
        direction TB
        STAR["Rating Embedding: star_m -> e_{s_m} ∈ R^d"]
        COMB["r_tilde_m = LayerNorm(r_{i_m} + e_{s_m})"]
        MHSA["Multi-Head Self-Attention + Residual + LayerNorm -> h_m"]
        TIME_W["Khối Time: w_m = exp(-ln(2)/H_t * max(0, t_ref - t_m))"]
        TIME_ATT["Time-Aware Additive Attention Pooling: beta_m = softmax(a_m + ln(w_m + eps))"]
        U_OUT["User Vector u ∈ R^d"]
        STAR --> COMB
        COMB --> MHSA --> TIME_ATT --> U_OUT
        TIME_W --> TIME_ATT
    end

    subgraph GEO_REENC["4. Geo-Aware Item Re-Encoder (Tính lại vector quán c trước khi dot)"]
        direction TB
        Q_IN["Query: vector gốc r_c của quán ứng viên c"]
        DIST_C["Khoảng cách tới từng quán lịch sử: d(c, i_m) = ||(x_c, y_c) - (x_m, y_m)||_2 (km)"]
        GEO_ATT["Geo Attention: e_{c,m} = (W_q r_c)^T (W_k r_tilde_m) / sqrt(d) - gamma * log(1 + d(c, i_m))"]
        GEO_CTX["Ngữ cảnh địa lý quanh c: g_c = sum_m softmax(e_{c,m}) * (W_v r_tilde_m)"]
        R_GEO["Vector quán cập nhật: r_c^{geo} = LayerNorm(r_c + g_c) ∈ R^d"]
        Q_IN --> GEO_ATT --> GEO_CTX --> R_GEO
        Q_IN -. "Residual r_c" .-> R_GEO
        DIST_C --> GEO_ATT
    end

    subgraph PRED_TRAIN["5A. Huấn luyện (Rating + Weighted Negative Sampling)"]
        direction TB
        OBS["Nhánh quan sát (u, c): y_obs = star / 5 -> y_hat_obs = Sigmoid(u^T · r_c^{geo} + b_c + b_0)"]
        NEG["Nhánh K mẫu âm (n_1..n_K): y_neg = 0 -> y_hat_neg_k = Sigmoid(u^T · r_{n_k}^{geo} + b_{n_k} + b_0)"]
        LOSS["Weighted Loss: L -> Backprop cập nhật Item Enc, User Enc, Geo Re-Enc & Bias"]
        OBS --> LOSS
        NEG --> LOSS
    end

    subgraph PRED_INFER["5B. Suy luận 2 tầng & Đánh giá"]
        direction TB
        RATE_EVAL["Đánh giá Rating (RMSE/MAE): chạy trực tiếp trên cặp test (u, c) -> r_hat = clip(5 * y_hat, 1, 5)"]
        RET["Tầng 1 (Retrieval nhanh): lọc Top-M bằng U @ R_base^T + b_item + b_0"]
        RERANK["Tầng 2 (Rerank): chạy Geo Re-Encoder tính r_c^{geo} cho M quán -> dot với u -> Top-K"]
        RET --> RERANK
    end

    D_CONTENT --> V1
    D_CONTENT --> V2
    D_CONTENT --> V3

    D_HIST -- "item_m" --> COMB
    D_HIST -- "star_m" --> STAR
    R_BASE -. "Tra cứu [r_{i_1}, ..., r_{i_L}]" .-> COMB
    D_TIME --> TIME_W

    R_BASE -. "Vector gốc r_c" .-> Q_IN
    COMB -. "Key/Value: [r_tilde_1, ..., r_tilde_L]" .-> GEO_ATT
    D_GEO --> DIST_C

    U_OUT --> OBS
    U_OUT --> NEG
    R_GEO --> OBS
    R_GEO --> NEG

    U_OUT --> RATE_EVAL
    R_GEO --> RATE_EVAL
    U_OUT --> RET
    R_BASE -. "R_base đã cache" .-> RET
    U_OUT --> RERANK
    R_GEO --> RERANK

```

### 3.1. Base Multi-View Item Encoder (Mã hóa nội dung nhà hàng)

Mỗi nhà hàng $i \in \mathcal{I}$ được mã hóa độc lập qua 3 nhánh nội dung về cùng không gian $\mathbb{R}^d$ (chưa đưa thông tin địa lý vào bước này):

* **View 1 (Categories):** Vector đặc trưng danh mục $x_i^{(\text{cat})}$ đi qua tầng tuyến tính và kích hoạt phi tuyến:
  

  $$
  v_i^{(\text{cat})} = \text{ReLU}\big(W_{\text{cat}} x_i^{(\text{cat})} + b_{\text{cat}}\big) \in \mathbb{R}^d
  $$

* **View 2 (Attributes & Price):** Vector thuộc tính tĩnh và mức giá $x_i^{(\text{attr})}$ đi qua mạng MLP 2 tầng kèm Dropout:
  

  $$
  v_i^{(\text{attr})} = \text{MLP}\big(x_i^{(\text{attr})}\big) \in \mathbb{R}^d
  $$

* **View 3 (Review & Tip Text — Sentence-BERT):** Văn bản review và tip tổng hợp (trước mốc thời gian cắt) được mã hóa trước một lần (offline) bằng **Sentence-BERT (`all-MiniLM-L6-v2`)** thành vector $x_i^{(\text{txt})} \in \mathbb{R}^{384}$ (đóng băng trọng số), sau đó chiếu tuyến tính về $\mathbb{R}^d$:
  

  $$
  v_i^{(\text{txt})} = \text{ReLU}\big(W_{\text{txt}} x_i^{(\text{txt})} + b_{\text{txt}}\big) \in \mathbb{R}^d
  $$

Ba góc nhìn được tổng hợp bằng **View-level Additive Attention** để tạo vector quán gốc $r_i$:

$$
e_i^{(m)} = q_v^T \tanh\big(W_v v_i^{(m)} + b_v\big), \qquad \alpha_i^{(m)} = \frac{\exp\big(e_i^{(m)}\big)}{\sum_{m'} \exp\big(e_i^{(m')}\big)}
$$

$$
r_i = \sum_{m \in \{\text{cat, attr, txt}\}} \alpha_i^{(m)} v_i^{(m)} \in \mathbb{R}^d
$$

### 3.2. Time- & Rating-Aware User Encoder (Mã hóa người dùng theo thời gian)

Với lịch sử $\mathcal{H}_u = \{(i_1, s_1, t_1), \dots, (i_L, s_L, t_L)\}$ (có đệm padding khi $\vert{}\mathcal{H}_u\vert{} < L$), bộ mã hóa người dùng thực hiện 4 bước:

1. **Tích hợp mức sao (Rating Embedding):** Ánh xạ từng mức sao $s_m \in \{1..5\}$ sang $e_{s_m} \in \mathbb{R}^d$ và kết hợp với vector quán gốc $r_{i_m}$:
   

   $$
   \tilde{r}_m = \text{LayerNorm}\big(r_{i_m} + e_{s_m}\big) \in \mathbb{R}^d
   $$

2. **Tương tác giữa các quán trong lịch sử (Multi-Head Self-Attention):** Học quan hệ giữa các trải nghiệm thích/ghét với $H$ đầu chú ý (kèm padding mask):
   

   $$
   h_m = \text{LayerNorm}\Big(\tilde{r}_m + \text{MultiHead}\big(\tilde{r}_m, \tilde{R}_u, \tilde{R}_u\big)\Big) \in \mathbb{R}^d
   $$

3. **Tính trọng số suy giảm thời gian (Temporal Decay):** Đo độ tuổi từng tương tác $\Delta t_m = \max(0,\ t_{\text{ref}} - t_m)$ (ngày) và tính trọng số bán rã với chu kỳ $H_t$ (mặc định $H_t = 365$ ngày):
   

   $$
   w_m = \exp\left(-\frac{\ln 2}{H_t} \cdot \Delta t_m\right) \in (0, 1]
   $$

4. **Time-Aware Additive Attention Pooling:** Đưa thiên lệch thời gian $\ln(w_m + \varepsilon)$ trực tiếp vào logit chú ý để ưu tiên các quán mới ghé gần đây khi nén lịch sử thành vector $u$:
   

   $$
   a_m = q_u^T \tanh(W_u h_m + b_u), \qquad \beta_m = \frac{\exp\big(a_m + \ln(w_m + \varepsilon)\big)}{\sum_{m'=1}^{\vert{}\mathcal{H}_u\vert{}} \exp\big(a_{m'} + \ln(w_{m'} + \varepsilon)\big)}
   $$

   $$
   u = \sum_{m=1}^{\vert{}\mathcal{H}_u\vert{}} \beta_m h_m \in \mathbb{R}^d
   $$

Trong trường hợp biên người dùng chưa có lịch sử ($\vert{}\mathcal{H}_u\vert{} = 0$), đặt $u = \mathbf{0} \in \mathbb{R}^d$.

### 3.3. Geo-Aware Item Re-Encoder (Tính lại vector quán ứng viên theo địa lý)

Ngay trước bước dự đoán cho quán ứng viên $c$, khối này cập nhật vector quán gốc $r_c$ dựa trên bối cảnh địa lý cục bộ từ lịch sử của người dùng $u$:

1. **Khoảng cách tới từng quán trong lịch sử:** Tính khoảng cách Euclid (km) từ quán ứng viên $c$ đến từng quán $i_m \in \mathcal{H}_u$:
   

   $$
   d(c, i_m) = \big\Vert{}(x_c, y_c) - (x_{i_m}, y_{i_m})\big\Vert{}_2
   $$

2. **Chú ý theo nội dung & địa lý (Geo Attention):** Lấy $r_c$ làm Query và chuỗi lịch sử gắn sao $\tilde{r}_m$ làm Key/Value; hệ số $\gamma = \text{softplus}(\tilde{\gamma}) > 0$ là tham số học được điều khiển độ phạt theo khoảng cách:
   

   $$
   e_{c, m} = \frac{(W_q r_c)^T (W_k \tilde{r}_m)}{\sqrt{d}} - \gamma \cdot \log\big(1 + d(c, i_m)\big)
   $$

   $$
   \omega_{c, m} = \frac{\exp(e_{c, m})}{\sum_{m'=1}^{\vert{}\mathcal{H}_u\vert{}} \exp(e_{c, m'})}
   $$

3. **Cập nhật phần dư (Residual Item Re-Encoding):** Tổng hợp ngữ cảnh từ các quán lịch sử gần $c$ và cộng phần dư vào vector quán gốc:
   

   $$
   g_c = \sum_{m=1}^{\vert{}\mathcal{H}_u\vert{}} \omega_{c, m} (W_v \tilde{r}_m), \qquad r_c^{\text{geo}} = \text{LayerNorm}\big(r_c + g_c\big) \in \mathbb{R}^d
   $$

Cơ chế này giúp vector $r_c^{\text{geo}}$ mang thêm ngữ cảnh khu vực cụ thể quanh vị trí của $c$: nếu ở khu vực gần $c$ người dùng từng có nhiều trải nghiệm xấu với kiểu quán tương tự, tín hiệu mức sao thấp trong $\tilde{r}_m$ sẽ được truyền mạnh vào $g_c$; ngược lại, nếu quán ở gần khu vực có trải nghiệm tốt cùng gu, $r_c^{\text{geo}}$ sẽ dịch chuyển gần hơn với $u$. Khi $\vert{}\mathcal{H}_u\vert{} = 0$, đặt $g_c = \mathbf{0}$ nên $r_c^{\text{geo}} = \text{LayerNorm}(r_c)$.

### 3.4. Bộ dự đoán (Predictor)

Điểm dự đoán chuẩn hóa được tính từ tích vô hướng giữa vector người dùng $u$ (đã tích hợp thời gian) và vector quán cập nhật $r_c^{\text{geo}}$ (đã tích hợp địa lý):

$$
\hat{y}_{u,c} = \sigma\Big(u^T r_c^{\text{geo}} + b_c + b_0\Big) \in (0, 1)
$$

Khi đánh giá sai số dự đoán rating (RMSE/MAE), quy đổi về thang 1–5 sao bằng $\hat{r}_{u,c} = \text{clip}\big(5 \cdot \hat{y}_{u,c},\ 1,\ 5\big)$.

## 4. Cơ chế huấn luyện & Lấy mẫu âm có trọng số

Mô hình được huấn luyện end-to-end trên toàn bộ các tương tác quan sát $(u, c, s_{u,c}, t_{u,c})$ trong tập huấn luyện mà **không lọc bỏ đánh giá thấp**:

1. **Che mục tiêu (Target Masking):** Loại bỏ quán đích $c$ khỏi lịch sử đầu vào $\mathcal{H}_u \setminus \{c\}$ ở cả `Time-Aware User Encoder` lẫn `Geo-Aware Item Re-Encoder` nhằm tránh rò rỉ nhãn và tránh khoảng cách bằng $0$ tới chính quán đích.

2. **Chuẩn hóa nhãn quan sát:** Đặt $y_{\text{obs}} = s_{u,c} / 5 \in \{0.2, 0.4, 0.6, 0.8, 1.0\}$ để giữ nguyên khoảng cách đều giữa 5 mức sao và tách biệt quán đã ghé (kể cả 1★) với quán chưa ghé ($0.0$).

3. **Lấy mẫu âm (Negative Sampling):** Chọn ngẫu nhiên $K$ quán chưa xuất hiện trong lịch sử của $u$: $\mathcal{N}_{u,c} = \{n_1, \dots, n_K\} \subset \mathcal{I} \setminus \mathcal{H}_u$, gán nhãn $y_{\text{neg}} = 0.0$.

4. **Tính lại vector cho** $1 + K$ **quán và tối ưu hàm mất mát:** Chạy `Geo-Aware Item Re-Encoder` cho đúng 1 quán đích $c$ và $K$ quán âm để thu được $r_c^{\text{geo}}, r_{n_1}^{\text{geo}}, \dots, r_{n_K}^{\text{geo}}$, sau đó tối ưu:
   

   $$
   \mathcal{L}(u, c) = \ell\big(\hat{y}_{u,c},\ y_{\text{obs}}\big) + \frac{\alpha}{K} \sum_{k=1}^{K} \ell\big(\hat{y}_{u, n_k},\ 0\big) + \lambda \Vert{}\Theta\Vert{}_2^2
   $$

   
   trong đó $\ell$ là Binary Cross-Entropy (BCE) hoặc MSE, và $\lambda$ là hệ số điều chuẩn $L_2$.

Quá trình lan truyền ngược đồng thời cập nhật trọng số dùng chung của `Base Item Encoder`, `Time-Aware User Encoder`, `Rating Embedding`, `Geo-Aware Item Re-Encoder` (bao gồm hệ số khoảng cách $\gamma$) và các bias. Vì mỗi bước huấn luyện chỉ cần tính lại $r_i^{\text{geo}}$ cho $1 + K$ quán, chi phí huấn luyện giữ ở mức nhẹ.

## 5. Quy trình suy luận 2 tầng & Độ phức tạp

Sau khi huấn luyện xong, hệ thống chạy `Base Item Encoder` một lần duy nhất để lưu sẵn ma trận $R \in \mathbb{R}^{N \times d}$ và vector bias $b \in \mathbb{R}^N$. Với từng bài toán đánh giá:

* **Đánh giá dự đoán Rating (RMSE/MAE):** Tính $u$ từ `Time-Aware User Encoder` và chạy trực tiếp `Geo-Aware Item Re-Encoder` cho đúng các cặp $(u, c)$ trong tập kiểm tra để dự đoán $\hat{r}_{u,c}$.

* **Đánh giá xếp hạng Top-K (2 tầng Retrieve** $\rightarrow$ **Rerank):** Do $r_c^{\text{geo}}$ phụ thuộc vào từng cặp $(u, c)$, việc tính trực tiếp trên toàn bộ $N$ nhà hàng tốn kém khi $N$ lớn. Thay vào đó, suy luận thực hiện qua 2 tầng:

  1. **Tầng 1 (Retrieval nhanh):** Chấm điểm sơ bộ toàn bộ $N$ nhà hàng bằng một phép nhân ma trận $\hat{Y}^{(1)} = \sigma\big(U R^T + \mathbf{1}_B b^T + b_0\big)$, che các quán đã có trong lịch sử và lọc ra **Top-**$M$ quán ứng viên tiềm năng nhất (ví dụ $M = 200$).

  2. **Tầng 2 (Geo Rerank):** Chạy `Geo-Aware Item Re-Encoder` cho đúng $M$ ứng viên đã lọc để thu được $r_c^{\text{geo}}$, tính điểm cuối $\hat{y}_{u,c} = \sigma\big(u^T r_c^{\text{geo}} + b_c + b_0\big)$ và trích xuất Top-K.

**Độ phức tạp suy luận** cho mỗi lô $B$ người dùng là $\mathcal{O}\big(B \cdot (L^2 d + N \cdot d + M \cdot L \cdot d)\big)$. Khi $M \ll N$ (chẳng hạn $M = 200$ so với $N \approx 12{,}000$), tốc độ suy luận toàn tập giảm hàng chục lần so với chạy Geo Attention vét cạn mà vẫn bảo toàn độ chính xác ở vùng Top-K.

## 6. Siêu tham số chính

| Siêu tham số | Khoảng giá trị đề xuất | Vai trò | 
| ----- | ----- | ----- | 
| Text Encoder | `all-MiniLM-L6-v2` (384d, đóng băng) | Trích xuất trước biểu diễn ngữ nghĩa review/tip cho từng nhà hàng | 
| $d$ (embedding dim) | $64$ hoặc $128$ | Độ giàu biểu diễn của vector quán và người dùng | 
| $H$ (số đầu MHSA) | $4$ (chia hết $d$) | Số không gian con học quan hệ giữa các quán trong lịch sử | 
| $L$ (độ dài lịch sử tối đa) | $20$ – $30$ | Cân bằng độ phủ lịch sử và chi phí chú ý | 
| $H_t$ (chu kỳ bán rã thời gian) | $180$ hoặc $365$ (ngày) | Tốc độ giảm trọng số của các tương tác cũ trong `User Encoder` | 
| $\gamma$ (hệ số địa lý) | Khởi tạo $1.0$ (học end-to-end) | Độ nhạy của `Geo Attention` theo khoảng cách $\log(1 + d)$ | 
| $K$ (số mẫu âm) | $4$ hoặc $8$ | Độ mạnh của tín hiệu phân tách quán chưa ghé | 
| $\alpha$ (trọng số nhánh âm) | $0.0,\ 0.2,\ 0.5,\ 1.0$ | Điều chỉnh đánh đổi giữa RMSE/MAE và NDCG@K/Recall@K | 
| $M$ (kích thước tập Retrieval) | $200$ – $500$ | Số quán ứng viên đưa vào tầng `Geo Rerank` khi đánh giá Top-K | 
| Hàm loss $\ell$ | BCE hoặc MSE | BCE ổn định gradient với đầu ra `sigmoid`; MSE bám sát RMSE | 
