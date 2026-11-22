# Kết quả thực nghiệm

> Sinh tự động bởi `python -m recsys.experiments.run` (kết quả gốc: `experiments/results/test_main.csv`).

Giao thức (D4): huấn luyện trên mọi tương tác trước 2019-07-01; đánh giá trên 2019-07-01 – 2020-01-01.
Xếp hạng trên toàn bộ 12,216 quán của tập huấn luyện (không lấy mẫu negative); quán user đã
đánh giá trước đó bị loại khỏi danh sách; relevant = review ≥ 4★ trong giai đoạn test.
Số user được đánh giá: 11,774 (trong đó 6,271 user lạnh có ≤ 4 tương tác),
23,246 cặp relevant.

Gợi ý dựa trên tri thức không có trong bảng: thuật toán này trả lời theo yêu cầu (ràng buộc) người dùng nhập
vào chứ không dựa trên lịch sử, nên không đánh giá được theo giao thức này.

| model                                       |   ndcg@10 |   precision@10 |   recall@10 |   recall@20 |   hr@10 |   map@10 |     rmse |      mae |   ndcg@10_cold |   ndcg@10_warm |   coverage@10 |   novelty@10 |   ild@10 |   seconds |
|:--------------------------------------------|----------:|---------------:|------------:|------------:|--------:|---------:|---------:|---------:|---------------:|---------------:|--------------:|-------------:|---------:|----------:|
| ALS không-thời gian (ST-ALS)                |    0.0253 |         0.0089 |      0.0442 |      0.0767 |  0.0815 |   0.0150 | nan      | nan      |         0.0224 |         0.0286 |        0.3784 |      10.1393 |   0.8977 |  106.3445 |
| ALS (fold-in, không thời gian/vị trí)       |    0.0252 |         0.0084 |      0.0436 |      0.0735 |  0.0764 |   0.0154 | nan      | nan      |         0.0233 |         0.0274 |        0.3472 |      10.1021 |   0.8977 |   31.6771 |
| Lọc cộng tác nâng cao (ALS)                 |    0.0251 |         0.0085 |      0.0435 |      0.0733 |  0.0765 |   0.0153 | nan      | nan      |         0.0232 |         0.0273 |        0.3465 |      10.0931 |   0.8977 |    3.2805 |
| LightGCN không-thời gian (ST-LightGCN)      |    0.0229 |         0.0080 |      0.0386 |      0.0633 |  0.0715 |   0.0139 | nan      | nan      |         0.0209 |         0.0252 |        0.4312 |       9.5161 |   0.9136 |   87.5847 |
| Lọc cộng tác cơ bản (Item-kNN)              |    0.0211 |         0.0076 |      0.0351 |      0.0564 |  0.0681 |   0.0126 | nan      | nan      |         0.0184 |         0.0242 |        0.6753 |      10.0608 |   0.8934 |    2.7566 |
| LightGCN (vector quán + fold-in trung bình) |    0.0203 |         0.0072 |      0.0339 |      0.0562 |  0.0648 |   0.0122 | nan      | nan      |         0.0186 |         0.0223 |        0.3147 |       9.1950 |   0.9133 |    7.5124 |
| HFT không-thời gian (ST-HFT)                |    0.0116 |         0.0035 |      0.0213 |      0.0349 |  0.0340 |   0.0073 |   1.3740 |   1.0635 |         0.0155 |         0.0073 |        0.4290 |      10.6750 |   0.9215 |   83.6168 |
| Phổ biến nhất (baseline)                    |    0.0097 |         0.0040 |      0.0163 |      0.0270 |  0.0350 |   0.0055 | nan      | nan      |         0.0101 |         0.0092 |        0.0025 |       6.7531 |   0.9179 |    1.8405 |
| Dựa trên nội dung                           |    0.0069 |         0.0022 |      0.0118 |      0.0201 |  0.0212 |   0.0043 | nan      | nan      |         0.0068 |         0.0069 |        0.6899 |      11.5697 |   0.6569 |  208.8290 |

RMSE/MAE chỉ có ở các mô hình dự đoán số sao (ST-HFT); các mô hình còn lại xếp hạng theo điểm không phải số sao.
RMSE của ST-HFT cao hơn mô hình chỉ có bias vì trọng số tin cậy c = 1 + α·|r − pivot| ưu tiên xếp hạng và đẩy dự
đoán ra hai cực; xem dòng "HFT (MSE không trọng số)" của bảng ablation để biết RMSE của HFT thuần.

Cách đọc các dòng không-thời-gian: ALS chấm điểm bằng vector người dùng đã huấn luyện, còn ST-ALS luôn tính lại vector
người dùng bằng fold-in, nên ST-ALS phải so với dòng "ALS (fold-in, không thời gian/vị trí)" (cùng vector quán, cùng
fold-in, chỉ khác trọng số thời gian + KDE vị trí). Tương tự, dòng LightGCN là vector quán của đồ thị cộng với vector
người dùng là trung bình có chuẩn hoá của các quán đã thích (fold-in, không phải vector người dùng học qua lan truyền
như LightGCN gốc, He et al. 2020), không dùng số sao, thời gian và vị trí; ST-LightGCN thêm cả ba. Cả ba mô hình
ST trộn điểm dạng (1 − β)·z(điểm ưa thích) + β·z(log KDE) với cùng β.

Bảng Ablation của ST-HFT, mỗi dòng thêm đúng một thành phần so với dòng trước (cùng giao thức; RMSE/MAE trên các review ở giai đoạn test của user đã biết, dự đoán kẹp trong [1, 5]):

| model                               |   ndcg@10 |   recall@10 |   recall@20 |   map@10 |   rmse |    mae |   novelty@10 |   ild@10 |
|:------------------------------------|----------:|------------:|------------:|---------:|-------:|-------:|-------------:|---------:|
| HFT (MSE không trọng số)            |    0.0034 |      0.0054 |      0.0102 |   0.0020 | 1.2789 | 1.0114 |       9.6269 |   0.9171 |
| HFT + trọng số tin cậy              |    0.0018 |      0.0033 |      0.0058 |   0.0010 | 1.4204 | 1.0917 |      10.7019 |   0.9096 |
| HFT + trọng số tin cậy + Time-Decay |    0.0033 |      0.0060 |      0.0100 |   0.0019 | 1.3740 | 1.0635 |      10.1101 |   0.9103 |
| ST-HFT (đầy đủ, + KDE 2D)           |    0.0116 |      0.0213 |      0.0349 |   0.0073 | 1.3740 | 1.0635 |      10.6750 |   0.9215 |

Kiểm định ý nghĩa: paired bootstrap 1000 lần (lấy mẫu lại user, seed cố định) trên hiệu NDCG@10 theo từng user; khoảng tin cậy 95% theo phân vị, p hai phía:

| model                                  | baseline                                    |   Δ ndcg@10 |   CI 95% dưới |   CI 95% trên |   p (hai phía) |
|:---------------------------------------|:--------------------------------------------|------------:|--------------:|--------------:|---------------:|
| ALS không-thời gian (ST-ALS)           | ALS (fold-in, không thời gian/vị trí)       |      0.0000 |       -0.0009 |        0.0010 |         0.9610 |
| LightGCN không-thời gian (ST-LightGCN) | LightGCN (vector quán + fold-in trung bình) |      0.0026 |        0.0014 |        0.0038 |         0.0020 |
| HFT không-thời gian (ST-HFT)           | HFT (MSE không trọng số)                    |      0.0082 |        0.0067 |        0.0098 |         0.0020 |
| Lọc cộng tác nâng cao (ALS)            | Phổ biến nhất (baseline)                    |      0.0154 |        0.0133 |        0.0177 |         0.0020 |

Siêu tham số:

- **Phổ biến nhất (baseline)**: `{}`
- **Lọc cộng tác cơ bản (Item-kNN)**: `{"k": 200, "shrink": 10, "similarity": "cosine"}`
- **Lọc cộng tác nâng cao (ALS)**: `{"factors": 256, "alpha": 20, "reg": 0.05}`
- **Dựa trên nội dung**: `{"weights": {"text": 1.0}}`
- **HFT không-thời gian (ST-HFT)**: `{"K": 16, "half_life_days": 365.0, "lambda_text": 0.1, "kde_bandwidth_km": 1.5, "beta_geo": 0.25, "alpha": 15.0, "pivot": 3.0, "reg": 5.0, "vocab_size": 8000, "max_tokens": 300, "n_rounds": 4, "lbfgs_iter": 150}`
- **ALS không-thời gian (ST-ALS)**: `{"factors": 256, "alpha": 20, "reg": 0.05, "iterations": 20, "half_life_days": 365.0, "kde_bandwidth_km": 1.5, "beta_geo": 0.25}`
- **LightGCN không-thời gian (ST-LightGCN)**: `{"dim": 64, "layers": 3, "epochs": 30, "batch_size": 32768, "lr": 0.01, "reg": 0.0001, "half_life_days": 365.0, "kde_bandwidth_km": 1.5, "beta_geo": 0.25}`
