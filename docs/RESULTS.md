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
| ALS không-thời gian (ST-ALS)                |    0.0253 |         0.0089 |      0.0443 |      0.0765 |  0.0815 |   0.0150 | nan      | nan      |         0.0224 |         0.0287 |        0.3783 |      10.1393 |   0.8654 |   49.8806 |
| LightGCN không-thời gian (ST-LightGCN)      |    0.0229 |         0.0080 |      0.0386 |      0.0633 |  0.0715 |   0.0139 | nan      | nan      |         0.0209 |         0.0252 |        0.4312 |       9.5161 |   0.8807 |   44.7806 |
| LightGCN (vector quán + fold-in trung bình) |    0.0203 |         0.0072 |      0.0339 |      0.0562 |  0.0648 |   0.0122 | nan      | nan      |         0.0186 |         0.0223 |        0.3147 |       9.1950 |   0.8785 |    5.6379 |
| HFT không-thời gian (ST-HFT)                |    0.0117 |         0.0035 |      0.0215 |      0.0350 |  0.0340 |   0.0073 |   1.3743 |   1.0635 |         0.0155 |         0.0074 |        0.4298 |      10.6846 |   0.8963 |   41.5449 |
| Phổ biến nhất (baseline)                    |    0.0097 |         0.0040 |      0.0163 |      0.0270 |  0.0350 |   0.0055 | nan      | nan      |         0.0101 |         0.0092 |        0.0025 |       6.7531 |   0.8820 |    1.1578 |

RMSE/MAE chỉ có ở các mô hình dự đoán số sao (ST-HFT); các mô hình còn lại xếp hạng theo điểm không phải số sao.
RMSE của ST-HFT cao hơn mô hình chỉ có bias vì trọng số tin cậy c = 1 + α·|r − pivot| ưu tiên xếp hạng và đẩy dự
đoán ra hai cực; xem dòng "HFT (MSE không trọng số)" của bảng ablation để biết RMSE của HFT thuần.

Cách đọc các dòng không-thời-gian: ST-ALS dùng vector quán của ALS trên phản hồi ẩn và luôn tính vector người dùng
bằng fold-in có trọng số thời gian. Dòng LightGCN là vector quán của đồ thị cộng với vector
người dùng là trung bình có chuẩn hoá của các quán đã thích (fold-in, không phải vector người dùng học qua lan truyền
như LightGCN gốc, He et al. 2020), không dùng số sao, thời gian và vị trí; ST-LightGCN thêm cả ba. Cả ba mô hình
ST trộn điểm dạng (1 − β)·z(điểm ưa thích) + β·z(log KDE) với cùng β.

Bảng Ablation của ST-HFT, mỗi dòng thêm đúng một thành phần so với dòng trước (cùng giao thức; RMSE/MAE trên các review ở giai đoạn test của user đã biết, dự đoán kẹp trong [1, 5]):

| model                               |   ndcg@10 |   recall@10 |   recall@20 |   map@10 |   rmse |    mae |   novelty@10 |   ild@10 |
|:------------------------------------|----------:|------------:|------------:|---------:|-------:|-------:|-------------:|---------:|
| HFT (MSE không trọng số)            |    0.0034 |      0.0052 |      0.0103 |   0.0020 | 1.2790 | 1.0116 |       9.5998 |   0.8854 |
| HFT + trọng số tin cậy              |    0.0017 |      0.0033 |      0.0054 |   0.0010 | 1.4199 | 1.0918 |      10.7048 |   0.8895 |
| HFT + trọng số tin cậy + Time-Decay |    0.0033 |      0.0057 |      0.0100 |   0.0018 | 1.3743 | 1.0635 |      10.1209 |   0.8806 |
| ST-HFT (đầy đủ, + KDE 2D)           |    0.0117 |      0.0215 |      0.0350 |   0.0073 | 1.3743 | 1.0635 |      10.6846 |   0.8963 |

Kiểm định ý nghĩa: paired bootstrap 1000 lần (lấy mẫu lại user, seed cố định) trên hiệu NDCG@10 theo từng user; khoảng tin cậy 95% theo phân vị, p hai phía:

| model                                  | baseline                                    |   Δ ndcg@10 |   CI 95% dưới |   CI 95% trên |   p (hai phía) |
|:---------------------------------------|:--------------------------------------------|------------:|--------------:|--------------:|---------------:|
| LightGCN không-thời gian (ST-LightGCN) | LightGCN (vector quán + fold-in trung bình) |      0.0026 |        0.0014 |        0.0038 |         0.0020 |
| HFT không-thời gian (ST-HFT)           | HFT (MSE không trọng số)                    |      0.0083 |        0.0068 |        0.0099 |         0.0020 |
| ALS không-thời gian (ST-ALS)           | Phổ biến nhất (baseline)                    |      0.0156 |        0.0134 |        0.0178 |         0.0020 |

Siêu tham số:

- **Phổ biến nhất (baseline)**: `{}`
- **HFT không-thời gian (ST-HFT)**: `{"K": 16, "half_life_days": 365.0, "lambda_text": 0.1, "kde_bandwidth_km": 1.5, "beta_geo": 0.25, "alpha": 15.0, "pivot": 3.0, "reg": 5.0, "vocab_size": 8000, "max_tokens": 300, "n_rounds": 4, "lbfgs_iter": 150}`
- **ALS không-thời gian (ST-ALS)**: `{"factors": 256, "alpha": 20, "reg": 0.05, "iterations": 20, "half_life_days": 365.0, "kde_bandwidth_km": 1.5, "beta_geo": 0.25}`
- **LightGCN không-thời gian (ST-LightGCN)**: `{"dim": 64, "layers": 3, "epochs": 30, "batch_size": 32768, "lr": 0.01, "reg": 0.0001, "half_life_days": 365.0, "kde_bandwidth_km": 1.5, "beta_geo": 0.25}`
