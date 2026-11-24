# Kết quả thực nghiệm

> Sinh tự động bởi `python -m recsys.experiments.run` (kết quả gốc: `experiments/results/test_main.csv`).

Giao thức (D4): huấn luyện trên mọi tương tác trước 2019-07-01; đánh giá trên 2019-07-01 – 2020-01-01.
Xếp hạng trên toàn bộ 12,216 quán của tập huấn luyện (không lấy mẫu negative); quán user đã
đánh giá trước đó bị loại khỏi danh sách; relevant = review ≥ 4★ trong giai đoạn test.
Số user được đánh giá: 11,774 (trong đó 6,271 user lạnh có ≤ 4 tương tác),
23,246 cặp relevant.

Gợi ý dựa trên tri thức thuần (PP 1) không có trong bảng: thuật toán này trả lời theo yêu cầu (ràng buộc) người
dùng nhập vào chứ không dựa trên lịch sử, nên không đánh giá được theo giao thức này. Ba bản lai (PP 2–4) dùng bộ lọc
tri thức đó rồi xếp hạng bằng mô hình; bảng dưới đo riêng bước xếp hạng, trên toàn bộ quán (không có bộ lọc).

| model                             |   ndcg@10 |   precision@10 |   recall@10 |   recall@20 |   hr@10 |   map@10 |     rmse |      mae |   ndcg@10_cold |   ndcg@10_warm |   coverage@10 |   novelty@10 |   ild@10 |   seconds |
|:----------------------------------|----------:|---------------:|------------:|------------:|--------:|---------:|---------:|---------:|---------------:|---------------:|--------------:|-------------:|---------:|----------:|
| Phổ biến nhất (baseline)          |    0.0097 |         0.0040 |      0.0163 |      0.0270 |  0.0350 |   0.0055 | nan      | nan      |         0.0101 |         0.0092 |        0.0025 |       6.7531 |   0.8820 |    1.3328 |
| Lọc cộng tác Item-kNN (PP 2)      |    0.0211 |         0.0076 |      0.0351 |      0.0564 |  0.0681 |   0.0126 | nan      | nan      |         0.0184 |         0.0242 |        0.6753 |      10.0608 |   0.8537 |    1.9880 |
| HFT thuần (PP 3)                  |    0.0034 |         0.0013 |      0.0052 |      0.0103 |  0.0123 |   0.0020 |   1.2790 |   1.0116 |         0.0027 |         0.0042 |        0.1159 |       9.5998 |   0.8854 |    6.2581 |
| HFT không-thời gian ST-HFT (PP 4) |    0.0117 |         0.0035 |      0.0215 |      0.0350 |  0.0340 |   0.0073 |   1.3743 |   1.0635 |         0.0155 |         0.0074 |        0.4298 |      10.6846 |   0.8963 |   45.5101 |

RMSE/MAE chỉ có ở các mô hình dự đoán số sao (HFT, ST-HFT); Phổ biến nhất và Item-kNN xếp hạng theo điểm không phải
số sao. RMSE của ST-HFT cao hơn HFT thuần vì trọng số tin cậy c = 1 + α·|r − pivot| ưu tiên xếp hạng và đẩy dự đoán
ra hai cực.

Cách đọc theo trục tiến hoá (mỗi phương pháp thay bước xếp hạng của phương pháp trước; bộ lọc tri thức giống nhau ở
cả ba bản lai nên không đổi kết quả của bảng này):

- **Item-kNN so với Phổ biến nhất**: NDCG@10 cao hơn (0.0211 so với 0.0097); cá nhân hoá theo lịch sử thay cho một danh sách chung (coverage@10 0.675 so với 0.003).
- **HFT so với Item-kNN**: NDCG@10 thấp hơn (0.0034 so với 0.0211). HFT tối ưu sai số số sao (RMSE 1.279) chứ không tối ưu thứ hạng, nên điểm xếp hạng không chắc tăng; cái HFT thêm vào là thông tin từ review (chủ đề giải thích được từng gợi ý) và dự đoán số sao.
- **ST-HFT so với HFT**: NDCG@10 cao hơn (0.0117 so với 0.0034); bảng ablation bên dưới tách phần đóng góp của trọng số tin cậy, Time-Decay và KDE 2D.
- **ST-HFT so với Item-kNN**: NDCG@10 thấp hơn (0.0117 so với 0.0211); user lạnh thấp hơn (0.0155 so với 0.0184), user ấm thấp hơn (0.0074 so với 0.0242).

Bảng Ablation của ST-HFT, mỗi dòng thêm đúng một thành phần so với dòng trước (cùng giao thức; RMSE/MAE trên các review ở giai đoạn test của user đã biết, dự đoán kẹp trong [1, 5]):

| model                               |   ndcg@10 |   recall@10 |   recall@20 |   map@10 |   rmse |    mae |   novelty@10 |   ild@10 |
|:------------------------------------|----------:|------------:|------------:|---------:|-------:|-------:|-------------:|---------:|
| HFT thuần (MSE không trọng số)      |    0.0034 |      0.0052 |      0.0103 |   0.0020 | 1.2790 | 1.0116 |       9.5998 |   0.8854 |
| HFT + trọng số tin cậy              |    0.0017 |      0.0033 |      0.0054 |   0.0010 | 1.4199 | 1.0918 |      10.7048 |   0.8895 |
| HFT + trọng số tin cậy + Time-Decay |    0.0033 |      0.0057 |      0.0100 |   0.0018 | 1.3743 | 1.0635 |      10.1209 |   0.8806 |
| ST-HFT (đầy đủ, + KDE 2D)           |    0.0117 |      0.0215 |      0.0350 |   0.0073 | 1.3743 | 1.0635 |      10.6846 |   0.8963 |

Kiểm định ý nghĩa: paired bootstrap 1000 lần (lấy mẫu lại user, seed cố định) trên hiệu NDCG@10 theo từng user; khoảng tin cậy 95% theo phân vị, p hai phía:

| model                             | baseline                     |   Δ ndcg@10 |   CI 95% dưới |   CI 95% trên |   p (hai phía) |
|:----------------------------------|:-----------------------------|------------:|--------------:|--------------:|---------------:|
| Lọc cộng tác Item-kNN (PP 2)      | Phổ biến nhất (baseline)     |      0.0114 |        0.0094 |        0.0134 |         0.0020 |
| HFT thuần (PP 3)                  | Lọc cộng tác Item-kNN (PP 2) |     -0.0178 |       -0.0196 |       -0.0159 |         0.0020 |
| HFT không-thời gian ST-HFT (PP 4) | HFT thuần (PP 3)             |      0.0083 |        0.0068 |        0.0099 |         0.0020 |
| HFT không-thời gian ST-HFT (PP 4) | Lọc cộng tác Item-kNN (PP 2) |     -0.0095 |       -0.0115 |       -0.0073 |         0.0020 |

Siêu tham số:

- **Phổ biến nhất (baseline)**: `{}`
- **Lọc cộng tác Item-kNN (PP 2)**: `{"k": 200, "shrink": 10.0, "similarity": "cosine"}`
- **HFT thuần (PP 3)**: `{"K": 16, "lambda_text": 0.1, "reg": 5.0, "vocab_size": 8000, "max_tokens": 300, "n_rounds": 4, "lbfgs_iter": 150}`
- **HFT không-thời gian ST-HFT (PP 4)**: `{"K": 16, "lambda_text": 0.1, "reg": 5.0, "vocab_size": 8000, "max_tokens": 300, "n_rounds": 4, "lbfgs_iter": 150, "half_life_days": 365.0, "kde_bandwidth_km": 1.5, "beta_geo": 0.25, "alpha": 15.0, "pivot": 3.0}`
