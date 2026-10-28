# Kết quả thực nghiệm

> Sinh tự động bởi `python -m recsys.experiments.run` (kết quả gốc: `experiments/results/test_main.csv`).

Giao thức (D4): huấn luyện trên mọi tương tác trước 2019-07-01; đánh giá trên 2019-07-01 – 2020-01-01.
Xếp hạng trên toàn bộ 12,216 quán của tập huấn luyện (không lấy mẫu negative); quán user đã
đánh giá trước đó bị loại khỏi danh sách; relevant = review ≥ 4★ trong giai đoạn test.
Số user được đánh giá: 11,774 (trong đó 6,271 user lạnh có ≤ 4 tương tác),
23,246 cặp relevant.

Gợi ý dựa trên tri thức không có trong bảng: thuật toán này trả lời theo yêu cầu (ràng buộc) người dùng nhập
vào chứ không dựa trên lịch sử, nên không đánh giá được theo giao thức này.

| model                          |   ndcg@10 |   recall@10 |   recall@20 |   hr@10 |   map@10 |   ndcg@10_cold |   ndcg@10_warm |   coverage@10 |   novelty@10 |   ild@10 |   seconds |
|:-------------------------------|----------:|------------:|------------:|--------:|---------:|---------------:|---------------:|--------------:|-------------:|---------:|----------:|
| Lọc cộng tác nâng cao (ALS)    |    0.0251 |      0.0434 |      0.0731 |  0.0762 |   0.0153 |         0.0232 |         0.0272 |        0.3465 |      10.0932 |   0.8977 |    2.1617 |
| Lọc cộng tác cơ bản (Item-kNN) |    0.0211 |      0.0351 |      0.0564 |  0.0681 |   0.0126 |         0.0184 |         0.0242 |        0.6753 |      10.0608 |   0.8934 |    1.7807 |
| Dựa trên nội dung              |    0.0068 |      0.0116 |      0.0200 |  0.0206 |   0.0043 |         0.0068 |         0.0069 |        0.6890 |      11.5724 |   0.6571 |  115.4536 |

Siêu tham số:

- **Lọc cộng tác cơ bản (Item-kNN)**: `{"k": 200, "shrink": 10, "similarity": "cosine"}`
- **Lọc cộng tác nâng cao (ALS)**: `{"factors": 256, "alpha": 20, "reg": 0.05}`
- **Dựa trên nội dung**: `{"weights": {"text": 1.0}}`
