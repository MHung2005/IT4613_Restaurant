# Mission

## Why

Bảo vệ đồ án môn Hệ gợi ý (IT4613, SOICT–HUST): hệ gợi ý nhà hàng vùng Philadelphia trên Yelp Open Dataset.
Trước hội đồng, người học cần giải thích được *bản chất* của từng phương pháp trong repo, không chỉ đọc lại slide:
trực giác → công thức (biểu diễn, hàm dự đoán, hàm loss, thuật toán tối ưu) → đúng file/hàm trong code,
cùng luồng dữ liệu và độ đo đánh giá, và trả lời được câu hỏi vặn ("tại sao chọn X mà không phải Y?").

## What success looks like

- Vẽ lại trên bảng luồng: Yelp JSON → 4 bảng parquet → chia theo thời gian (cutoff 2019-07-01) → mô hình → xếp hạng → NDCG/Recall.
- Với mỗi mô hình ST-HFT, ST-ALS, ST-LightGCN: viết ra hàm dự đoán, hàm loss, cách tối ưu (L-BFGS + stochastic EM, ALS đóng, BPR + Adam), cách fold-in người dùng mới, và chỉ đúng hàm trong `recsys/models/`.
- Giải thích phần dùng chung: time-decay, KDE 2D, trộn z-score với β.
- Giải thích bộ gợi ý dựa trên tri thức (ràng buộc, nới lỏng tối thiểu, MAUT, critiquing).
- Đọc và bảo vệ được bảng kết quả `docs/RESULTS.md` (ablation, bootstrap, cold/warm).

## Constraints

- Ngôn ngữ: tiếng Việt; thuật ngữ kèm tiếng Anh.
- Thời gian bảo vệ: chưa rõ (cần hỏi người học).
