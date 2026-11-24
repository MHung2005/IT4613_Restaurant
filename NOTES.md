# Notes

- Người học muốn: trực giác → công thức → đúng file/hàm trong repo. Mục tiêu là bảo vệ đồ án, nên mỗi bài nên có "câu hỏi hội đồng có thể hỏi".
- Dạy bằng tiếng Việt, giữ thuật ngữ tiếng Anh trong ngoặc.
- Quy ước từ ngữ (người học yêu cầu): "đánh giá" = phần số (số sao + ngày, rating); "review" = chỉ phần văn bản. Evaluation gọi là "thực nghiệm offline", không gọi "đánh giá". Áp dụng cho mọi bài sau.
- Lộ trình dự kiến (điều chỉnh theo learning records):
  1. Khung chung không–thời gian: decay, KDE, trộn z-score (bài 0001)
  2. Đầu vào của các phương pháp (bài 0002, người học yêu cầu học trước các phương pháp): 4 bảng, trục thời gian, `make_split`, bảng "ai ăn gì", biểu diễn, `history_timed`
  3. Gợi ý dựa trên tri thức (bài 0003, người học yêu cầu học trước ST-ALS, theo 3 khía cạnh huấn luyện / thực nghiệm offline / gợi ý online): không tham số học, không có trong RESULTS.md, ràng buộc 3 giá trị, MAUT, nới lỏng tối thiểu, critiquing, lai trong `RecService`
  4. ST-ALS: ALS phản hồi ẩn, độ tin cậy, fold-in đóng
  5. ST-LightGCN: đồ thị, chuẩn hoá đối xứng, BPR, Adam, gradient qua lan truyền tuyến tính
  6. ST-HFT: MF có bias + chủ đề, stochastic EM, L-BFGS-B, kappa, khởi tạo LDA
  7. Đánh giá: full ranking, NDCG/Recall/MAP, cold/warm, novelty/coverage/ILD, paired bootstrap; đọc RESULTS.md
- Người học hay hỏi theo khung 3 khía cạnh "huấn luyện / thực nghiệm offline / gợi ý online": dùng khung này khi dạy các mô hình ST (bài 0004+).
- Chưa biết: ngày bảo vệ; người học tự viết phần nào của code.
- Các file dạy học (MISSION.md, NOTES.md, RESOURCES.md, lessons/, reference/, assets/) nằm ở gốc repo — chưa thêm vào .gitignore.
