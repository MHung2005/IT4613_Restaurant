---
name: soict-recsys-pptx-slides
description: >
  Phân tích mã nguồn dự án Hệ gợi ý (Recommender Systems - SOICT HUST) để rút trích tư duy thuật toán, logic xử lý dữ liệu và kiến trúc hệ thống, sau đó xuất file thuyết trình PowerPoint (.pptx). Tuyệt đối không đưa chi tiết lập trình vụn vặt lên slide.
---

# SOICT HUST — Logic-First Codebase-to-PPTX Skill 
Skill này biến mã nguồn dự án **Hệ gợi ý (Recommender Systems — SOICT, Đại học Bách khoa Hà Nội)** thành bộ slide bảo vệ đồ án **`.pptx`** (20-30 slide, thời lượng 20-25 phút) chuẩn mực học thuật.

**Nguyên lý tối thượng:** Giảng viên chấm đồ án **không đọc code** — giảng viên chỉ đánh giá **tư duy phân tích bài toán, logic xử lý dữ liệu, cơ chế hoạt động của thuật toán và tính thuyết phục của thực nghiệm**. Mã nguồn chỉ đóng vai trò là *nguồn kiểm chứng sự thật (ground-truth)* để AI hiểu hệ thống làm gì, tuyệt đối không phải nội dung để trưng bày lên slide.

---

## 1. Quy tắc "Không Code — Chỉ Logic" (Bắt buộc tuân thủ)

1. **Danh sách đen cấm xuất hiện trên Slide (Forbidden Artifacts):**
   - **CẤM** đưa đoạn mã nguồn (`Python`, `SQL`, `JS`, `JSON`...) lên slide.
   - **CẤM** nhắc đến tên tệp tin hoặc đường dẫn thư mục (`train.py`, `preprocess.ipynb`, `src/models/...`).
   - **CẤM** dùng tên biến, tên hàm hoặc tên lớp theo cú pháp lập trình (`df_filtered`, `calc_bpr_loss()`, `user_emb_matrix`).
   - **CẤM** liệt kê các thư viện lập trình phụ trợ hiển nhiên (`pandas`, `numpy`, `scikit-learn`, `tqdm`, `os`, `pickle`).
   - **CẤM** nhồi nhét siêu tham số kỹ thuật vụn vặt (`random_seed=42`, `num_workers=4`, `pin_memory=True`, `batch_size`, `learning_rate`...) vào nội dung chính của slide (nếu cần, chỉ để 1 dòng chú thích nhỏ hoặc đưa vào *Speaker Notes*).

2. **Bảng quy đổi bắt buộc: Từ Mã nguồn $\rightarrow$ Ngôn ngữ Tư duy Bài toán:**

| AI đọc thấy trong Code | ❌ Cách viết bị cấm (Tư duy thợ code) | ✅ Cách viết bắt buộc (Tư duy giải quyết vấn đề) |
| :--- | :--- | :--- |
| `df.groupby('uid').filter(lambda x: len(x) >= 5)` | *"Dùng hàm `groupby` và `filter` của `pandas` để lọc `len(x) >= 5`."* | *"Áp dụng lọc 5-core để loại bỏ tương tác nhiễu và đảm bảo đủ tín hiệu học biểu diễn."* |
| `train_test_split` sắp xếp theo `timestamp` | *"Sort cột `timestamp` rồi cắt 80/10/10 bằng hàm `split_data()`."* | *"Chia tập theo trình tự thời gian (Temporal Split) nhằm mô phỏng thực tế và ngăn rò rỉ dữ liệu tương lai."* |
| `LightGCN` + `BPRLoss` với `neg_samples=1` | *"Khởi tạo class `LightGCN`, lấy mẫu 1 negative và tối ưu bằng `BPRLoss`."* | *"Mô hình hóa quan hệ User–Item qua đồ thị hai phía; tối ưu xếp hạng cặp (BPR) để đẩy vật phẩm quan tâm lên trên."* |
| `faiss.IndexFlatIP` trong `api/recommend.py` | *"Load file `.index` bằng thư viện `faiss` trong file `recommend.py`."* | *"Tách pha tính toán: Lưu trữ trước Vector Embedding và truy vấn tương đồng nhanh để đảm bảo độ trễ thấp."* |

3. **Công thức 3 bước cho mọi slide kỹ thuật:**
   Mỗi ý trình bày về tiền xử lý, mô hình hoặc hệ thống phải trả lời trọn vẹn mạch logic:
   > **[Vấn đề / Thách thức của dữ liệu]** $\rightarrow$ **[Cơ chế / Thuật toán giải quyết]** $\rightarrow$ **[Ý nghĩa / Hiệu quả mang lại]**

---

## 2. Quy trình 4 bước thực hiện

### Bước 1: Đọc hiểu mã nguồn & Rút trích Logic (4 tầng)

Quét toàn bộ repo để nắm bắt bức tranh tổng thể, sau đó tóm lược lại dưới dạng **khái niệm và số liệu thực chứng** (không lưu tên file/hàm):

1. **Tầng Dữ liệu & Tiền xử lý:**
   - Miền ứng dụng, loại phản hồi (`Explicit` hay `Implicit`), quy mô (`#Users`, `#Items`, `#Interactions`).
   - **Tính chính xác độ thưa ma trận (*Sparsity %*):**
     $$\text{Sparsity} = 1 - \frac{\#\text{Interactions}}{\#\text{Users} \times \#\text{Items}}$$
   - Logic làm sạch dữ liệu (khử trùng lặp, ngưỡng lọc tương tác tối thiểu) và chiến lược chia tập *Train / Validation / Test* kèm lý do chống *Data Leakage*.
2. **Tầng Thuật toán & Mô hình hóa:**
   - Luồng biến đổi dữ liệu từ đầu vào thô đến danh sách gợi ý *Top-N*.
   - Bản chất khác biệt giữa các mô hình đối chứng (*Baselines*) và mô hình chính/đề xuất (cách biểu diễn đặc trưng, cơ chế khai thác ngữ cảnh/đồ thị, mục tiêu tối ưu hóa).
3. **Tầng Thực nghiệm & Đánh giá:**
   - Kết quả định lượng thực tế từ logs/notebooks (`Recall@K`, `NDCG@K`, `Precision@K`, `RMSE`, `MAE`...) và mức cải thiện (`+%`) so với Baseline mạnh nhất.
   - Logic kiểm chứng qua *Ablation Study* (bỏ từng thành phần để chứng minh tính cần thiết) và phân tích nhóm dữ liệu thưa (*Cold-start*).
4. **Tầng Kiến trúc Hệ thống & Demo:**
   - Luồng xử lý nghiệp vụ từ khi người dùng gửi yêu cầu đến khi nhận kết quả gợi ý, cách phân tách giai đoạn huấn luyện ngoại tuyến (*Offline Training*) và phục vụ trực tuyến (*Online Serving*).

---

### Bước 2: Ánh xạ vào khung chuẩn 6 phần (15–20 Slides | 10–15 phút)

| Phần | Tên phần | Số slide | Thời lượng | Trọng tâm Logic cần làm nổi bật |
| :--- | :--- | :---: | :---: | :--- |
| **1** | **Giới thiệu & Phát biểu bài toán** | 2 – 3 | 1.5 – 2 phút | Slide bìa (`Hệ gợi ý - SOICT, ĐHBK Hà Nội`); Nỗi đau thực tế & Đặc thù dữ liệu (*Sparsity, Cold-start, Long-tail*); Định nghĩa Input/Output bài toán & 2–3 đóng góp cốt lõi. |
| **2** | **Khám phá & Tiền xử lý dữ liệu** | 3 – 4 | 2 – 2.5 phút | Bảng thống kê dữ liệu kèm **Sparsity (%)**; Phát hiện từ biểu đồ EDA (*Long-tail*, phân phối hành vi) dẫn dắt quyết định chọn mô hình; Quy trình làm sạch & Chia tập chống **Data Leakage**. |
| **3** | **Phương pháp & Mô hình hóa** | 4 – 5 | 3 – 4 phút | Sơ đồ luồng giải quyết bài toán (*End-to-End Pipeline*); Vai trò từng nhóm *Baseline*; Kiến trúc logic mô hình chính (biểu diễn *Embedding*, kết hợp đặc trưng, hàm mục tiêu). |
| **4** | **Thực nghiệm & Phân tích kết quả** | 3 – 4 | 3 – 4 phút | Giao thức đánh giá (*Negative Sampling*, ý nghĩa độ đo `@K`); Bảng + Biểu đồ so sánh định lượng (in đậm kết quả tốt nhất + `+%`); *Ablation Study* & phân tích *Cold-start* / *Case Study*. |
| **5** | **Kiến trúc hệ thống & Demo** | 2 | 1.5 – 2 phút | Sơ đồ kiến trúc tổng thể (*Offline Pipeline* vs. *Online Serving*); Kịch bản luồng người dùng Demo (Input ngữ cảnh/User $\rightarrow$ Danh sách gợi ý *Top-N*) + khung chờ **video dự phòng 1 phút**. |
| **6** | **Kết luận & Hướng phát triển** | 1 – 2 | ~1 phút | Tổng kết giá trị giải pháp đạt được; Phân tích thẳng thắn hạn chế về mặt thuật toán/dữ liệu và hướng cải tiến khả thi. |

*(Khuyến nghị: Thêm 1–2 slide Phụ lục ở cuối chuẩn bị sẵn 4–5 câu hỏi phản biện trọng tâm của hội đồng SOICT về lựa chọn thuật toán, chống rò rỉ dữ liệu và đánh giá mô hình).*

---

### Bước 3: Quy chuẩn trình bày `.pptx` (Trực quan & Súc tích)

1. **Xuất file `.pptx` chuẩn 16:9 (`13.333" × 7.5"`) kèm Speaker Notes:**
   - Viết lời thuyết trình tiếng Việt tự nhiên, mạch lạc trong phần **Presenter Notes (`notes_slide`)** của từng slide để giải thích sâu hơn cho người nghe mà không làm rối mặt slide.
2. **Trực quan hóa dữ liệu & Sơ đồ khối:**
   - Vẽ biểu đồ bằng `matplotlib` (`300 DPI`, nền trắng sạch) từ dữ liệu thực tế trong repo (phân phối *Long-tail*, biểu đồ so sánh `Recall@K` / `NDCG@K`, biểu đồ *Ablation Study*).
   - Dùng sơ đồ khối (*Flowchart / Architecture Boxes*) để mô tả luồng xử lý thay cho gạch đầu dòng dài.
3. **Font chữ & Màu sắc chuẩn hội trường:**
   - Font hỗ trợ tiếng Việt hoàn hảo: **`Arial`**, **`Calibri`**, hoặc **`Segoe UI`**. Tiêu đề **`24–28 pt`**, nội dung **`16–18 pt`**, KPI nổi bật **`36–48 pt`**.
   - Nền sáng (`#FFFFFF` / `#F8FAFC`) cho toàn bộ slide nội dung; nền tối (`#0F172A`) tối đa 2 slide (Bìa mở đầu và Kết thúc); màu nhấn Đỏ đô (`#B91C1C`) hoặc Xanh Navy (`#1D4ED8`).
4. **Kỷ luật 5 giây:**
   - Mỗi slide tối đa **4–5 ý ngắn** (10–15 từ/ý). Tuyệt đối bám sát số liệu trong repo (`[Cần bổ sung từ thực nghiệm]` nếu thiếu, không tự bịa).

---

## 3. Bộ lọc kiểm duyệt tự động trước khi xuất `.pptx` (Bắt buộc)

Trước khi lưu và bàn giao file `.pptx`, tự quét toàn bộ văn bản trên tất cả các slide:
1. **Kiểm tra sạch dấu vết code:** Có xuất hiện tên file (`.py`, `.ipynb`), đường dẫn (`/`), ký tự code (`()`, `[]`, `{}`), tên biến `snake_case` hay tên thư viện phụ trợ (`pandas`, `numpy`, `torch`...) không? $\rightarrow$ **Nếu có, xóa ngay và viết lại bằng thuật ngữ logic bài toán.**
2. **Kiểm tra tính thuyết phục học thuật:** Mọi quyết định kỹ thuật (lọc dữ liệu, chia tập, chọn hàm mất mát) đều đã nêu rõ *lý do tại sao làm vậy* chưa?
3. **Kiểm tra số liệu thực chứng:** Đã có đủ `Sparsity (%)`, lý giải chống `Data Leakage`, và bảng so sánh độ đo `@K` khớp với kết quả chạy thực tế chưa?
4. **Kiểm tra hiển thị:** Đã đủ `Speaker Notes` cho mọi slide và không bị tràn chữ khỏi khung `13.333" × 7.5"` chưa?