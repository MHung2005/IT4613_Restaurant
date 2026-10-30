# Nội dung slide: Kiến trúc các phương pháp gợi ý

> Mỗi mục `## Slide n` là một slide. Phần **Nội dung** để đưa lên slide, phần *Ghi chú thuyết trình* để người
> trình bày nói. Số liệu lấy từ mã nguồn (`recsys/`) và `docs/RESULTS.md`.

---

## Slide 1. Tổng quan kiến trúc hệ thống

**Nội dung**

```
 Yelp JSON ──ETL──► 4 bảng Parquet ──► Split theo thời gian (mốc 2019-07-01)
                    restaurants            │
                    users                  ▼
                    interactions     ┌─────────────── Mô hình ───────────────┐
                    item_context     │ Item-kNN │  ALS  │ Content │ Knowledge │
                                     └────────────────┬───────────────────────┘
                                                      ▼
                         RecService (serving) ──► FastAPI ──► React (web)
                                                      ▲
                                  SQLite: tài khoản, sở thích, đánh giá của khách
```

- 4 thuật toán, 2 nhóm:
  - **Dựa trên lịch sử** (cần các quán user đã chấm): Item-kNN, ALS, Content-based
  - **Dựa trên yêu cầu** (user nhập ràng buộc): Knowledge-based
- Cùng một giao diện `score_history(H)` → khách mới được gợi ý ngay, **không cần huấn luyện lại**

*Ghi chú thuyết trình:* Nhấn mạnh rằng ba thuật toán dựa trên lịch sử dùng chung một interface trong
`recsys/models/base.py`; đây là lý do web có thể gợi ý ngay sau khi khách chấm 3 quán ở bước đăng ký.

---

## Slide 2. Dữ liệu đầu vào cho các mô hình

**Nội dung**

| Bảng | Dùng bởi |
|---|---|
| `interactions` (user, quán, sao, thời điểm) | Item-kNN, ALS → ma trận user × quán |
| `item_context` (30 review + 30 tip gần nhất trước mốc) | Content-based (TF-IDF) |
| `restaurants` (toạ độ, giá, loại món, tiện ích, giờ mở cửa) | Knowledge-based, Content (loại món, thuộc tính) |

- Ma trận `X`: user × quán, giá trị = số sao (review mới nhất trước mốc)
- Không gian quán: quán có **≥ 10 user** trong giai đoạn huấn luyện → **12.216 quán**
- Chia theo thời gian: học trước **2019-07-01**, đánh giá **2019-07-01 → 2020-01-01**
- `item_context` chỉ dùng văn bản trước mốc → mô hình nội dung không "nhìn thấy tương lai"

---

## Slide 3. Interface chung của các mô hình dựa trên lịch sử

**Nội dung**

```
class Recommender:
    fit(split)            # học từ ma trận X trước mốc
    score_history(H)      # H: ma trận lịch sử (hàng = user, giá trị = số sao)
                          # → điểm cho toàn bộ quán
    score(uidx)           # = score_history(X[uidx]), dùng khi đánh giá offline
```

- Web: lịch sử Yelp (nếu là user mẫu) + đánh giá trên web → 1 hàng `H` → `score_history(H)`
- Sau khi tính điểm: bỏ quán đã chấm, quán đã đóng cửa, (tuỳ chọn) quán ngoài bán kính → lấy top-k
- Mỗi gợi ý kèm **lý do** riêng theo thuật toán

---

## Slide 4. Lọc cộng tác cơ bản: Item-based kNN

**Nội dung**

Ý tưởng: hai quán giống nhau nếu thường được **cùng những người** đánh giá.

```
 X (user × quán) ──nhị phân hoá──► F
         │
         ├─ S = cos(cột i, cột j) = Fᵢ·Fⱼ / (‖Fᵢ‖‖Fⱼ‖)
         ├─ × shrinkage  nᵢⱼ / (nᵢⱼ + 10)      (nᵢⱼ = số user chấm cả hai quán)
         ├─ bỏ đường chéo, giữ top-200 láng giềng mỗi quán
         ▼
 score(u, i) = Σ_{j ∈ lịch sử u} sim(i, j) · x_uj
```

- Siêu tham số: `k = 200`, `shrink = 10`, `similarity = cosine` (có tuỳ chọn adjusted cosine)
- Cài đặt từ đầu trên `scipy.sparse` (`recsys/models/knn.py`)
- Lý do hiển thị: *"Hay được đánh giá cùng X (sim 0,42)"*

*Ghi chú thuyết trình:* Shrinkage phạt những cặp quán có rất ít người chấm chung — cosine của 2 quán chỉ có
1 user chung có thể bằng 1 nhưng không đáng tin.

---

## Slide 5. Lọc cộng tác nâng cao: Phân rã ma trận ALS

**Nội dung**

Ý tưởng: mỗi user và mỗi quán là một vector **256 nhân tố ẩn**; điểm = tích vô hướng.

- Phản hồi ẩn (Hu, Koren & Volinsky, 2008): `p_ui = 1` nếu user đã review quán
- Độ tin cậy: `c_ui = 1 + α · p_ui`, α = 20
- Hàm mục tiêu:
  `min Σ c_ui (p_ui − uᵤ·vᵢ)² + λ(‖U‖² + ‖V‖²)`, λ = 0,05
- Huấn luyện xen kẽ: cố định V giải U, cố định U giải V (thư viện `implicit`, 20 vòng)

**Fold-in cho người dùng mới** (tự cài đặt):

```
 xᵤ = (VᵀV + V_Iᵀ(C_I − I)V_I + λI)⁻¹ · V_Iᵀ c_I      (một nửa bước ALS)
 score = xᵤ · Vᵀ
```

- Khách vừa chấm 3 quán → tính ngay vector user, không huấn luyện lại
- Lý do hiển thị: *"Gần X trong không gian nhân tố ẩn (cos 0,61)"*

---

## Slide 6. Gợi ý dựa trên nội dung (Content-based)

**Nội dung**

```
 item_context: 30 review + 30 tip gần nhất của quán
        │  TF-IDF (1–2 gram, 40.000 từ, bỏ stop words, sublinear tf)
        ▼
 vᵢ  (vector nội dung của quán, chuẩn hoá L2)

 Hồ sơ user:  P_u = Σ_{i ∈ lịch sử} (sao_ui − 2,5) · vᵢ
              → quán chấm thấp "đẩy" hồ sơ ra xa
 score(u, i) = cos(P_u, vᵢ)
```

- Có 3 khối đặc trưng: `text` (review/tip), `cats` (TF-IDF loại món), `attrs` (one-hot giá, tiện ích, độ ồn…)
- Gợi ý theo lịch sử chỉ dùng khối `text` — tốt hơn khi ghép cả 3 khối (NDCG@10 0,0065 so với 0,0046)
- Khối `cats + attrs + text` dùng cho mục "Quán tương tự" và phản biện ở tab tri thức
- Ưu điểm: phủ cả quán ít tương tác (không cần ≥ 10 user)

---

## Slide 7. Gợi ý dựa trên tri thức (Knowledge-based): quy trình

**Nội dung**

```
 Ràng buộc của user (bán kính, giá, loại món, đang mở, tiện ích…)
        │
        ▼
 ① Lọc ràng buộc ── đủ ≥ 5 kết quả? ── không ──► ③ Nới lỏng tối thiểu
        │ có
        ▼
 ② Xếp hạng MAUT ──► danh sách + giải thích (✓ thoả / ? chưa rõ)
        │
        ▼
 ④ Phản biện (critiquing): "rẻ hơn", "gần hơn", "loại món khác"…
```

- Không dùng lịch sử → phục vụ khách hoàn toàn mới
- Sở thích khai báo khi đăng ký = điều kiện mặc định của tab này
- Cài đặt từ đầu: `recsys/models/kb.py`

---

## Slide 8. Knowledge-based: lọc và xếp hạng MAUT

**Nội dung**

**Lọc ràng buộc** — mỗi quán được đánh giá theo 3 trạng thái: thoả (1), vi phạm (0), **chưa rõ** (NaN)
- Ràng buộc **bắt buộc**: chưa rõ = trượt
- Ràng buộc **tuỳ chọn**: chỉ cộng điểm, chưa rõ = nửa điểm

**MAUT** (Multi-Attribute Utility Theory):

| Thuộc tính | Hàm tiện ích | Trọng số |
|---|---|---|
| Khoảng cách | `1 − d / (1,5 · bán kính)` | 1,0 |
| Đánh giá | `(sao − 1) / 4` | 1,0 |
| Độ phổ biến | `log(1 + #review)` chuẩn hoá | 0,5 |
| Mức giá | `1 − |giá − giá mong muốn| / 3` | 0,3 |
| Ràng buộc tuỳ chọn | tỉ lệ được thoả | 1,0 |

`U(quán) = Σ wₖ · uₖ / Σ wₖ`

---

## Slide 9. Knowledge-based: nới lỏng tối thiểu và phản biện

**Nội dung**

**Nới lỏng tối thiểu** (khi < 5 kết quả):
- Duyệt các tập ràng buộc cần bỏ theo kích thước 1 → 3; bỏ qua tập chứa một tập đã đủ → chỉ giữ tập **tối thiểu**
- Nới số: bán kính × 1,5 / 2 / 3 / 5; tăng mức giá tối đa; giảm sao tối thiểu 0,5 / 1
- Sắp xếp: ít thay đổi nhất → ràng buộc ít quan trọng nhất → nhiều kết quả nhất
- Ví dụ: *0,5 km + Ethiopian + $* → hệ thống đề xuất dạng *"bỏ 'giá tối đa $' → N kết quả"* hoặc
  *"đổi thành 'trong bán kính 1,5 km' → N kết quả"*

**Phản biện đơn vị** (unit critique) so với một quán đang xem:

| Phản biện | Điều kiện |
|---|---|
| Rẻ hơn | giá < giá quán tham chiếu |
| Gần hơn | khoảng cách < 0,8 × khoảng cách quán tham chiếu |
| Đánh giá cao hơn / Nổi tiếng hơn | sao / độ phổ biến lớn hơn |
| Loại món khác | không trùng loại món |

- Xếp hạng: `MAUT + độ tương đồng nội dung với quán tham chiếu` (trừ "loại món khác")

---

## Slide 10. Luồng gợi ý cho khách hàng mới

**Nội dung**

```
 Đăng ký 3 bước
   ① Tài khoản
   ② Sở thích: khu vực, bán kính, loại món, ngân sách, tiện ích ──► ràng buộc mặc định (Knowledge-based)
   ③ Chấm ≥ 3 quán (gợi ý theo khu vực + loại món) ──────────────► hàng lịch sử H
                                                                       │
                     ┌─────────────────┬──────────────────┬────────────┘
                     ▼                 ▼                  ▼
               Item-kNN: H·S     ALS: fold-in(H)·Vᵀ   Content: cos(P_H, V)
```

- Mọi đánh giá thêm trên web → cập nhật `H` → 3 tab đổi kết quả ngay
- Mô hình huấn luyện offline 1 lần (`recsys/serving/build.py`), web chỉ suy luận

---

## Slide 11. So sánh các phương pháp

**Nội dung**

| | Item-kNN | ALS | Content | Knowledge |
|---|---|---|---|---|
| Đầu vào | lịch sử | lịch sử | lịch sử + văn bản | ràng buộc |
| Biểu diễn quán | cột ma trận X | vector 256 chiều | TF-IDF review/tip | thuộc tính có cấu trúc |
| Khách mới | ngay (H·S) | fold-in | ngay (hồ sơ) | không cần lịch sử |
| Quán ít tương tác | không gợi ý được | không gợi ý được | gợi ý được | gợi ý được |
| Giải thích | quán láng giềng | quán gần trong không gian ẩn | nội dung / loại món chung | ràng buộc thoả |

---

## Slide 12. Kết quả đánh giá offline

**Nội dung**

Giao thức: xếp hạng trên toàn bộ 12.216 quán, 11.774 user (6.271 user lạnh ≤ 4 tương tác), relevant = review ≥ 4★

| Mô hình | NDCG@10 | Recall@10 | HR@10 | NDCG@10 lạnh | Coverage@10 |
|---|---|---|---|---|---|
| ALS | **0,0251** | **0,0434** | **0,0762** | **0,0232** | 0,347 |
| Item-kNN | 0,0211 | 0,0351 | 0,0681 | 0,0184 | 0,675 |
| Content | 0,0068 | 0,0116 | 0,0206 | 0,0068 | **0,689** |

- ALS chính xác nhất, kể cả với user lạnh
- Item-kNN và Content phủ catalog rộng gấp đôi ALS
- Knowledge-based không đánh giá theo giao thức này (không dựa trên lịch sử)
