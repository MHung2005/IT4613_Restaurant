# Data Decisions — kết luận Pha 0

Tài liệu này chốt các quyết định về dữ liệu **dựa trên số liệu thật** trong [eda/EDA_REPORT.md](eda/EDA_REPORT.md)
(sinh bởi `scripts/eda.py`). Mỗi quyết định ghi kèm bằng chứng; quyết định nào cần thực nghiệm để khẳng định
thì ghi rõ thí nghiệm sẽ trả lời.

Trạng thái: ✅ đã chốt · 🧪 chốt tạm, sẽ kiểm chứng bằng thực nghiệm · ❓ cần nhóm xác nhận

## D1. Phạm vi: vùng đô thị Philadelphia ✅

| | Philadelphia | Tampa (thứ 2) |
|---|---:|---:|
| Nhà hàng | 16,944 (11,190 đang mở) | 8,732 |
| Review nhà hàng | 1,320,594 | 792,139 |
| k-core (user ≥ 5, quán ≥ 10) | **50,770 user × 11,496 quán, 751,213 tương tác** | 29,830 × 6,224, 412,400 |

- Vùng được xác định bằng **toạ độ** (cụm ô lưới 0,5°), không dựa vào trường `state`, vì `state` bị nhiễu
  (cụm Philadelphia chứa cả PA, NJ, DE và một số bản ghi ghi sai là NV). Vùng này gồm cả vùng ven thuộc NJ/DE.
- k-core của Philadelphia lớn gấp 1,8 lần vùng thứ hai → tín hiệu CF tốt nhất. Quy mô vừa RAM 16 GB.
- Catalog cho web: nhà hàng `is_open = 1` (11,190). Khi huấn luyện và đánh giá vẫn giữ cả quán đã đóng (là lịch sử thật).

## D2. Định nghĩa tương tác ✅ / 🧪

- 3,35% cặp (user, quán) có nhiều hơn 1 review → **gộp thành 1 tương tác, giữ review mới nhất** (sao và ngày). ✅
- Tín hiệu chính: **review**. 🧪 → kết quả ablation: thêm tip làm tín hiệu ẩn giúp ALS tăng NDCG@10 từ 0,0269 lên
  0,0293 trên validation (+9%); đưa vào hướng phát triển. Tip bổ sung 95,568 cặp không có review (k-core tăng từ 751k lên 834k tương tác,
  thêm 5,3k user), nhưng tip không có sao → chỉ dùng làm phản hồi ẩn có trọng số thấp cho ALS/BPR, dưới dạng
  **ablation** (E1/E5). Tập đánh giá chỉ chứa review.
- Nhãn relevant khi đánh giá Top-K: **stars ≥ 4** (chiếm 66,0%). ✅ Báo cáo thêm biến thể phụ “mọi lần ghé”
  (mọi review) để thảo luận.
- Phân bố sao lệch dương (66% ≥ 4★, chỉ 21% ≤ 2★) → bài toán chính là **xếp hạng (Top-K)**.
  Dự đoán sao (RMSE) chỉ phục vụ thí nghiệm E3.

## D3. Lọc dữ liệu ✅

- **57,6% user chỉ có 1 review** trong vùng (trung vị = 1, p90 = 6). Khởi đầu lạnh là trường hợp phổ biến nhất,
  không phải ngoại lệ.
- **Cập nhật khi triển khai:** chỉ lọc phía item: không gian gợi ý của CF = quán có **≥ 10 user trong giai đoạn huấn
  luyện** (khoảng 11,7–12,2 nghìn quán). **Không lọc user.** Lọc k-core phía user (≥ 5) sẽ loại 86% user khỏi tập
  huấn luyện, cũng chính là những user mà website phải phục vụ. Thực nghiệm cho thấy các mô hình implicit (ALS,
  EASE) học tốt khi giữ cả user ít tương tác, và nhờ vậy nhóm user lạnh được đánh giá trực tiếp.
- Content-based và KB dùng **toàn bộ 16,944 quán** để phục vụ quán mới hoặc ít review.
- Đánh giá tách 2 nhóm: user quen (≥ 5 tương tác train) và user lạnh (1–4). Nhóm lạnh lấy từ tập *không* lọc
  k-core, để đo đúng giá trị của content/KB/switching (E5).

## D4. Chia tập theo thời gian ✅

Dữ liệu kéo dài từ 2005-02 đến 2022-01-19 (năm 2022 chỉ có 19 ngày). **Từ 2020 lượng review giảm khoảng 45% do COVID**
(xem `figures/reviews_per_year.png`), hành vi cũng đổi theo (giao hàng, mang đi).

Chia theo phân vị 80/90% thì tập test rơi trọn vào giai đoạn COVID (2020-02 → 2022-01): chỉ 81% item test có trong
train và 52% user test có ≥ 5 tương tác train.

**Đã chốt:**
- **Giao thức chính (trước COVID)**: train < 2019-01-01 · val 2019-01-01 → 2019-06-30 · test 2019-07-01 → 2019-12-31.
- **Giao thức phụ (dịch chuyển phân phối)**: train trên toàn bộ dữ liệu trước 2020-03-01, test trên 2020-03 → 2022-01,
  để thảo luận độ bền của model khi hành vi thay đổi.
- Model chạy trên web học trên dữ liệu trước 2019-07-01 (cùng giai đoạn với lần fit cho test), để trang Lab đối
  chiếu được với hành vi thật của user sau mốc này.
- Phụ: leave-last-one-out cho bài toán tuần tự (D6).

## D5. Rò rỉ dữ liệu: các trường bị loại khỏi đặc trưng ✅

| Trường | Bằng chứng | Xử lý |
|---|---|---|
| `business.stars`, `business.review_count` | Tính trên toàn bộ thời gian (corr với trung bình review = 0,98) | Tính lại từ train (sao trung bình Bayes, số tương tác) |
| `user.review_count`, `user.average_stars` | `review_count` gấp 2,5 lần số review thực có trong bộ dữ liệu; tính cả các vùng khác và cả tương lai | Tính lại từ train |
| `user.fans`, `elite`, `useful/funny/cool`, `compliment_*` | Ảnh chụp tại thời điểm cuối | Không dùng làm đặc trưng |
| `business.is_open` | Trạng thái năm 2022 | Chỉ dùng để lọc catalog trên web, không dùng khi đánh giá |

Các trường này **vẫn được hiển thị** trên giao diện web như thông tin quán; chúng chỉ không được dùng làm đặc trưng model.

## D6. Phiên và tuần tự 🧪

- Khoảng cách giữa hai review liên tiếp: p25 = 0 ngày, p50 = 12 ngày, p75 = 110 ngày.
- Khoảng **25% cặp review liên tiếp cách nhau dưới 15 phút**, sau đó CDF gần như đi ngang đến mốc 1 ngày.
  Nghĩa là user thường **viết review hàng loạt** cho nhiều quán đã ghé trước đó. Thứ tự trong một đợt như vậy
  không phản ánh thứ tự ghé quán.
- Quyết định:
  - **Phiên offline = chuỗi review cách nhau ≤ 1 ngày** (điểm gãy tự nhiên của CDF): 165,100 phiên có ≥ 2 quán,
    độ dài TB 2,8. Coi mỗi phiên là **tập không có thứ tự** → **SKNN** (không phụ thuộc thứ tự) là model chính;
    V-SKNN/Markov dùng để so sánh và để chứng minh thứ tự trong phiên ít giá trị (E6).
  - **Tuần tự dài hạn** (“quán tiếp theo”): chuỗi toàn bộ lịch sử của user, các review trong cùng một đợt được gộp lại.
  - **Phiên online trên web**: log click thật, cắt phiên khi không hoạt động quá 30 phút. Chỉ kiểm chứng định tính.

## D7. Thời gian và múi giờ ✅

- Check-in đạt đỉnh lúc **17h và 23h** theo giờ trong dữ liệu, tương ứng 12h và 18h giờ Philadelphia (UTC−5)
  → **timestamp của review/tip/check-in là UTC**; đổi sang `America/New_York` trước khi tính đặc trưng giờ/bữa ăn.
- `hours` là giờ địa phương, định dạng `H:M-H:M` (100% ô đúng mẫu). 84,4% quán có `hours`.
  Quy ước khi parse: `0:0-0:0` (5,6% ô) là **không rõ** (tài liệu không nói mã này nghĩa là “mở 24h” hay “đóng cửa”);
  `end ≤ start` (8,7%) hoặc `end = 0:0` (5,3%) là **ca qua đêm** kéo sang ngày sau.
  Quán không có `hours` thì bộ lọc “đang mở” trả về **không rõ**, không phải “đóng”.

## D8. Thuộc tính dùng cho Knowledge-based ✅

Giá trị attributes là chuỗi theo nhiều kiểu (`True`, `u'free'`, `'free'`, `"{'romantic': False, ...}"`, `None`)
→ viết parser `ast.literal_eval` + chuẩn hoá (bỏ tiền tố `u`, chữ thường, `'none'` thành giá trị “không”).
Giá trị thiếu là **không rõ**, không phải False.

| Nhóm | Thuộc tính (độ phủ) | Cách dùng |
|---|---|---|
| Ràng buộc cứng (phủ ≥ 75%) | RestaurantsPriceRange2 (84,9%), RestaurantsTakeOut (92%), RestaurantsDelivery (87%), RestaurantsReservations (81%), OutdoorSeating (80%), GoodForKids (78%), RestaurantsGoodForGroups (78%), Alcohol (77%), HasTV (79%) | Bộ lọc; quán thiếu giá trị bị loại chỉ khi user đánh dấu “bắt buộc”, nếu không thì chỉ bị giảm utility |
| Mềm / utility (phủ 50–75%) | Ambience (77%, dict: romantic/intimate/classy/hipster/touristy/…), RestaurantsAttire (75%), WiFi (71%), NoiseLevel (66%), BikeParking, Caters, BusinessParking (86%, dict), GoodForMeal (51%, dict: breakfast/brunch/lunch/dinner/latenight/dessert) | Thành phần utility MAUT, đặc trưng content và ngữ cảnh bữa ăn |
| Hiển thị | WheelchairAccessible (23%), HappyHour (21%), DogsAllowed (17%) | Chỉ hiển thị, không lọc |
| Bỏ | Các thuộc tính phủ < 10% (Music, BYOB, Smoking, DietaryRestrictions…) | — |

Category: 511 loại khác nhau (không tính Restaurants/Food), trung vị 4 loại mỗi quán → multi-hot + TF-IDF;
cho người dùng chọn theo khoảng 40 loại phổ biến nhất.

## D9. Văn bản cho content-based ✅

Review trung vị 412 ký tự. Văn bản đại diện của mỗi quán = ghép review + tip **thuộc phần train**
(giới hạn N review gần nhất mỗi quán để cân bằng). Thứ tự ưu tiên đặc trưng sẽ được quyết định bằng E4.

## D10. Mạng bạn bè ✅ (không dùng ở phiên bản lõi)

57,5% user có bạn, nhưng chỉ 42,8% có ít nhất một bạn cũng là user trong vùng. Đây là tín hiệu tiềm năng
(trust-aware CF), nhưng chưa có trong đề xuất ban đầu → để mức P2.

## D11. Chất lượng dữ liệu ✅

- 33 review có `user_id` không tồn tại trong `user.json` → bỏ.
- Không có review nào ngoài thang sao 1–5; `business_id` toàn vẹn 100%.
- Không có ảnh (Yelp Photos là gói tải riêng) → giao diện dùng icon theo category.

## D12. Tinh gọn schema theo các thuật toán đã chốt ✅

Phiên bản cuối chỉ còn 4 phương pháp: dựa trên tri thức, ST-HFT, ST-ALS, ST-LightGCN. Schema được rút gọn theo
đó (chi tiết từng trường: [SCHEMA.md](SCHEMA.md)):

- `restaurants`: bỏ `parking_*` (5 trường), `attire`, `credit_cards` (không thuật toán nào dùng); thêm `n_reviews`,
  `n_tips`, `avg_review_stars`, `snippets` (trước đây ở `item_context`) để backend chỉ đọc một bảng quán.
- `item_context` đổi thành `item_text(business_id, review_doc, tip_doc)`: chỉ ST-HFT đọc, chỉ lúc huấn luyện.
- `interactions`: chỉ giữ review trước `TEST_END` (2020-01-01). Giao thức phụ về dịch chuyển phân phối (D4) không
  được triển khai nên phần 2020–2022 không còn dùng.
- `users`: chỉ còn `user_id`, `name`, và chỉ user có tương tác trong `interactions`; bỏ `yelping_since` (D5).
