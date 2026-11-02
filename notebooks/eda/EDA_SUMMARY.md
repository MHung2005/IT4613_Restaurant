# Tổng hợp kết quả EDA

Tổng hợp kết quả khám phá dữ liệu (EDA) trên 4 bảng trong `data/processed/` của hệ gợi ý nhà hàng
(Yelp Open Dataset, vùng Philadelphia). File này **được sinh tự động** bởi `08_summary.ipynb`, không sửa tay:
mục tiêu, câu hỏi và kết luận lấy từ từng notebook; số liệu lấy từ `docs/eda_v2/stats.json`.
Bảng chi tiết (CSV) nằm ở `docs/eda_v2/tables/`, hình ở `docs/eda_v2/figures/`.

Chạy lại toàn bộ: `uv sync --group eda` rồi `make eda`.

## Danh mục notebook

| GĐ | Notebook | Chủ đề | Số hình |
|---|---|---|---|
| 1 | [`01_quality.ipynb`](01_quality.ipynb) | Chất lượng & toàn vẹn dữ liệu | 3 |
| 2 | [`02_univariate.ipynb`](02_univariate.ipynb) | Phân tích đơn biến từng bảng | 9 |
| 3 | [`03_matrix.ipynb`](03_matrix.ipynb) | Cấu trúc ma trận user × item | 5 |
| 4 | [`04_ratings.ipynb`](04_ratings.ipynb) | Rating và tín hiệu "thích" | 4 |
| 5 | [`05_temporal_split.ipynb`](05_temporal_split.ipynb) | Thời gian và kiểm chứng split | 7 |
| 6 | [`06_item_features.ipynb`](06_item_features.ipynb) | Đặc trưng nhà hàng (content, KB) | 7 |
| 7 | [`07_text.ipynb`](07_text.ipynb) | Văn bản (item_context) | 2 |
| 8 | [`08_summary.ipynb`](08_summary.ipynb) | Tổng hợp, đối chiếu tham số, sinh báo cáo | — |

## Dữ liệu

| Bảng | Số dòng | Nội dung |
|---|---|---|
| `interactions` | 1.320.592 | review (user, quán, stars, thời điểm) |
| `users` | 370.225 | user có ≥ 1 review trong vùng |
| `restaurants` | 16.944 | vị trí, category, thuộc tính, giờ mở cửa |
| `item_context` | 16.944 | văn bản review/tip viết trước `2019-07-01` |

## Tóm tắt

1. **Dữ liệu sạch, ETL tin cậy.** 28/32 kiểm tra đạt; các lỗi còn lại không đáng kể.
2. **Cực thưa và lệch.** Mật độ ma trận 0,020%; 85,7% user có ≤ 4 quán;
   top 10% quán chiếm 50,8% tương tác (Gini 0,64).
3. **Đánh giá offline chỉ dùng được 32,3% tương tác target**, chủ yếu vì 52,8% user trong target chưa có lịch sử.
   Tập đánh giá (11.774 user) lệch về user hoạt động nhiều, nên phải báo cáo kết quả theo nhóm cold/warm.
4. **Vị trí là tín hiệu mạnh nhất** (AUC 0,790), hơn cả độ phổ biến (0,756).
   Văn bản review (0,709) mạnh hơn nhiều so với category (0,579).
5. **`yelp_stars`, `yelp_review_count`, `is_open` chứa thông tin tương lai**: dùng ở serving được, không dùng trong đánh giá offline.
6. Các tham số trong `config.py` được dữ liệu ủng hộ. Có ba hướng cải tiến đáng thử: xếp hạng lại theo khoảng cách,
   hybrid theo độ dài lịch sử, và tinh chỉnh ItemKNN.

## Giai đoạn 1 — Chất lượng & toàn vẹn dữ liệu

Notebook: [`01_quality.ipynb`](01_quality.ipynb). **Mục tiêu:** xác nhận 4 bảng trong `data/processed/` đủ tin cậy trước khi phân tích sâu. Nếu phát hiện lỗi nghiêm trọng ở đây thì các giai đoạn sau phải dừng lại.

**Câu hỏi**

| # | Câu hỏi |
|---|---|
| Q1.1 | Mỗi bảng có kiểu dữ liệu, kích thước và tỷ lệ thiếu thế nào? |
| Q1.2 | Các khóa (`review_id`, `user_id`, `business_id`) có duy nhất không? |
| Q1.3 | Giá trị của từng cột có nằm trong miền hợp lệ không? |
| Q1.4 | Các bảng có tham chiếu đúng tới nhau không (khóa ngoại)? |
| Q1.5 | Các con số dẫn xuất có nhất quán giữa các bảng không? |
| Q1.6 | Có review trùng lặp / user review lặp lại cùng một nhà hàng không? |

**Kết quả → Hệ quả**

**Không có lỗi chặn.** Khóa duy nhất, tham chiếu giữa 4 bảng khớp hoàn toàn, và `item_context` khớp 100%
với `interactions` trước `CUTOFF`. Các kiểm tra không đạt đều là lỗi nhỏ của dữ liệu nguồn.

| # | Kết quả | Mức độ | Hệ quả cho các bước sau / mô hình |
|---|---|---|---|
| 1 | Khóa duy nhất, không null. Mọi user và mọi nhà hàng đều có ≥ 1 tương tác. `item_context` khớp đúng số review và điểm trung bình tính lại từ `interactions` | ✅ | ETL tin cậy được, có thể join giữa các bảng mà không cần xử lý thêm |
| 2 | `yelp_review_count` = **số user khác nhau** (khớp 99,7%, lệch ≤ 1), không phải số review | ℹ️ | Đây là ảnh chụp tại 2022, gồm cả dữ liệu sau `CUTOFF`. `yelp_review_count` / `yelp_stars` **không được** dùng làm đặc trưng khi đánh giá offline (rò rỉ tương lai). Kiểm chứng lại ở GĐ 4–5 |
| 3 | Thuộc tính thiếu nhiều: 10/52 cột thiếu ≥ 50% (`dogs_allowed` 83%, `happy_hour` 79%, `wheelchair` 77%, `table_service` 66%, `meal_*` 51–55%); 29 cột thiếu ≥ 20% | ⚠️ | Mô hình KB phải coi "không khai báo" khác `False`. Các cột thiếu ≥ 50% không nên dùng làm bộ lọc cứng. Phân tích chi tiết ở GĐ 6 |
| 4 | 15,6% nhà hàng không có `hours_json`. Phần còn lại hợp lệ | ⚠️ | Bộ lọc "đang mở cửa" phải có trạng thái "không rõ" |
| 5 | 1.287 nhà hàng (7,6%) không có review nào trước `CUTOFF`, 3.011 (17,8%) không có tip. Mọi snippet đều trước `CUTOFF` | ℹ️ | Mô hình content gặp item lạnh, cần fallback sang category/thuộc tính. Không có rò rỉ văn bản |
| 6 | Review lặp lại: 3,35% cặp (user, quán), tương đương 3,7% số dòng. Trung vị 191 ngày giữa hai lần; 53% giữ nguyên điểm, số lần tăng và giảm điểm xấp xỉ nhau | ℹ️ | Khử trùng `keep="last"` trong `make_split` hợp lý. 3,1% cặp trong target là quay lại quán cũ và bị loại khỏi đánh giá, nên bài toán được đo là *khám phá quán mới* |
| 7 | Lỗi nhỏ: 5 dòng trùng tuyệt đối (4 cặp, cùng giây; review bị gửi trùng); 8 user có review trước `yelping_since` (tới 5,4 năm); 1 quán ở Mount Laurel, NJ bị ghi `state = NV`; 1 food truck không có mã bưu chính; 64 địa chỉ rỗng; 46 quán không có category riêng | 🟡 | Ảnh hưởng không đáng kể. Không sửa ETL; chỉ ghi nhận. Cột `state` không nên dùng làm đặc trưng. `yelping_since` không được mô hình dùng |

![](../../docs/eda_v2/figures/s1_restaurants_null_rate.png)

Tất cả hình của giai đoạn: [s1_repeat_reviews](../../docs/eda_v2/figures/s1_repeat_reviews.png), [s1_restaurants_null_rate](../../docs/eda_v2/figures/s1_restaurants_null_rate.png), [s1_review_count_consistency](../../docs/eda_v2/figures/s1_review_count_consistency.png)

## Giai đoạn 2 — Phân tích đơn biến từng bảng

Notebook: [`02_univariate.ipynb`](02_univariate.ipynb). **Mục tiêu:** mô tả phân phối của từng cột quan trọng, từng bảng một, chưa xét quan hệ giữa các bảng. Các phân tích sâu về ma trận user × item (đuôi dài, cold-start) để dành cho giai đoạn 3.

**Câu hỏi**

| # | Câu hỏi |
|---|---|
| Q2.1 | User tham gia Yelp khi nào? |
| Q2.2 | Nhà hàng phân bố thế nào theo điểm, độ phổ biến, giá, trạng thái hoạt động và địa lý hành chính? |
| Q2.3 | Category: mỗi quán có bao nhiêu, category nào phổ biến, cần bao nhiêu category để phủ phần lớn quán? |
| Q2.4 | Thuộc tính: trong số quán có khai báo, tỷ lệ True/False ra sao? Thuộc tính nào gần như hằng số? |
| Q2.5 | Giờ mở cửa: quán mở mấy ngày/tuần, đóng cửa lúc mấy giờ? |
| Q2.6 | `interactions`: phân phối điểm, số review mỗi user, mỗi quán? |
| Q2.7 | `item_context`: số review/tip trước `CUTOFF` và độ dài văn bản? |

**Kết quả → Hệ quả**

| # | Kết quả | Hệ quả cho các bước sau / mô hình |
|---|---|---|
| 1 | **Rating lệch về phía tốt (hình chữ J):** 40,3% review 5 sao, 66,1% ≥ 4 sao; chỉ 21,4% ≤ 2 sao. Trung bình 3,73 | Với `LIKE_THRESHOLD = 4`, "thích" là nhãn **đa số**. Phản hồi tiêu cực hiếm, nên mô hình implicit (coi mọi review là tương tác) và mô hình explicit có thể cho kết quả khác nhau. Phân tích độ lệch user/item ở GĐ 4 |
| 2 | **User cực kỳ thưa:** 56,9% user chỉ có 1 review, trung vị 1, p90 = 6, tối đa 1.702 | Cold-start user là trường hợp **phổ biến nhất**, không phải ngoại lệ. Ngưỡng `COLD_USER_MAX = 4` sẽ được kiểm chứng trên ma trận sau khử trùng ở GĐ 3 |
| 3 | Nhà hàng: tối thiểu 5 review (Yelp chỉ đưa vào dataset quán có ≥ 5 review), trung vị 32, đuôi dài tới 5.778 | Đuôi dài phía item: đo Gini/Lorenz ở GĐ 3. Cần theo dõi thiên lệch độ phổ biến của MF/kNN |
| 4 | `yelp_stars` trung vị 3,5, mode 4,0. **34% quán đã đóng cửa** tính đến 2022 | Lọc `is_open` là hợp lý ở serving, nhưng **không được dùng trong đánh giá offline** vì đây là thông tin tương lai so với `CUTOFF` |
| 5 | Giá: 95% quán có khai báo là \$ hoặc \$\$; \$\$\$\$ chỉ có 66 quán; 15% không rõ | Bộ lọc giá trong KB nên gộp \$\$\$ và \$\$\$\$, nếu không sẽ thường trả về rất ít kết quả |
| 6 | Địa lý: PA 74,6%, NJ 19,7%, DE 5,7%; 466 thành phố, Philadelphia chỉ chiếm 34,6% số quán; trung vị khoảng cách tới trung tâm 18 km (GĐ 1) | "Metro" thực chất là cả một vùng rộng. Khoảng cách là đặc trưng quan trọng; phân tích bán kính di chuyển của user ở GĐ 6 |
| 7 | **Category:** 511 category nhưng 304 category có < 10 quán; trung vị 3 category/quán; chỉ cần 26 category phổ biến nhất để phủ 90% quán, 86 category để phủ 99%. Có lẫn nhãn không phải món ăn (Nightlife, Bars, Event Planning & Services) | Vector category cho mô hình content có thể rút gọn về khoảng 100 category mà gần như không mất độ phủ. Category hiếm dễ gây nhiễu |
| 8 | **Thuộc tính:** 10 thuộc tính gần như hằng số trong số quán có khai báo (`ambience_touristy` 0,3% True, `ambience_upscale` 0,7%, `parking_valet` 1,5%, …, `takeout` 96%). `wheelchair` 86% True nhưng 77% không khai báo | Thuộc tính gần hằng số không giúp phân biệt quán. **Thiếu không ngẫu nhiên:** quán thường chỉ khai báo khi giá trị là True, nên không được điền thiếu = False |
| 9 | **Giờ mở cửa:** 55% quán mở 7 ngày, 39% đóng sau 22h, mở 24h không đáng kể. Thứ 2 có 18% "không rõ" (do `"0:0-0:0"` của Yelp), các ngày khác khoảng 3% | Bộ lọc "đang mở" sẽ trả "không rõ" nhiều nhất vào Thứ 2. Cách `parsing.py` coi `"0:0-0:0"` là không rõ là đúng |
| 10 | `item_context`: 11,3% quán có < 5 review trước `CUTOFF`; 44% quán chạm trần 30 review của `review_doc` ⇒ độ dài văn bản **hai đỉnh** (đỉnh ~2.400 từ là hiệu ứng trần). Tip ngắn (trung vị 56 từ) | Độ dài `review_doc` tương quan với độ phổ biến cho tới khi chạm trần, nên vector TF-IDF của quán ít review sẽ nhiễu hơn. Phân tích nội dung ở GĐ 7 |

![](../../docs/eda_v2/figures/s2_interactions.png)

Tất cả hình của giai đoạn: [s2_bool_attributes](../../docs/eda_v2/figures/s2_bool_attributes.png), [s2_categories](../../docs/eda_v2/figures/s2_categories.png), [s2_enum_attributes](../../docs/eda_v2/figures/s2_enum_attributes.png), [s2_hours](../../docs/eda_v2/figures/s2_hours.png), [s2_interactions](../../docs/eda_v2/figures/s2_interactions.png), [s2_item_context](../../docs/eda_v2/figures/s2_item_context.png), [s2_restaurants_basic](../../docs/eda_v2/figures/s2_restaurants_basic.png), [s2_restaurants_top_cities](../../docs/eda_v2/figures/s2_restaurants_top_cities.png), [s2_users_join_year](../../docs/eda_v2/figures/s2_users_join_year.png)

## Giai đoạn 3 — Cấu trúc ma trận user × item

Notebook: [`03_matrix.ipynb`](03_matrix.ipynb). **Mục tiêu:** hiểu hình dạng của ma trận tương tác, là đầu vào của mọi mô hình collaborative filtering (ItemKNN, MF). Đơn vị là **cặp (user, nhà hàng) khác nhau**: review lặp lại cùng quán được tính một lần, giống `make_split`.

**Câu hỏi**

| # | Câu hỏi |
|---|---|
| Q3.1 | Ma trận thưa đến mức nào? |
| Q3.2 | Độ phổ biến của nhà hàng tập trung đến đâu (đuôi dài)? |
| Q3.3 | Mức độ hoạt động của user phân bố thế nào? Bao nhiêu user là "cold"? |
| Q3.4 | Nếu lọc k-core thì còn lại bao nhiêu dữ liệu? |
| Q3.5 | Trên ma trận fit mà mô hình thật sự dùng, ItemKNN (`k = 200`, `shrink = 10`) có đủ láng giềng không? |
| Q3.6 | User ít hoạt động có xu hướng chọn quán phổ biến hơn không (thiên lệch độ phổ biến)? |

**Kết quả → Hệ quả**

| # | Kết quả | Hệ quả cho mô hình / đánh giá |
|---|---|---|
| 1 | **Rất thưa:** mật độ 0,020% (toàn bộ) và 0,028% (ma trận fit); trung bình 3,4 quán/user | Đây là chế độ cực thưa. MF với nhiều nhân tố dễ overfit; cần regularization mạnh |
| 2 | **Đuôi dài phía nhà hàng:** Gini = 0,64; top 1% quán chiếm 15,3% tương tác, top 10% chiếm 50,8%; 16,9% quán có < 10 user | Baseline "phổ biến nhất" sẽ khá mạnh. Nên đo thêm coverage/novelty bên cạnh độ chính xác để thấy thiên lệch độ phổ biến |
| 3 | `MIN_ITEM_TRAIN = 10` loại **4.728 quán (27,9%)** khỏi universe của ma trận fit | Collaborative filtering không bao giờ gợi ý được các quán này. Mô hình content/KB là cách duy nhất phủ được chúng, nên đây là lý do cần kết hợp (hybrid) |
| 4 | **User:** 85,7% user là cold (≤ 4 quán) nhưng chỉ chiếm 37,9% tương tác; 0,63% user có ≥ 50 quán chiếm 18,4% tương tác. Trong ma trận fit, 57,4% user chỉ có đúng 1 quán | `COLD_USER_MAX = 4` chia user theo tỷ lệ 86/14: nhóm cold áp đảo về số người, nhóm warm áp đảo về dữ liệu. Kết quả đánh giá **phải** báo cáo riêng hai nhóm (protocol đã làm), vì trung bình chung bị nhóm cold chi phối |
| 5 | **k-core:** 5-core chỉ giữ 14,2% user (61,5% tương tác); 10-core giữ 5,4% user | Lọc k-core như nhiều bài báo sẽ xoá gần hết bài toán cold-start thực tế. Lựa chọn không lọc user của dự án là hợp lý, nhưng kết quả **không so sánh trực tiếp** được với các bài dùng k-core |
| 6 | **ItemKNN:** mỗi quán có nhiều quán đồng xuất hiện (trung vị 994; chỉ 9,3% quán có < 200), nên `k = 200` luôn được lấp đầy. Nhưng các láng giềng đó **yếu**: trung vị số user chung trong top-200 chỉ là **2**, nên hệ số shrinkage trung vị là 0,17; 65% quán không có láng giềng nào chung ≥ 10 user | Độ tương đồng chủ yếu dựa trên 1–3 user chung, nên nhiễu cao, đặc biệt với quán ít phổ biến (hình bên phải). Shrinkage là thành phần quan trọng. Giả thuyết để thử ở phần thí nghiệm: `k` nhỏ hơn hoặc `shrink` lớn hơn không làm giảm độ chính xác |
| 7 | **Thiên lệch độ phổ biến theo nhóm user — giả thuyết bị bác bỏ:** user ít hoạt động *không* chọn quán phổ biến hơn. Tỷ lệ tương tác vào top 10% quán là 48% ở user 1 quán và 54% ở user ≥ 50 quán | Cold user không "dễ đoán" bằng độ phổ biến hơn warm user. Khó khăn của cold user nằm ở việc thiếu lịch sử, không phải ở sở thích khác thường |

![](../../docs/eda_v2/figures/s3_item_knn_neighbours.png)

Tất cả hình của giai đoạn: [s3_item_knn_neighbours](../../docs/eda_v2/figures/s3_item_knn_neighbours.png), [s3_item_long_tail](../../docs/eda_v2/figures/s3_item_long_tail.png), [s3_k_core](../../docs/eda_v2/figures/s3_k_core.png), [s3_popularity_bias_by_activity](../../docs/eda_v2/figures/s3_popularity_bias_by_activity.png), [s3_user_activity](../../docs/eda_v2/figures/s3_user_activity.png)

## Giai đoạn 4 — Rating và tín hiệu "thích"

Notebook: [`04_ratings.ipynb`](04_ratings.ipynb). **Mục tiêu:** hiểu tín hiệu mà mô hình học và mà evaluator dùng làm nhãn. Dự án định nghĩa **"thích" ⇔ stars ≥ `LIKE_THRESHOLD` (= 4)**; mô hình implicit coi mọi review là tương tác, còn ItemKNN adjusted-cosine và MF explicit dùng giá trị stars.

**Câu hỏi**

| # | Câu hỏi |
|---|---|
| Q4.1 | User có thói quen chấm điểm khác nhau đến mức nào (user bias)? User ít review chấm khác user nhiều review không? |
| Q4.2 | Quán có điểm trung bình khác nhau ra sao? Quán phổ biến có được chấm cao hơn không? |
| Q4.3 | Ngưỡng tuyệt đối `stars ≥ 4` có hợp lý không, so với ngưỡng tương đối theo từng user? |
| Q4.4 | Ba nguồn điểm của quán (`yelp_stars`, `avg_review_stars`, trung bình từ `interactions`) khác nhau thế nào? Dùng `yelp_stars` có rò rỉ tương lai không? |

**Kết quả → Hệ quả**

| # | Kết quả | Hệ quả cho mô hình / đánh giá |
|---|---|---|
| 1 | **User chỉ có 1 review chấm cực đoan:** 71% là 1★ hoặc 5★ (so với 32% ở user ≥ 50 quán); 22,5% là 1★. Điểm trung bình tăng từ 3,57 (1 quán) lên khoảng 3,78 (≥ 5 quán) | Review đơn lẻ thường là phản ứng mạnh (rất hài lòng hoặc rất bực). Với cold user, một review 1★ là tín hiệu "**không** thích", nhưng mô hình implicit vẫn coi đó là tương tác dương |
| 2 | **User bias rõ:** trong 53.011 user có ≥ 5 quán, trung bình điểm của từng user trải từ 2,83 (p10) đến 4,62 (p90); trung bình user giải thích **22%** phương sai của stars. 4% user luôn chấm một mức | Nên chuẩn hoá theo user (trừ trung bình user) khi dùng stars, như adjusted cosine hoặc bias term trong MF. Với user luôn chấm một mức, adjusted cosine mất hết thông tin (dự án đã xử lý: đặt 0 thành 1e-3) |
| 3 | **Item bias:** độ lệch chuẩn điểm trung bình giữa các quán là 0,75 (quán có ≥ 10 user). Quán phổ biến được chấm cao hơn: Spearman ρ = 0,17; tỷ lệ thích tăng từ ~55% (D1–D4) lên 68% (D10) | Độ phổ biến và chất lượng đi cùng nhau, nên baseline "phổ biến nhất" càng mạnh khi đánh giá trên nhãn "thích" |
| 4 | **Ngưỡng `stars ≥ 4`:** 66% cặp là dương tính. So với ngưỡng tương đối (≥ trung bình của user), hai cách **đồng thuận 88,9%**; phần lệch chủ yếu là 4★ của user hay chấm cao (9,3%) | Ngưỡng tuyệt đối đơn giản và gần với ngưỡng tương đối nên chấp nhận được. Tỷ lệ thích ổn định giữa fit (65,8%) và target (66,8%), nên nhãn không trôi theo thời gian |
| 5 | **30,7% user trong target không có tương tác "thích" nào** | Những user này bị loại khỏi tập đánh giá (protocol chỉ giữ user có ≥ 1 tương tác liên quan). Kết quả đánh giá chỉ đại diện cho user có ít nhất một trải nghiệm tốt |
| 6 | `yelp_stars` = trung bình mọi review làm tròn 0,5 (khớp 95%). **Phép thử rò rỉ** trên 3.867 quán: tương quan Spearman với tỷ lệ thích trong target là 0,656 (`avg_review_stars`, chỉ quá khứ), 0,716 (`yelp_stars`, 2022), 0,735 (TB mọi thời gian) | `yelp_stars` / `yelp_review_count` **chứa thông tin tương lai** và mang lại lợi thế đáng kể (+0,06 ρ). Dùng ở serving thì được; trong đánh giá offline **bắt buộc** dùng `avg_review_stars` hoặc độ phổ biến tính từ fit |

![](../../docs/eda_v2/figures/s4_rating_sources.png)

Tất cả hình của giai đoạn: [s4_item_bias](../../docs/eda_v2/figures/s4_item_bias.png), [s4_rating_sources](../../docs/eda_v2/figures/s4_rating_sources.png), [s4_stars_by_user_activity](../../docs/eda_v2/figures/s4_stars_by_user_activity.png), [s4_user_bias](../../docs/eda_v2/figures/s4_user_bias.png)

## Giai đoạn 5 — Thời gian và kiểm chứng split

Notebook: [`05_temporal_split.ipynb`](05_temporal_split.ipynb). **Mục tiêu:** kiểm tra giao thức đánh giá theo thời gian của dự án (D4): fit = mọi tương tác trước `CUTOFF = 2019-07-01`; target = 6 tháng tiếp theo đến `TEST_END = 2020-01-01`.

**Câu hỏi**

| # | Câu hỏi |
|---|---|
| Q5.1 | Lượng review biến động thế nào theo thời gian? `CUTOFF`/`TEST_END` nằm ở đâu so với COVID? |
| Q5.2 | Giờ và thứ trong tuần có hợp lý không (kiểm tra việc đổi UTC → giờ địa phương, D7)? |
| Q5.3 | Điểm số có trôi theo thời gian không? |
| Q5.4 | Từ tương tác target đến tập đánh giá: mất bao nhiêu ở từng bước lọc? Tập đánh giá gồm những ai? |
| Q5.5 | Lịch sử của user đánh giá "cũ" đến mức nào so với `CUTOFF`? |
| Q5.6 | Nếu đổi `MIN_ITEM_TRAIN` hoặc `CUTOFF` thì tập đánh giá thay đổi ra sao? |
| Q5.7 | Lọc theo `is_open` (ảnh chụp 2022) sẽ ảnh hưởng tới tập đánh giá thế nào? |

**Kết quả → Hệ quả**

| # | Kết quả | Hệ quả cho đánh giá |
|---|---|---|
| 1 | Review tăng đều tới đỉnh 2018–2019 (khoảng 13–14 nghìn/tháng), rồi sụp vì COVID: tháng 4/2020 chỉ còn 28% so với tháng 4/2019. Target [07/2019, 01/2020) nằm **trọn trước COVID** | Lựa chọn `CUTOFF`/`TEST_END` tránh được cú sốc phân phối do COVID. Fit chiếm 81% dữ liệu; 175 nghìn review sau target không được dùng |
| 2 | Giờ viết review thấp nhất 4h, cao nhất 20h (chỉ 1,3% trong 3–6h); cuối tuần nhiều hơn | Việc đổi UTC → giờ New York (D7) là đúng |
| 3 | Điểm trôi nhẹ: trung bình 3,64 (2012) → 3,77 (2019), tỷ lệ thích 63,7% → 66,9% | Trôi chậm, không đáng kể trong cửa sổ 6 tháng. Không cần hiệu chỉnh theo thời gian |
| 4 | **Phễu đánh giá:** 72.064 cặp target → 23.246 cặp đánh giá (32,3%). Bước mất nhiều nhất là **user mới**: 52,8% user trong target chưa từng xuất hiện trong fit (mất 41,7% số cặp) | Đánh giá chỉ đo được user đã có lịch sử. Hơn một nửa user thực tế trong target là cold-start hoàn toàn (0 lịch sử), loại mà chỉ KB/độ phổ biến phục vụ được. Đây là lý do app yêu cầu đăng ký và khai báo sở thích |
| 5 | Trong số cặp của user đã biết, 12,5% rơi vào quán ngoài universe (`MIN_ITEM_TRAIN`); trong số cặp được thích, 5,6% là quay lại quán cũ | Khớp với GĐ 3 (27,9% quán bị loại) và GĐ 1 (3,1% revisit) |
| 6 | **Tập đánh giá:** 11.774 user, 53,3% là cold (≤ 4 quán), trung bình 2 cặp liên quan/user. User càng hoạt động càng dễ vào tập đánh giá: 1,6% user có 1 quán so với 39% user có ≥ 50 quán | Tập đánh giá **lệch về user hoạt động** so với toàn bộ user (cold chiếm 86% user fit nhưng 53% user đánh giá). Chỉ số trung bình sẽ lạc quan hơn thực tế, nên cần báo cáo theo nhóm |
| 7 | Lịch sử khá mới: trung vị 0,48 năm từ tương tác fit cuối đến `CUTOFF` (cold 0,85 năm, warm 0,25 năm); 9,6% user có lịch sử cũ hơn 3 năm | Phần lớn lịch sử còn phù hợp. Có thể thử trọng số theo thời gian, nhưng không phải ưu tiên |
| 8 | **Độ nhạy:** đổi `MIN_ITEM_TRAIN` 5 → 20 thay đổi số quán ±25% nhưng số user đánh giá chỉ thay đổi khoảng ±6%. Đổi `CUTOFF` (2018-07, 2019-01, 2019-07) giữ số user đánh giá trong khoảng 11,1–12,5 nghìn (mọi cấu hình) và tỷ lệ cold khoảng 53–54% | Giao thức **ổn định**, kết luận không phụ thuộc mạnh vào lựa chọn tham số. Có thể dùng các cutoff sớm hơn làm tập validation để chọn siêu tham số mà không chạm vào target |
| 9 | **`is_open`:** 35,3% quán trong universe đã đóng cửa tính đến 2022; 10,5% cặp đánh giá rơi vào các quán này; lọc theo `is_open` sẽ loại hẳn 7,6% user đánh giá | Xác nhận **không được** lọc `is_open` trong đánh giá offline (rò rỉ tương lai và làm méo tập đánh giá). Chỉ lọc ở serving |

![](../../docs/eda_v2/figures/s5_eval_funnel.png)

Tất cả hình của giai đoạn: [s5_eval_composition](../../docs/eda_v2/figures/s5_eval_composition.png), [s5_eval_funnel](../../docs/eda_v2/figures/s5_eval_funnel.png), [s5_history_staleness](../../docs/eda_v2/figures/s5_history_staleness.png), [s5_seasonality](../../docs/eda_v2/figures/s5_seasonality.png), [s5_sensitivity](../../docs/eda_v2/figures/s5_sensitivity.png), [s5_stars_drift](../../docs/eda_v2/figures/s5_stars_drift.png), [s5_timeline](../../docs/eda_v2/figures/s5_timeline.png)

## Giai đoạn 6 — Đặc trưng nhà hàng (content, KB)

Notebook: [`06_item_features.ipynb`](06_item_features.ipynb). **Mục tiêu:** đánh giá các đặc trưng phía quán (vị trí, category, thuộc tính, giá) có mang tín hiệu dự đoán sở thích không, và đặc trưng nào đáng tin để làm bộ lọc trong KB.

**Câu hỏi**

| # | Câu hỏi |
|---|---|
| Q6.1 | Quán phân bố trong không gian thế nào? |
| Q6.2 | User đi xa đến đâu? Quán user thích trong target có gần "vùng quen thuộc" của họ hơn mức ngẫu nhiên không? |
| Q6.3 | Category nào hay đi cùng nhau? Category nào được chấm cao/thấp? User có trung thành với category không? |
| Q6.4 | Thuộc tính nào liên quan tới điểm số? Việc thiếu thuộc tính có ngẫu nhiên không? |
| Q6.5 | Các thuộc tính có dư thừa (tương quan mạnh) với nhau không? |
| Q6.6 | Giá liên hệ thế nào với điểm và category? |

**Kết quả → Hệ quả**

| # | Kết quả | Hệ quả cho mô hình content / KB |
|---|---|---|
| 1 | Quán tập trung dày ở Center City (23,5% trong 5 km quanh City Hall) nhưng trải rộng tới khoảng 58 km; trung vị 18 km | Mặc định vị trí = City Hall chỉ phù hợp với khoảng ¼ số quán. App nên lấy vị trí thật của user |
| 2 | **User di chuyển trong phạm vi hẹp:** bán kính trung vị 2,3 km (p90 = 11 km, với user có ≥ 3 quán) | Khoảng cách là ràng buộc tự nhiên. Bán kính tìm kiếm mặc định của KB khoảng 5–10 km là hợp lý |
| 3 | **Phép thử khoảng cách — tín hiệu rất mạnh:** quán user thích trong target cách tâm lịch sử của họ trung vị **7,4 km**, so với 20,1 km (ngẫu nhiên theo độ phổ biến) và 24,5 km (ngẫu nhiên đều). 42% nằm trong 5 km, gấp đôi mức ngẫu nhiên theo độ phổ biến (20%) | Vị trí là đặc trưng phía quán **mạnh nhất**. Xếp hạng lại theo khoảng cách (hoặc thêm khoảng cách vào điểm số) có tiềm năng cải thiện rõ mọi mô hình CF. Đây là một hướng cải tiến nên thử |
| 4 | **Phép thử category — tín hiệu yếu:** 72,8% quán được thích có chung ≥ 1 category với lịch sử, so với 66,6% ở quán ngẫu nhiên theo độ phổ biến (chỉ +6 điểm %). Với cold user: 46,5% so với 38,2% | Mô hình content chỉ dựa trên category khó vượt baseline độ phổ biến. Cần thêm tín hiệu khác (văn bản review ở GĐ 7, vị trí) |
| 5 | Category hay đi cặp: Japanese + Sushi Bars (lift 17), Event Planning + Caterers (16), Nightlife + Bars (7) | Có nhiều category gần như trùng nghĩa. Khi dùng vector category, nên gộp các cặp này hoặc dùng TF-IDF để giảm trọng số category phổ biến |
| 6 | Điểm theo category chênh 1,3 sao: thấp nhất Fast Food (2,84), Burgers, Chicken Wings; cao nhất Food Trucks (4,14), Food Stands, Vegan, Bubble Tea | Category mang thông tin về *chất lượng kỳ vọng*, hữu ích làm prior cho quán ít review |
| 7 | **Thuộc tính:** với cả **34/34** thuộc tính, quán bỏ trống có trung vị số review chỉ bằng khoảng 46% quán có khai báo | Xác nhận thiếu **không ngẫu nhiên** (MNAR): bản thân việc "thiếu" đã là tín hiệu quán ít phổ biến. KB phải giữ trạng thái "không rõ" thay vì điền giá trị |
| 8 | Hiệu điểm theo thuộc tính: dương với `ambience_intimate` (+0,51), `ambience_hipster` (+0,44), `ambience_romantic` (+0,35); âm với `credit_cards` (−0,41), `happy_hour` (−0,41), `has_tv` (−0,26) | Phần lớn đây là **tương quan gây nhiễu** bởi loại quán (ví dụ `credit_cards`, `has_tv` hay gặp ở fast food và sports bar), không phải nhân quả. Không nên dùng thuộc tính để chấm "chất lượng"; chỉ dùng làm bộ lọc theo yêu cầu user |
| 9 | Thuộc tính dư thừa: `meal_breakfast`~`meal_brunch` (φ = 0,64), `reservations`~`table_service` (0,55), `ambience_casual`~`meal_lunch` (0,55) | Có thể gộp hoặc bỏ bớt khi đưa thuộc tính vào vector đặc trưng |
| 10 | Giá tăng thì điểm tăng: \$ 3,47 → \$\$ 3,54 → \$\$\$ 3,65 → \$\$\$\$ 3,82. Seafood/Bars đắt nhất, Fast Food/Coffee rẻ nhất | Giá cũng phản ánh loại quán, nên có tương quan với category |

![](../../docs/eda_v2/figures/s6_distance.png)

Tất cả hình của giai đoạn: [s6_attribute_corr](../../docs/eda_v2/figures/s6_attribute_corr.png), [s6_attribute_effects](../../docs/eda_v2/figures/s6_attribute_effects.png), [s6_category_lift](../../docs/eda_v2/figures/s6_category_lift.png), [s6_category_stars](../../docs/eda_v2/figures/s6_category_stars.png), [s6_distance](../../docs/eda_v2/figures/s6_distance.png), [s6_price](../../docs/eda_v2/figures/s6_price.png), [s6_spatial](../../docs/eda_v2/figures/s6_spatial.png)

## Giai đoạn 7 — Văn bản (item_context)

Notebook: [`07_text.ipynb`](07_text.ipynb). **Mục tiêu:** đánh giá văn bản review/tip (viết trước `CUTOFF`) như một nguồn đặc trưng cho mô hình content. Biểu diễn dùng chính `ContentIndex` của dự án (`recsys/models/content.py`): TF-IDF 1–2-gram trên `review_doc + tip_doc`, cùng các khối `cats` (category) và `attrs` (thuộc tính).

**Câu hỏi**

| # | Câu hỏi |
|---|---|
| Q7.1 | Độ phủ văn bản: quán trong và ngoài universe CF có văn bản không? |
| Q7.2 | Lượng văn bản phụ thuộc độ phổ biến thế nào? |
| Q7.3 | Văn bản có phân biệt được loại quán không (từ đặc trưng theo category, láng giềng gần nhất)? |
| Q7.4 | Văn bản có nhiễu (ngôn ngữ khác, URL) không? |
| Q7.5 | **Phép thử tín hiệu:** xếp hạng quán theo độ tương đồng văn bản với lịch sử user có tốt hơn category, thuộc tính, độ phổ biến, khoảng cách không? |

**Kết quả → Hệ quả**

| # | Kết quả | Hệ quả cho mô hình content / hybrid |
|---|---|---|
| 1 | **Độ phủ:** 100% quán trong universe CF có review trước `CUTOFF`. Trong 4.728 quán **ngoài** universe, 73,3% (khoảng 3.470 quán) vẫn có văn bản | Content dựa trên văn bản phủ được khoảng ¾ số quán mà CF bỏ sót. 1.287 quán không có văn bản nào chỉ còn category/thuộc tính |
| 2 | Lượng văn bản tăng theo độ phổ biến rồi bão hoà ở trần 30 review: trung vị 246 từ / 97 term (1–4 review) so với 2.918 từ / 945 term (≥ 30 review) | Vector của quán ít review rất thưa nên độ tương đồng kém tin cậy. Đây là "cold-start phía văn bản" |
| 3 | **Văn bản phân biệt tốt loại quán:** term đặc trưng đúng chủ đề (Japanese: sushi, sashimi, miso; Vegan: seitan, kale, smoothie). Láng giềng gần nhất hợp lý (Vedge → Horizons, Flora, V Street; Morimoto → các quán sushi). Văn bản còn bắt được *phong cách* vượt ra ngoài category (Barbuzzo [Pizza] → các wine bar Địa Trung Hải) | TF-IDF trên review là biểu diễn có ý nghĩa. Nhãn "Coffee & Tea" lẫn cả cửa hàng tiện lợi/trạm xăng (Wawa, gas) |
| 4 | Ít nhiễu: gần như toàn tiếng Anh (3 tài liệu có > 5% ký tự ngoài ASCII); 5% tài liệu có URL | Không cần tiền xử lý thêm |
| 5 | **Phép thử tín hiệu (AUC trên 23.246 cặp đánh giá):** khoảng cách **0,790** > độ phổ biến 0,756 > text 0,709 > attrs 0,637 > cats 0,579 | Không tín hiệu nội dung đơn lẻ nào vượt được độ phổ biến hay khoảng cách. Category là yếu nhất, khớp với GĐ 6 |
| 6 | Text mạnh hơn hẳn ở warm user (0,744, gần độ phổ biến 0,759) so với cold user (0,656). Khoảng cách và độ phổ biến gần như không phụ thuộc lịch sử (cold ≈ warm) | Với cold user, nên ưu tiên độ phổ biến và khoảng cách. Hồ sơ văn bản chỉ có ích khi user đã có vài quán. Gợi ý thí nghiệm: hybrid kết hợp text + độ phổ biến + khoảng cách, với trọng số phụ thuộc độ dài lịch sử |

![](../../docs/eda_v2/figures/s7_signal_auc.png)

Tất cả hình của giai đoạn: [s7_signal_auc](../../docs/eda_v2/figures/s7_signal_auc.png), [s7_text_volume](../../docs/eda_v2/figures/s7_text_volume.png)

## Giai đoạn 8 — Tổng hợp và khuyến nghị

Notebook: [`08_summary.ipynb`](08_summary.ipynb).

### Đối chiếu tham số với bằng chứng

| tham số                       | giá trị                 | kết luận                          | bằng chứng                                                                                                                                        |
|:------------------------------|:------------------------|:----------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------|
| LIKE_THRESHOLD                | 4                       | Giữ                               | 66,0% cặp dương tính; đồng thuận 88,9% với ngưỡng tương đối theo user; ổn định giữa fit (65,8%) và target (66,8%)                                 |
| MIN_ITEM_TRAIN                | 10                      | Giữ                               | loại 4.728 quán khỏi universe CF, nhưng đổi 5 → 20 chỉ làm số user đánh giá dao động 11.080–12.219; 73,3% quán bị loại vẫn có văn bản cho content |
| COLD_USER_MAX                 | 4                       | Giữ, báo cáo theo nhóm            | 85,7% user là cold nhưng chỉ 37,9% tương tác; 53,3% user đánh giá là cold                                                                         |
| CUTOFF / TEST_END             | 2019-07-01 / 2020-01-01 | Giữ                               | target nằm trọn trước COVID (tháng 4/2020 chỉ còn 28,2% so với 4/2019); đổi cutoff 2018-07 → 2019-07 giữ số user đánh giá trong 10.807–12.518     |
| CITY_CENTER (vị trí mặc định) | (39.9526, -75.1652)     | Chỉ dùng làm dự phòng             | chỉ 23,5% quán trong 5 km quanh City Hall; bán kính di chuyển trung vị 2,3 km                                                                     |
| REVIEWS_PER_DOC (etl.py)      | 30                      | Giữ                               | 44,2% quán chạm trần; vector TF-IDF đã bão hoà sau khoảng 30 review                                                                               |
| ItemKNN k / shrink            | 200 / 10                | Nên thử k nhỏ hơn, shrink lớn hơn | trung vị số user chung trong top-200 láng giềng = 2 (shrink ≈ 0,17); 65,0% quán không có láng giềng nào chung ≥ 10 user                           |
| Content weights (run.py)      | text = 1                | Nên thử hybrid                    | AUC: text 0,709 < độ phổ biến 0,756 < khoảng cách 0,790                                                                                           |

### Rủi ro rò rỉ thông tin tương lai

| cột               | nơi dùng                                     | bằng chứng                                                                           | quy tắc                                                               |
|:------------------|:---------------------------------------------|:-------------------------------------------------------------------------------------|:----------------------------------------------------------------------|
| yelp_stars        | kb.py (serving)                              | Spearman với tỷ lệ thích trong target: 0,716 so với 0,656 của điểm chỉ dùng quá khứ  | Không dùng trong đánh giá offline; thay bằng avg_review_stars         |
| yelp_review_count | kb.py (serving, khi không truyền popularity) | = số user khác nhau tính đến 2022 (khớp 99,7%)                                       | Đánh giá offline dùng độ phổ biến tính từ fit (split.item_popularity) |
| is_open           | service.py, kb.py (serving)                  | 35,3% quán universe đã đóng tính đến 2022; lọc sẽ bỏ 10,4% cặp và 7,6% user đánh giá | Chỉ lọc ở serving                                                     |

### Hướng thí nghiệm đề xuất

|   # | giả thuyết                                                                                        | căn cứ                                                                                       |
|----:|:--------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------|
|   1 | Xếp hạng lại kết quả CF theo khoảng cách tới vùng quen thuộc của user cải thiện độ chính xác      | quán được thích cách tâm user trung vị 7,4 km so với 20,1 km; AUC khoảng cách 0,790 cao nhất |
|   2 | Hybrid text + độ phổ biến + khoảng cách, trọng số theo độ dài lịch sử, vượt Content chỉ dùng text | text: cold 0,656 và warm 0,744; độ phổ biến và khoảng cách gần như không đổi giữa hai nhóm   |
|   3 | ItemKNN với k nhỏ hơn hoặc shrink lớn hơn không kém (hoặc tốt hơn) cấu hình hiện tại              | láng giềng chủ yếu dựa trên 2 user chung                                                     |
|   4 | Với mô hình implicit, bỏ review ≤ 2★ khỏi tương tác dương giúp ích cho cold user                  | user chỉ có 1 review chấm cực đoan (1★ hoặc 5★) 71,0%                                        |
|   5 | Dùng cutoff sớm hơn (2019-01) làm tập validation để chọn siêu tham số                             | thành phần tập đánh giá ổn định giữa các cutoff (GĐ 5)                                       |

### Lỗi dữ liệu ghi nhận (chưa sửa ETL)

| Lỗi | Quy mô | Ảnh hưởng | Đề xuất |
|---|---|---|---|
| Review trùng tuyệt đối | 5 dòng | không (split khử trùng theo cặp) | có thể khử trùng trong ETL |
| `state = NV` cho quán ở Mount Laurel, NJ | 1 quán | chỉ hiển thị | sửa thành NJ trong ETL |
| Review trước `yelping_since` | 8 user | không (cột không được dùng) | ghi nhận |
| Quán không có category riêng | 46 quán | content dùng văn bản/thuộc tính | giữ nguyên |
| `"0:0-0:0"` trong giờ mở cửa | 18,1% quán vào Thứ 2 | ETL đã coi là "không rõ" | giữ nguyên |
