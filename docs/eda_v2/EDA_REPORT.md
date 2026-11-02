# Báo cáo EDA — dữ liệu đã xử lý (vùng Philadelphia)

Báo cáo khám phá dữ liệu cho hệ gợi ý nhà hàng trên Yelp Open Dataset. Đối tượng phân tích là 4 bảng trong
`data/processed/`, tức đúng dữ liệu mà các mô hình sử dụng. Mọi con số được sinh tự động từ `docs/eda_v2/stats.json`
(notebook `notebooks/eda/01–07`); báo cáo này do `08_summary.ipynb` tạo ra. Chạy lại: `make eda`.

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

## 1. Chất lượng và toàn vẹn — `01_quality.ipynb`

- Khoá duy nhất; tham chiếu giữa 4 bảng khớp hoàn toàn; `item_context` khớp 100% với số review và điểm trung bình
  tính lại từ `interactions` trước `CUTOFF`; không snippet nào sau `CUTOFF`.
- `yelp_review_count` thực chất là **số user khác nhau** (khớp 99,7%), không phải số review.
- 10/52 cột của `restaurants` thiếu ≥ 50%; 2.639 quán không có giờ mở cửa.
- 3,4% cặp (user, quán) có review lặp lại (trung vị cách nhau 191 ngày).
  Khử trùng giữ review cuối là hợp lý.
- Lỗi nhỏ, chỉ ghi nhận: 5 dòng trùng tuyệt đối; 8 user có review trước ngày tham gia;
  1 quán ở NJ bị ghi `state = NV`; 46 quán không có category riêng.

![](figures/s1_restaurants_null_rate.png)

## 2. Phân phối từng bảng — `02_univariate.ipynb`

- Rating hình chữ J: 40,3% là 5★, 66,1% ≥ 4★.
- 56,9% user chỉ có 1 review; 34,0% quán đã đóng cửa tính đến 2022.
- 511 category nhưng 86 category phổ biến nhất đã phủ 99% số quán.
- 10 thuộc tính gần như hằng số (< 5% hoặc > 95% True); Thứ 2 có
  18,1% giờ "không rõ" do chuỗi `"0:0-0:0"` của Yelp.

![](figures/s2_interactions.png)

## 3. Cấu trúc ma trận user × item — `03_matrix.ipynb`

- `MIN_ITEM_TRAIN = 10` loại 4.728 quán khỏi universe CF; trong ma trận fit,
  57,4% user chỉ có 1 quán.
- 5-core chỉ giữ 14,2% user, nên dự án không lọc k-core phía user. Kết quả vì thế không so trực tiếp được với các bài báo dùng k-core.
- ItemKNN: láng giềng có nhiều nhưng yếu. Trung vị chỉ 2 user chung trong top-200 láng giềng.
- User ít hoạt động **không** chọn quán phổ biến hơn: 48,1% tương tác vào top 10% quán
  (user 1 quán) so với 53,9% (user ≥ 50 quán).

![](figures/s3_item_knn_neighbours.png)

## 4. Rating và nhãn "thích" — `04_ratings.ipynb`

- User có 1 review chấm cực đoan: 71,0% là 1★ hoặc 5★
  (so với 31,8% ở user ≥ 50 quán).
- Trung bình theo user giải thích 22,1% phương sai của stars, nên cần chuẩn hoá theo user.
- Quán phổ biến được thích nhiều hơn: 56,9% (decile ít phổ biến nhất)
  → 68,5% (decile phổ biến nhất).
- 30,6% user trong target không có tương tác "thích" nào, nên bị loại khỏi tập đánh giá.

![](figures/s4_rating_sources.png)

## 5. Thời gian và giao thức đánh giá — `05_temporal_split.ipynb`

Phễu từ tương tác target đến cặp đánh giá:

| Bước | Số cặp |
|---|---|
| 1. cặp target | 72.064 |
| 2. user đã biết | 42.045 |
| 3. quán trong universe | 36.805 |
| 4. được thích | 24.632 |
| 5. chưa thấy trong fit | 23.246 |

- 53,3% user đánh giá là cold, trong khi cold chiếm 85,7% user fit.
  Chỉ 1,6% user có 1 quán lọt vào tập đánh giá, so với 39,2% user có ≥ 50 quán.
- Lịch sử khá mới: trung vị 0,48 năm từ tương tác fit cuối tới `CUTOFF`.
- Giờ địa phương hợp lý (thấp nhất 4h, cao nhất 20h); điểm trôi rất chậm theo năm.

![](figures/s5_eval_funnel.png)

## 6. Đặc trưng nhà hàng — `06_item_features.ipynb`

- Bán kính di chuyển trung vị 2,3 km. Quán được thích nằm trong 5 km quanh tâm user:
  41,9%, so với 19,9% nếu chọn ngẫu nhiên theo độ phổ biến.
- Chung category với lịch sử: 72,8% so với
  66,6% ngẫu nhiên, nên tín hiệu category yếu.
- Thiếu thuộc tính **không ngẫu nhiên**: ở 34/34 thuộc tính,
  quán bỏ trống có trung vị số review chỉ bằng 46% quán có khai báo.

![](figures/s6_distance.png)

## 7. Văn bản — `07_text.ipynb`

- 73,3% quán ngoài universe CF vẫn có văn bản, nên content bù được phần lớn chỗ CF bỏ sót.
- Phép thử tín hiệu: AUC xếp hạng quán được thích trong target (23.246 cặp; 0,5 = ngẫu nhiên):

| tín hiệu    |   cold |   warm |   tất cả |
|:------------|-------:|-------:|---------:|
| khoảng cách |  0,787 |  0,793 |    0,790 |
| độ phổ biến |  0,752 |  0,759 |    0,756 |
| text        |  0,656 |  0,744 |    0,709 |
| attrs       |  0,602 |  0,660 |    0,637 |
| cats        |  0,547 |  0,600 |    0,579 |

![](figures/s7_signal_auc.png)

## 8. Đối chiếu tham số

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

## 9. Rủi ro rò rỉ

| cột               | nơi dùng                                     | bằng chứng                                                                           | quy tắc                                                               |
|:------------------|:---------------------------------------------|:-------------------------------------------------------------------------------------|:----------------------------------------------------------------------|
| yelp_stars        | kb.py (serving)                              | Spearman với tỷ lệ thích trong target: 0,716 so với 0,656 của điểm chỉ dùng quá khứ  | Không dùng trong đánh giá offline; thay bằng avg_review_stars         |
| yelp_review_count | kb.py (serving, khi không truyền popularity) | = số user khác nhau tính đến 2022 (khớp 99,7%)                                       | Đánh giá offline dùng độ phổ biến tính từ fit (split.item_popularity) |
| is_open           | service.py, kb.py (serving)                  | 35,3% quán universe đã đóng tính đến 2022; lọc sẽ bỏ 10,4% cặp và 7,6% user đánh giá | Chỉ lọc ở serving                                                     |

## 10. Hướng thí nghiệm đề xuất

|   # | giả thuyết                                                                                        | căn cứ                                                                                       |
|----:|:--------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------|
|   1 | Xếp hạng lại kết quả CF theo khoảng cách tới vùng quen thuộc của user cải thiện độ chính xác      | quán được thích cách tâm user trung vị 7,4 km so với 20,1 km; AUC khoảng cách 0,790 cao nhất |
|   2 | Hybrid text + độ phổ biến + khoảng cách, trọng số theo độ dài lịch sử, vượt Content chỉ dùng text | text: cold 0,656 và warm 0,744; độ phổ biến và khoảng cách gần như không đổi giữa hai nhóm   |
|   3 | ItemKNN với k nhỏ hơn hoặc shrink lớn hơn không kém (hoặc tốt hơn) cấu hình hiện tại              | láng giềng chủ yếu dựa trên 2 user chung                                                     |
|   4 | Với mô hình implicit, bỏ review ≤ 2★ khỏi tương tác dương giúp ích cho cold user                  | user chỉ có 1 review chấm cực đoan (1★ hoặc 5★) 71,0%                                        |
|   5 | Dùng cutoff sớm hơn (2019-01) làm tập validation để chọn siêu tham số                             | thành phần tập đánh giá ổn định giữa các cutoff (GĐ 5)                                       |

## 11. Lỗi dữ liệu ghi nhận (chưa sửa ETL)

| Lỗi | Quy mô | Ảnh hưởng | Đề xuất |
|---|---|---|---|
| Review trùng tuyệt đối | 5 dòng | không (split khử trùng theo cặp) | có thể khử trùng trong ETL |
| `state = NV` cho quán ở Mount Laurel, NJ | 1 quán | chỉ hiển thị | sửa thành NJ trong ETL |
| Review trước `yelping_since` | 8 user | không (cột không được dùng) | ghi nhận |
| Quán không có category riêng | 46 quán | content dùng văn bản/thuộc tính | giữ nguyên |
| `"0:0-0:0"` trong giờ mở cửa | 18,1% quán vào Thứ 2 | ETL đã coi là "không rõ" | giữ nguyên |
