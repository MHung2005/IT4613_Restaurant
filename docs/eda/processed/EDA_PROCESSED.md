# EDA — đầu ra của ETL (`data/processed/`)

> Sinh tự động bởi `scripts/eda_processed.py` từ 4 bảng do `python -m recsys.data.etl` tạo ra. Bổ sung cho [EDA_PHILADELPHIA.md](../philadelphia/EDA_PHILADELPHIA.md) (đầu vào của ETL): ở đây kiểm tra kết quả sau khi parse attributes/hours, đổi giờ UTC → `America/New_York` và cắt văn bản theo `CUTOFF = 2019-07-01`.

## 1. Quy mô và toàn vẹn khoá

| bảng | số dòng | khoá duy nhất |
|:--|--:|:--:|
| `restaurants` | 16,944 | ✅ |
| `users` | 370,225 | ✅ |
| `interactions` | 1,320,592 | ✅ |
| `item_context` | 16,944 | — |

- `interactions.user_id` không có trong `users`: 0; `business_id` không có trong `restaurants`: 0.
- User không có review nào: 0; quán không có review nào: 0.
- Giá trị null trong `interactions`: 0. User thiếu tên: 0.

## 2. Nhà hàng sau khi parse (D7, D8)

- 11,191 quán còn mở. Bang: PA 12,641, NJ 3,341, DE 961, NV 1.
- 39 cột thuộc tính đã chuẩn hoá. Số thuộc tính biết giá trị mỗi quán: trung vị 29, p90 37, max 39; 218 quán không có thuộc tính nào.
- Giá (`price`): 1.0: 6,172, 2.0: 7,494, 3.0: 646, 4.0: 66, nan: 2,566 (`nan` = không rõ).

### Thuộc tính boolean: tỉ lệ biết giá trị và tỉ lệ True (trong số đã biết)

| cột | biết giá trị % | True % |
|:--|--:|--:|
| `takeout` | 92.2 | 96.1 |
| `delivery` | 87.4 | 66.4 |
| `reservations` | 81.3 | 37.2 |
| `outdoor_seating` | 79.9 | 38.8 |
| `good_for_kids` | 77.7 | 83.2 |
| `good_for_groups` | 78.5 | 82.5 |
| `has_tv` | 78.7 | 73.8 |
| `bike_parking` | 66.3 | 72.0 |
| `caters` | 64.9 | 64.0 |
| `table_service` | 34.3 | 65.0 |
| `wheelchair` | 23.4 | 85.9 |
| `happy_hour` | 21.3 | 63.1 |
| `dogs_allowed` | 17.1 | 16.1 |
| `credit_cards` | 90.7 | 94.1 |
| `ambience_romantic` | 71.8 | 1.8 |
| `ambience_intimate` | 70.4 | 2.4 |
| `ambience_classy` | 71.4 | 15.8 |
| `ambience_hipster` | 71.2 | 2.0 |
| `ambience_divey` | 70.8 | 2.3 |
| `ambience_touristy` | 72.5 | 0.3 |
| `ambience_trendy` | 69.4 | 5.0 |
| `ambience_upscale` | 72.7 | 0.7 |
| `ambience_casual` | 73.7 | 48.4 |
| `meal_breakfast` | 47.6 | 10.9 |
| `meal_brunch` | 45.8 | 9.7 |
| `meal_lunch` | 46.4 | 50.7 |
| `meal_dinner` | 48.9 | 48.9 |
| `meal_latenight` | 45.1 | 5.4 |
| `meal_dessert` | 44.7 | 5.5 |
| `parking_garage` | 83.6 | 3.8 |
| `parking_street` | 82.7 | 36.3 |
| `parking_validated` | 83.6 | 1.2 |
| `parking_lot` | 84.4 | 45.9 |
| `parking_valet` | 86.4 | 1.5 |

### Thuộc tính enum

- `alcohol`: none 8,960, nan 3,925, full_bar 3,529, beer_and_wine 530
- `wifi`: free 6,282, no 5,696, nan 4,888, paid 78
- `noise`: average 7,629, nan 5,718, quiet 2,532, loud 762, very_loud 303
- `attire`: casual 12,379, nan 4,311, dressy 232, formal 22

### Giờ mở cửa

- 84.4% quán có `hours`. Trạng thái theo (quán, ngày): open 88,458, closed 6,419, unknown (0:0-0:0) 5,258.
- 9.2% ngày mở cửa là ca qua đêm (đóng sau 0h).
- Tỉ lệ quán (có `hours`) mở theo thứ: Mon 65.9%, Tue 89.1%, Wed 94.3%, Thu 95.8%, Fri 96.1%, Sat 93.9%, Sun 83.3%.

### Category

- 511 loại (đã bỏ `Restaurants`, `Food`); mỗi quán trung vị 3, p90 6, max 34; 46 quán không còn category nào.
- Phổ biến nhất: Pizza (2,989), Sandwiches (2,926), Nightlife (2,405), American (Traditional) (2,373), Bars (2,296), Italian (2,057), American (New) (1,931), Breakfast & Brunch (1,805), Coffee & Tea (1,462), Burgers (1,411).

## 3. Tương tác (review)

- 2005-02-15 → 2022-01-19 (giờ địa phương). 370,225 user × 16,944 quán, mật độ 0.0203%.
- Review/user: trung vị 1.0, p90 6.0, max 1,702.0; 56.9% user chỉ có 1 review.
- Review/quán: trung vị 32.0, p90 181.0, max 5,778.0.
- Cặp (user, quán) lặp: 42,641 (3.35%), được gộp ở bước chia tập.
- Sao: 1★ 160,344, 2★ 121,680, 3★ 166,106, 4★ 340,435, 5★ 532,027; relevant (≥ 4★) 66.1%.
- Giờ địa phương có nhiều review nhất: 20h. Theo thứ: Mon 189,950, Tue 168,499, Wed 169,437, Thu 163,613, Fri 178,989, Sat 216,563, Sun 233,541.

| giờ (local) | review |
|--:|--:|
| 0 | 31,067 |
| 1 | 17,537 |
| 2 | 10,644 |
| 3 | 6,427 |
| 4 | 4,893 |
| 5 | 5,300 |
| 6 | 10,014 |
| 7 | 21,380 |
| 8 | 38,836 |
| 9 | 58,494 |
| 10 | 68,672 |
| 11 | 75,209 |
| 12 | 80,587 |
| 13 | 86,194 |
| 14 | 84,268 |
| 15 | 79,432 |
| 16 | 78,722 |
| 17 | 76,479 |
| 18 | 82,741 |
| 19 | 92,379 |
| 20 | 95,621 |
| 21 | 91,181 |
| 22 | 73,397 |
| 23 | 51,118 |

## 4. Các giai đoạn của giao thức đánh giá (D4)

| giai đoạn | review | user | quán | ≥ 4★ % |
|:--|--:|--:|--:|--:|
| train (< 2019-01-01) | 994,992 | 277,733 | 15,276 | 65.7 |
| val (2019-01 → 2019-06) | 77,428 | 42,131 | 9,644 | 67.0 |
| test (2019-07 → 2019-12) | 73,152 | 40,735 | 9,622 | 66.7 |
| gap (2020-01 → 2020-02) | 22,097 | 14,261 | 6,501 | 66.9 |
| covid test (2020-03 → 2022-01) | 152,923 | 72,371 | 11,086 | 67.4 |

Với mốc `CUTOFF = 2019-07-01` (model trên web và lần fit cho test):
- 1,034,801 cặp fit sau khi gộp; không gian item (≥ 10 user) = 12,216 quán; 296,470 user, trong đó 85.7% là user lạnh (≤ 4 tương tác).
- Target 2019-07-01 → 2020-01-01: 73,152 review; 88.5% thuộc không gian item, 58.5% đến từ user đã có trong tập fit.

## 5. Người dùng

- `yelping_since`: 2004-10-12 → 2022-01-19.
- Năm tham gia: 2004 24, 2005 223, 2006 1,177, 2007 3,440, 2008 7,230, 2009 15,029, 2010 23,672, 2011 37,151, 2012 40,249, 2013 41,577, 2014 43,455, 2015 43,641, 2016 37,187, 2017 25,404, 2018 21,712, 2019 16,285, 2020 6,834, 2021 5,633, 2022 302.

## 6. Ngữ cảnh văn bản của quán (`item_context`, chỉ văn bản trước 2019-07-01, D9)

- 92.4% quán có review, 82.2% có tip; 1,262 quán không có văn bản nào (chỉ dựa được vào thuộc tính/category).
- Số review/quán: trung vị 23, p90 149, max 5,036. Số tip/quán: trung vị 4, p90 22, max 693.
- Độ dài `review_doc` (ký tự, quán có văn bản): trung vị 11,424, p90 18,829, max 44,211. `tip_doc`: trung vị 322, p90 1,547, max 5,813.
- Sao trung bình theo quán: trung vị 3.60, p90 4.43, max 5.00.
- Số snippet mỗi quán: 0: 1,287, 1: 52, 2: 100, 3: 15,505.
- Đối chiếu với `interactions`: tổng `n_reviews` lệch 0 so với số review trước mốc (0 quán lệch) → hai bảng nhất quán.
