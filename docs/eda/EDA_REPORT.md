# Báo cáo EDA — Yelp Open Dataset (Pha 0)

> Sinh tự động bởi `scripts/eda.py`. Mọi con số dưới đây được tính trực tiếp từ dữ liệu thô trong `data/raw/`; không dùng số liệu giới thiệu của Yelp.

## 1. Tổng quan các file

| bảng                        |    số dòng | số ID khác nhau   | ngày nhỏ nhất       | ngày lớn nhất       |
|:----------------------------|-----------:|:------------------|:--------------------|:--------------------|
| business                    |    150,346 | 150346            | NaT                 | NaT                 |
| review                      |  6,990,280 | 6990280           | 2005-02-16 03:23:22 | 2022-01-19 19:48:45 |
| user                        |  1,987,897 | 1987897           | 2004-10-12 08:46:11 | 2022-01-19 17:15:47 |
| tip                         |    908,915 | <NA>              | 2009-04-16 13:11:49 | 2022-01-19 20:38:55 |
| checkin (đã tách timestamp) | 13,356,875 | 131930            | 2009-12-30 02:53:27 | 2022-01-19 16:48:37 |

Kích thước file JSON (GB): `yelp_academic_dataset_business.json` 0.12, `yelp_academic_dataset_checkin.json` 0.29, `yelp_academic_dataset_review.json` 5.34, `yelp_academic_dataset_tip.json` 0.18, `yelp_academic_dataset_user.json` 3.36

Toàn vẹn tham chiếu: review không có business = 0; review không có user = 33; tip không có user = 0; review có sao ngoài [1,5] = 0.

## 2. Nhà hàng và vùng đô thị

Doanh nghiệp có category `Restaurants`: **52,268 / 150,346** (34.8%). Vùng đô thị được xác định bằng dữ liệu: gom các ô lưới 0,5° có ≥ 50 doanh nghiệp liền kề nhau, đặt tên theo (city, state) phổ biến nhất.

| metro             | states            |   restaurants |      open_now |   reviews |   users |   density_% |   kcore_users |   kcore_items |   kcore_inter |
|:------------------|:------------------|--------------:|--------------:|----------:|--------:|------------:|--------------:|--------------:|--------------:|
| Philadelphia, PA  | DE,NJ,NV,PA       |        16,944 |     1.119e+04 | 1,320,594 | 370,227 |     0.02105 |     5.077e+04 |      1.15e+04 |     7.512e+05 |
| Tampa, FL         | FL,MT             |         8,732 | 5,920         |   792,139 | 253,875 |     0.03573 |     2.983e+04 |  6,224        |     4.124e+05 |
| New Orleans, LA   | LA                |         3,640 | 2,343         |   558,340 | 221,333 |     0.0693  |     2.154e+04 |  2,550        |     2.371e+05 |
| Nashville, TN     | NC,TN             |         4,351 | 3,028         |   434,697 | 169,129 |     0.05907 |     1.571e+04 |  2,909        |     1.896e+05 |
| Saint Louis, MO   | HI,IL,MO,XMS      |         5,187 | 3,411         |   389,674 | 122,746 |     0.0612  |     1.401e+04 |  3,397        |     2.028e+05 |
| Indianapolis, IN  | IN                |         4,150 | 2,836         |   335,843 |  94,917 |     0.08526 |     1.201e+04 |  2,925        |     1.933e+05 |
| Tucson, AZ        | AZ,CO             |         2,666 | 1,798         |   266,720 |  85,085 |     0.1176  |     1.009e+04 |  1,937        |     1.393e+05 |
| Reno, NV          | NV                |         1,664 | 1,069         |   243,315 |  86,750 |     0.1686  | 8,657         |  1,354        |     1.179e+05 |
| Santa Barbara, CA | CA                |         1,155 |   666         |   210,567 | 105,940 |     0.1721  | 6,364         |    904        |     6.763e+04 |
| Boise, ID         | ID                |         1,302 |   940         |   100,065 |  37,870 |     0.2029  | 3,690         |    889        |     4.397e+04 |
| Edmonton, AB      | AB                |         2,410 | 1,734         |    68,882 |  16,492 |     0.1733  | 2,216         |  1,210        |     3.72e+04  |
| (rải rác)         | AZ,CA,IL,MO,NV,TN |            67 |    51         |     3,635 |   3,199 |     1.696   |   nan         |    nan        |   nan         |

*`kcore_*`: kích thước sau lọc lặp (user ≥ 5, nhà hàng ≥ 10 tương tác, mỗi cặp user–quán tính 1 lần).*

**Vùng ứng viên (k-core lớn nhất): Philadelphia, PA.** Các mục 3–9 phân tích sâu vùng này.

![reviews per year](figures/reviews_per_year.png)

## 3. Độ thưa và phân bố tương tác — Philadelphia, PA

Review: 1,320,594; cặp (user, quán) khác nhau: 1,271,696; cặp có > 1 review: **42,641** (3.35%) → khi xây interactions cần gộp (đề xuất giữ review mới nhất).

| lọc                     |   users |   items |   interactions |   density_% |   tb/user |   tb/item |
|:------------------------|--------:|--------:|---------------:|------------:|----------:|----------:|
| không lọc               | 370,227 |  16,944 |      1,271,696 |       0.020 |     3.435 |    75.053 |
| k-core user≥2, item≥2   | 156,894 |  16,923 |      1,058,348 |       0.040 |     6.746 |    62.539 |
| k-core user≥3, item≥5   |  97,208 |  15,678 |        934,795 |       0.061 |     9.616 |    59.625 |
| k-core user≥5, item≥5   |  52,529 |  14,951 |        781,583 |       0.100 |    14.879 |    52.276 |
| k-core user≥5, item≥10  |  50,770 |  11,496 |        751,213 |       0.129 |    14.796 |    65.346 |
| k-core user≥10, item≥10 |  20,048 |   9,693 |        538,353 |       0.277 |    26.853 |    55.540 |
| k-core user≥10, item≥20 |  17,382 |   6,039 |        463,977 |       0.442 |    26.693 |    76.830 |

| phân vị   |   review/user |   review/quán |
|:----------|--------------:|--------------:|
| p25       |           1.0 |          13.0 |
| p50       |           1.0 |          31.0 |
| p75       |           3.0 |          77.0 |
| p90       |           6.0 |         173.0 |
| p99       |          36.0 |         640.0 |
| max       |       1,198.0 |       5,721.0 |
| mean      |           3.4 |          75.1 |

Tỷ lệ user chỉ có **1** review nhà hàng trong vùng: **57.6%**; ≥ 5 review: 14.3%.

![degree ccdf](figures/degree_ccdf.png)

![stars](figures/stars.png)

Tỷ lệ stars ≥ 4: **66.0%** → nhãn `liked = stars ≥ 4` rất lệch dương; phản hồi âm (1–2★) chỉ chiếm 21.4%.

## 4. Thời gian và đề xuất chia tập

Chia theo thời gian toàn cục trên k-core (5, 10) tại phân vị 80% / 90% của ngày review:

| tập   | từ         | đến        |   interactions |   users |   % user có trong train |   % user có ≥5 tương tác train |   % item có trong train |
|:------|:-----------|:-----------|---------------:|--------:|------------------------:|-------------------------------:|------------------------:|
| train | 2005-05-25 | 2019-02-18 |        600,970 |  47,072 |                   100.0 |                           83.8 |                   100.0 |
| val   | 2019-02-18 | 2020-02-23 |         75,121 |  18,961 |                    87.9 |                           57.2 |                    90.5 |
| test  | 2020-02-23 | 2022-01-19 |         75,122 |  16,806 |                    82.6 |                           51.8 |                    81.2 |

*Lưu ý: k-core ở đây tính trên toàn bộ thời gian chỉ để ước lượng; pipeline thật sẽ lọc trên train.*

## 5. Chuỗi review — có dùng làm “phiên” được không?

Khoảng cách (ngày) giữa hai review nhà hàng liên tiếp của cùng user: p10 = 0.0, p25 = 0.0, p50 = 12.0, p75 = 109.6, p90 = 421.7.

|   ngưỡng (ngày) |     số phiên |   phiên ≥ 2 item |   item trong phiên ≥2 (%) |   độ dài TB phiên ≥2 |
|----------------:|-------------:|-----------------:|--------------------------:|---------------------:|
|            0.25 | 1,009,906.00 |       153,623.00 |                     32.67 |                 2.70 |
|            1.00 |   977,879.00 |       165,100.00 |                     36.09 |                 2.78 |
|            3.00 |   927,549.00 |       178,929.00 |                     41.13 |                 2.92 |
|            7.00 |   866,939.00 |       185,623.00 |                     46.42 |                 3.18 |
|           30.00 |   729,286.00 |       184,422.00 |                     57.15 |                 3.94 |
|           90.00 |   616,385.00 |       176,679.00 |                     65.42 |                 4.71 |

![gaps](figures/review_gaps_cdf.png)

## 6. Kiểm tra rò rỉ dữ liệu (snapshot fields)

| chỉ số                                               |   giá trị |
|:-----------------------------------------------------|----------:|
| corr(business.stars, mean review stars)              |     0.982 |
| |business.stars − mean| trung bình                   |     0.128 |
| business.review_count / số review thực có (trung vị) |     0.975 |
| user.review_count / số review thực có (trung vị)     |     2.500 |
| corr(user.average_stars, mean review stars)          |     0.788 |

Các trường này là ảnh chụp tại thời điểm cuối, chứa thông tin của cả giai đoạn test (và của review không có trong bộ dữ liệu) → **không được dùng làm đặc trưng** trong đánh giá theo thời gian; phải tính lại từ phần train.

## 7. Thuộc tính, giờ mở cửa, loại món — Philadelphia, PA

Nhà hàng: 16,944, trong đó `is_open = 1`: 66.0%.

| thuộc tính                 |   % có giá trị |   % chuỗi 'None' | giá trị phổ biến (thô)                                                                                                                                                                                                                                                                     |
|:---------------------------|---------------:|-----------------:|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| RestaurantsTakeOut         |           92.2 |              1.8 | `True` (15016); `False` (614)                                                                                                                                                                                                                                                              |
| BusinessAcceptsCreditCards |           90.7 |              0.0 | `True` (14466); `False` (906)                                                                                                                                                                                                                                                              |
| RestaurantsDelivery        |           87.4 |              4.5 | `True` (9832); `False` (4985)                                                                                                                                                                                                                                                              |
| BusinessParking            |           86.4 |              1.2 | `{'garage': False, 'street': False, 'validated': False, 'lot'` (5139); `{'garage': False, 'street': True, 'validated': False, 'lot':` (3550); `{'garage': False, 'street': False, 'validated': False, 'lot'` (3269); `{'garage': False, 'street': True, 'validated': False, 'lot':` (713)  |
| RestaurantsPriceRange2     |           84.9 |              0.0 | `2` (7494); `1` (6172); `3` (646); `4` (66)                                                                                                                                                                                                                                                |
| RestaurantsReservations    |           81.3 |              0.4 | `False` (8653); `True` (5123)                                                                                                                                                                                                                                                              |
| OutdoorSeating             |           79.9 |              2.5 | `False` (8286); `True` (5248)                                                                                                                                                                                                                                                              |
| HasTV                      |           78.7 |              0.0 | `True` (9832); `False` (3498)                                                                                                                                                                                                                                                              |
| RestaurantsGoodForGroups   |           78.5 |              0.0 | `True` (10968); `False` (2328)                                                                                                                                                                                                                                                             |
| GoodForKids                |           77.7 |              0.0 | `True` (10948); `False` (2210)                                                                                                                                                                                                                                                             |
| Ambience                   |           77.2 |              0.9 | `{'touristy': False, 'hipster': False, 'romantic': False, 'di` (2186); `{'romantic': False, 'intimate': False, 'classy': False, 'hip` (1582); `{'romantic': False, 'intimate': False, 'touristy': False, 'h` (1463); `{'romantic': False, 'intimate': False, 'classy': False, 'hip` (1307) |
| Alcohol                    |           76.8 |              0.1 | `u'none'` (7324); `u'full_bar'` (2893); `'none'` (1636); `'full_bar'` (636)                                                                                                                                                                                                                |
| RestaurantsAttire          |           74.6 |              0.0 | `u'casual'` (7888); `'casual'` (4491); `u'dressy'` (149); `'dressy'` (83)                                                                                                                                                                                                                  |
| WiFi                       |           71.2 |              0.0 | `u'free'` (4865); `u'no'` (4131); `'no'` (1565); `'free'` (1417)                                                                                                                                                                                                                           |
| BikeParking                |           66.3 |              0.1 | `True` (8093); `False` (3149)                                                                                                                                                                                                                                                              |
| NoiseLevel                 |           66.3 |              0.1 | `u'average'` (6570); `u'quiet'` (2189); `'average'` (1059); `u'loud'` (674)                                                                                                                                                                                                                |
| Caters                     |           64.9 |              0.1 | `True` (7036); `False` (3958)                                                                                                                                                                                                                                                              |
| GoodForMeal                |           50.9 |              0.5 | `{'dessert': False, 'latenight': False, 'lunch': False, 'dinn` (2714); `{'dessert': False, 'latenight': False, 'lunch': True, 'dinne` (1464); `{'dessert': False, 'latenight': False, 'lunch': True, 'dinne` (679); `{'dessert': False, 'latenight': False, 'lunch': False, 'dinn` (643)   |
| RestaurantsTableService    |           34.3 |              0.0 | `True` (3779); `False` (2034)                                                                                                                                                                                                                                                              |
| WheelchairAccessible       |           23.4 |              0.0 | `True` (3404); `False` (558)                                                                                                                                                                                                                                                               |
| HappyHour                  |           21.3 |              0.0 | `True` (2276); `False` (1330)                                                                                                                                                                                                                                                              |
| DogsAllowed                |           17.1 |              0.0 | `False` (2432); `True` (468)                                                                                                                                                                                                                                                               |
| BusinessAcceptsBitcoin     |           12.6 |              0.0 | `False` (2083); `True` (44)                                                                                                                                                                                                                                                                |
| Music                      |            8.9 |              0.1 | `{'dj': False, 'background_music': False, 'no_music': False, ` (635); `{'dj': False, 'background_music': False, 'no_music': False, ` (269); `{'dj': None, 'background_music': False, 'no_music': False, '` (48); `{'dj': False, 'background_music': False, 'no_music': False, ` (46)       |
| BYOB                       |            7.3 |              0.0 | `False` (684); `True` (549)                                                                                                                                                                                                                                                                |
| Corkage                    |            7.0 |              0.0 | `False` (1032); `True` (151)                                                                                                                                                                                                                                                               |
| DriveThru                  |            7.0 |              0.8 | `False` (609); `True` (572)                                                                                                                                                                                                                                                                |
| BestNights                 |            6.9 |              0.0 | `{'monday': False, 'tuesday': False, 'friday': True, 'wednesd` (209); `{'monday': False, 'tuesday': False, 'friday': False, 'wednes` (193); `{'monday': False, 'tuesday': False, 'friday': True, 'wednesd` (69); `{'monday': False, 'tuesday': False, 'friday': True, 'wednesd` (68)       |
| CoatCheck                  |            5.9 |              0.0 | `False` (852); `True` (152)                                                                                                                                                                                                                                                                |
| GoodForDancing             |            5.4 |              0.0 | `False` (789); `True` (128)                                                                                                                                                                                                                                                                |
| ByAppointmentOnly          |            5.1 |              0.0 | `False` (828); `True` (34)                                                                                                                                                                                                                                                                 |
| Smoking                    |            5.1 |              0.0 | `u'no'` (559); `u'outdoor'` (268); `u'yes'` (27); `'no'` (5)                                                                                                                                                                                                                               |
| BYOBCorkage                |            4.7 |              0.0 | `'yes_free'` (391); `'no'` (364); `'yes_corkage'` (22); `u'yes_free'` (15)                                                                                                                                                                                                                 |
| AgesAllowed                |            0.2 |              0.0 | `u'allages'` (31); `u'21plus'` (4)                                                                                                                                                                                                                                                         |
| DietaryRestrictions        |            0.0 |              0.0 | `{'dairy-free': False, 'gluten-free': False, 'vegan': False, ` (3); `{'dairy-free': False, 'gluten-free': False, 'vegan': True, '` (1); `{'dairy-free': False, 'gluten-free': True, 'vegan': True, 'k` (1); `{'dairy-free': False, 'gluten-free': True, 'vegan': False, '` (1)             |
| Open24Hours                |            0.0 |              0.0 | `False` (3); `True` (1)                                                                                                                                                                                                                                                                    |
| RestaurantsCounterService  |            0.0 |              0.0 | `True` (3); `False` (1)                                                                                                                                                                                                                                                                    |
| AcceptsInsurance           |            0.0 |              0.0 | `False` (3)                                                                                                                                                                                                                                                                                |
| HairSpecializesIn          |            0.0 |              0.0 |                                                                                                                                                                                                                                                                                            |

Định dạng giá trị attributes (đếm trên mọi ô khác null): boolean dạng chuỗi: 159,948, dict Python {...}: 39,031, chuỗi unicode Python u'...': 38,360, số dạng chuỗi: 14,378, chuỗi có dấu nháy '...': 12,270, chuỗi 'None': 2,258 → cần parser riêng (`ast.literal_eval` + chuẩn hoá `u'..'`, `'none'`).

Giờ mở cửa: % nhà hàng có hours = 84.4; số ô ngày có giá trị = 93,716.0; % ô đúng mẫu H:M-H:M = 100.0; % ô '0:0-0:0' = 5.6; % ô qua đêm (end < start, khác 0:0) = 8.7; % ô kết thúc lúc 0:0 (nửa đêm) = 5.3. Ví dụ: `11:0-22:0`, `12:0-21:0`, `17:0-0:0`, `4:30-21:0`, `5:30-20:0`, `11:0-23:0`.

Số category khác nhau (trừ Restaurants/Food): 511; số category mỗi quán: trung vị 4, p90 7.

![categories](figures/top_categories.png)

`RestaurantsPriceRange2` (thô): `2`: 7,494, `1`: 6,172, `nan`: 2,563, `3`: 646, `4`: 66, `None`: 3.

## 8. Tip, check-in, bạn bè, văn bản

Cặp (user, quán) có tip: 150,294, trong đó **95,568** cặp không có review. Gộp tip làm tín hiệu ẩn: k-core (5, 10) tăng từ 751,213 lên 834,289 tương tác (50,770 → 56,109 user).

![checkin hours](figures/checkin_hours.png)

Tổng check-in: 2,167,173; giờ cao điểm trong dữ liệu: **23h**. Nếu cao điểm rơi vào khoảng 22h–2h thì timestamp nhiều khả năng là UTC (bữa tối giờ địa phương), cần đổi múi giờ trước khi dùng làm ngữ cảnh thời gian.

Bạn bè: 57.5% user của vùng có ≥ 1 bạn; chỉ 42.8% có ≥ 1 bạn cũng là user của vùng (2,033,962 cạnh có hướng).

Độ dài review (ký tự): trung vị 412, p90 1,183.

## 9. Tóm tắt các phát hiện then chốt

- Vùng ứng viên **Philadelphia, PA**: 16,944 nhà hàng; k-core (5, 10) còn 50,770 user × 11,496 quán, 751,213 tương tác (mật độ 0.129%).
- 58% user chỉ có 1 review → khởi đầu lạnh là chủ đạo; cần content/KB và switching.
- Sao lệch dương (66% ≥ 4★) → bài toán xếp hạng phản hồi ẩn phù hợp hơn dự đoán sao.
- Khoảng cách trung vị giữa hai review là 12 ngày → “phiên” offline rất thưa.
- Các trường snapshot (business.stars/review_count, user.review_count/average_stars) rò rỉ tương lai.
