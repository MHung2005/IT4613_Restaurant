# EDA — Yelp gốc, chỉ lọc vùng Philadelphia

> Sinh tự động bởi `scripts/eda_philadelphia.py`. Dữ liệu = JSON gốc của Yelp, chỉ giữ nhà hàng (category `Restaurants`) thuộc vùng đô thị **Philadelphia, PA** (xác định theo toạ độ như `recsys/data/etl.py`) cùng review, tip, check-in của các quán đó. Không gộp review lặp, không lọc user, không đổi múi giờ.

## 1. Quy mô

| chỉ số | giá trị |
|:--|--:|
| doanh nghiệp toàn bộ dataset | 150,346 |
| doanh nghiệp trong vùng | 44,845 |
| nhà hàng trong vùng | 16,944 (37.8%) |
| nhà hàng còn mở (`is_open = 1`) | 11,191 |
| review | 1,320,594 |
| user có review | 370,227 |
| tip / check-in | 172,440 / 2,167,173 |
| khoảng thời gian | 2005-02-16 → 2022-01-19 |
| mật độ ma trận user × quán | 0.0203% |

## 2. Phân bố tương tác

- Review/user: trung vị 1.0, p90 6.0, max 1,702. **56.9% user chỉ có 1 review**; 14.7% có ≥ 5.
- Review/quán: trung vị 32.0, p90 181.0, max 5,778. 16.0% quán có < 10 review; 10% quán đông nhất chiếm 50.7% review (đuôi dài).
- Cặp (user, quán) có > 1 review: 42,641 (3.35%).

## 3. Số sao

| sao | review | % |
|--:|--:|--:|
| 1 | 160,345 | 12.1 |
| 2 | 121,680 | 9.2 |
| 3 | 166,106 | 12.6 |
| 4 | 340,435 | 25.8 |
| 5 | 532,028 | 40.3 |

Sao trung bình 3.73; ≥ 4★ chiếm 66.1%.

## 4. Theo thời gian

| năm | review |
|--:|--:|
| 2005 | 120 |
| 2006 | 961 |
| 2007 | 5,089 |
| 2008 | 14,690 |
| 2009 | 25,932 |
| 2010 | 41,776 |
| 2011 | 60,223 |
| 2012 | 72,962 |
| 2013 | 90,152 |
| 2014 | 110,076 |
| 2015 | 134,079 |
| 2016 | 138,321 |
| 2017 | 148,445 |
| 2018 | 152,051 |
| 2019 | 150,595 |
| 2020 | 83,038 |
| 2021 | 87,724 |
| 2022 | 4,360 |

Check-in đạt đỉnh lúc 23h theo đồng hồ của dữ liệu thô.

## 5. Nhà hàng

- Bang: PA 12,641, NJ 3,341, DE 961, NV 1; 494 cách ghi tên thành phố khác nhau.
- 511 loại món; trung vị 3.0 loại/quán. Phổ biến nhất: Pizza (2,989), Sandwiches (2,926), Nightlife (2,405), American (Traditional) (2,373), Bars (2,296), Italian (2,057), American (New) (1,931), Breakfast & Brunch (1,805).
- 39 khoá attributes; 99.1% quán có attributes, 84.4% có giờ mở cửa.
- Giá (`RestaurantsPriceRange2`, thô): 2: 7,494, 1: 6,172, nan: 2,563, 3: 646, 4: 66, None: 3.

## 6. Tip, văn bản, toàn vẹn

- 150,294 cặp (user, quán) có tip, 95,568 cặp không có review.
- Độ dài review: trung vị 412 ký tự, p90 1,183.
- User có review nhưng không có trong `user.json`: 2.
