# Schema dữ liệu sau khi tinh gọn

> Trạng thái: **đã triển khai** (D12 trong `DATA_DECISIONS.md`). Bản này chốt cấu trúc dữ liệu cho 4 phương pháp còn lại của
> đồ án: **Dựa trên tri thức (KB)**, **ST-HFT**, **ST-ALS**, **ST-LightGCN**. Số liệu "hiện tại" đo trên
> `data/processed/` trước khi tinh gọn.

## 1. Lược bỏ và gộp/tách bảng

### 1.1. Trường và dữ liệu bị xoá

| Bảng | Bị xoá | Lý do |
|---|---|---|
| `restaurants` | `parking_garage`, `parking_street`, `parking_validated`, `parking_lot`, `parking_valet` | Không thuật toán nào dùng, giao diện không hiển thị |
| `restaurants` | `attire` | Không phải ràng buộc của KB, không hiển thị |
| `restaurants` | `credit_cards` | Chỉ hiển thị dòng "Nhận thẻ" trên trang quán; không phục vụ thuật toán |
| `users` | `yelping_since` | Không thuật toán nào dùng (chỉ notebook EDA); D5 đã loại các trường hồ sơ user khỏi đặc trưng |
| `users` | user không còn tương tác nào trước 2020-01-01 | Không xuất hiện trong ma trận huấn luyện hay tập test |
| `interactions` | mọi review có `date` ≥ 2020-01-01 (`TEST_END`) | Pipeline chỉ dùng dữ liệu trước `TEST_END`; giao thức phụ về COVID (D4) chưa cài đặt và không nằm trong phạm vi |

Quy mô: `interactions` 1.320.587 → 1.145.567 dòng (−13%); `users` 370.225 → 321.734 dòng; `restaurants` giữ 16.944
dòng, 52 → 49 cột.

### 1.2. Tách `item_context`

`item_context` đang trộn hai loại dữ liệu có vòng đời khác nhau:

- **Văn bản nặng** (`review_doc`, `tip_doc`): chỉ ST-HFT đọc, chỉ lúc huấn luyện.
- **Số liệu hiển thị** (`n_reviews`, `n_tips`, `avg_review_stars`, `snippets`): chỉ trang quán đọc, lúc phục vụ web.

Do đó:

- Chuyển 4 trường hiển thị sang `restaurants` (quan hệ 1–1 theo `business_id`). Backend chỉ cần đọc một bảng quán, không
  còn bước JOIN với `item_context`.
- Đổi `item_context` thành `item_text(business_id, review_doc, tip_doc)`. Backend và image Docker không cần bảng này nữa.

Không gộp `item_text` vào `restaurants`: backend sẽ phải nạp toàn bộ văn bản review mỗi lần khởi động.

### 1.3. Giữ nguyên

- SQLite `app.db` (`accounts`, `account_ratings`): đã tối thiểu, mọi trường đều được dùng.
- File JSON gốc trong `data/raw/` (không sửa; `checkin.json` tiếp tục không được đọc).

## 2. Vai trò của các trường được giữ lại

Ký hiệu: **[A]** đầu vào thuật toán · **[P]** pipeline huấn luyện/đánh giá · **[D]** hiển thị demo.

### `restaurants`

| Trường | Nhóm | Vai trò |
|---|---|---|
| `business_id` | P, D | Khoá; cột của ma trận user × quán (chỉ quán có ≥ 10 user trước mốc) |
| `latitude`, `longitude` | A, D | KDE 2D của ST-HFT/ST-ALS/ST-LightGCN; ràng buộc `radius_km` và thành phần khoảng cách của MAUT (KB); bản đồ |
| `categories` | A, D | Ràng buộc loại món (KB); `category_vectors()` cho critiquing, "quán cùng loại món" và chỉ số ILD |
| `price` | A, D | Ràng buộc `price_max` và thành phần giá của MAUT (KB) |
| `yelp_stars` | A, D | Ràng buộc `min_rating` và thành phần rating của MAUT (KB) |
| `hours_json` | A, D | Ràng buộc `open_now` (KB); giờ mở cửa trên trang quán |
| `is_open` | P, D | Lọc danh sách gợi ý chỉ còn quán đang hoạt động (ảnh chụp năm 2022) |
| 13 trường bool: `takeout`, `delivery`, `reservations`, `outdoor_seating`, `good_for_kids`, `good_for_groups`, `has_tv`, `bike_parking`, `caters`, `table_service`, `wheelchair`, `happy_hour`, `dogs_allowed` | A, D | Ràng buộc tiện ích của KB (giá trị NULL = không rõ, theo D8) |
| `alcohol`, `wifi`, `noise` | A, D | Ràng buộc `alcohol`, `wifi_free`, `noise_max` (KB) |
| `ambience_*` (9), `meal_*` (6) | A | Ràng buộc `ambience`, `meal` (KB), cũng là câu hỏi của form đăng ký |
| `name`, `address`, `city`, `state`, `postal_code`, `yelp_review_count` | D | Thẻ gợi ý và trang quán |
| `n_reviews`, `n_tips`, `avg_review_stars`, `snippets` | D | Khối "Ngữ cảnh từ review và tip" của trang quán (chỉ dữ liệu trước mốc) |

### `users`

| Trường | Nhóm | Vai trò |
|---|---|---|
| `user_id` | P | Khoá; dòng của ma trận user × quán; liên kết tài khoản demo (`accounts.yelp_user_id`) |
| `name` | D | Tên tài khoản demo của người dùng Yelp mẫu |

### `interactions`

| Trường | Nhóm | Vai trò |
|---|---|---|
| `user_id`, `business_id` | P | Ô của ma trận user × quán |
| `stars` | A, P | Độ tin cậy `c = 1 + α·|r − pivot|·w_time` (ST-HFT); trọng số fold-in (ST-LightGCN); cạnh dương của đồ thị khi ≥ 4★ (ST-LightGCN); "đã thích" trong KDE; nhãn relevant khi đánh giá |
| `date` | A, P | Chia train/test tại `CUTOFF` và `TEST_END`; suy giảm theo thời gian `exp(−ln2/H·Δt)` của cả 3 mô hình ST |
| `review_id` | P | Phân xử thứ tự khi hai review trùng thời điểm, để việc chia tập luôn tất định |

ST-ALS chỉ dùng phản hồi ẩn (có tương tác hay không) cộng với `date`, nên không đọc `stars` khi tính điểm.

### `item_text`

| Trường | Nhóm | Vai trò |
|---|---|---|
| `business_id` | P | Khoá |
| `review_doc`, `tip_doc` | A | Văn bản 30 review và 30 tip gần nhất trước `CUTOFF`; ST-HFT học chủ đề của quán (`θ_i = softmax(κV_i)`) |

### `app.db`

| Trường | Nhóm | Vai trò |
|---|---|---|
| `accounts.profile` (JSON) | A | Vị trí, loại món, ngân sách, tiện ích, không khí, bữa ăn → ràng buộc mặc định của KB và vị trí người dùng |
| `accounts.yelp_user_id` | P | Ghép lịch sử Yelp vào tài khoản demo; tô xanh quán user thật sự đến sau mốc |
| `account_ratings.stars` | A | Lịch sử fold-in của 3 mô hình ST (ghi đè lịch sử Yelp) |
| `account_ratings.created_at` | A | Thời điểm của đánh giá trên web, cho suy giảm theo thời gian |
| `accounts.email`, `name`, `password_hash`, `created_at` | D | Đăng nhập và hiển thị tài khoản |

## 3. Schema cuối cùng

Các bảng parquet được viết dưới dạng SQL cho dễ đọc. Kiểu thực tế là kiểu Arrow ghi ở chú thích; `LIST`/`STRUCT` là
kiểu lồng của parquet.

```sql
-- data/processed/restaurants.parquet : 1 dòng / quán của vùng Philadelphia (16.944, gồm cả quán đã đóng)
CREATE TABLE restaurants (
    business_id        VARCHAR PRIMARY KEY,
    name               VARCHAR NOT NULL,
    address            VARCHAR,
    city               VARCHAR,
    state              VARCHAR,           -- suy từ ZIP khi được
    postal_code        VARCHAR,
    latitude           DOUBLE  NOT NULL,
    longitude          DOUBLE  NOT NULL,
    yelp_stars         DOUBLE,
    yelp_review_count  BIGINT,
    is_open            BOOLEAN NOT NULL,  -- ảnh chụp 2022
    categories         VARCHAR[],         -- list<string>, đã bỏ "Restaurants"/"Food"
    hours_json         VARCHAR,           -- JSON: 7 phần tử [start, end] phút | [] đóng cửa | null không rõ
    price              DOUBLE,            -- 1..4, NULL = không rõ
    takeout BOOLEAN, delivery BOOLEAN, reservations BOOLEAN, outdoor_seating BOOLEAN,
    good_for_kids BOOLEAN, good_for_groups BOOLEAN, has_tv BOOLEAN, bike_parking BOOLEAN,
    caters BOOLEAN, table_service BOOLEAN, wheelchair BOOLEAN, happy_hour BOOLEAN, dogs_allowed BOOLEAN,
    alcohol            VARCHAR,           -- none | beer_and_wine | full_bar
    wifi               VARCHAR,           -- no | free | paid
    noise              VARCHAR,           -- quiet | average | loud | very_loud
    ambience_romantic BOOLEAN, ambience_intimate BOOLEAN, ambience_classy BOOLEAN, ambience_hipster BOOLEAN,
    ambience_divey BOOLEAN, ambience_touristy BOOLEAN, ambience_trendy BOOLEAN, ambience_upscale BOOLEAN,
    ambience_casual BOOLEAN,
    meal_breakfast BOOLEAN, meal_brunch BOOLEAN, meal_lunch BOOLEAN, meal_dinner BOOLEAN,
    meal_latenight BOOLEAN, meal_dessert BOOLEAN,
    -- chuyển từ item_context; chỉ tính trên review/tip trước CUTOFF
    n_reviews          BIGINT  NOT NULL DEFAULT 0,
    n_tips             BIGINT  NOT NULL DEFAULT 0,
    avg_review_stars   DOUBLE,
    snippets           STRUCT(stars DOUBLE, date VARCHAR, text VARCHAR)[]   -- 3 đoạn trích review
);

-- data/processed/users.parquet : user có ít nhất 1 tương tác trong interactions
CREATE TABLE users (
    user_id  VARCHAR PRIMARY KEY,
    name     VARCHAR
);

-- data/processed/interactions.parquet : mọi review trước TEST_END (2020-01-01), giờ địa phương America/New_York
CREATE TABLE interactions (
    review_id    VARCHAR PRIMARY KEY,
    user_id      VARCHAR   NOT NULL REFERENCES users(user_id),
    business_id  VARCHAR   NOT NULL REFERENCES restaurants(business_id),
    stars        TINYINT   NOT NULL CHECK (stars BETWEEN 1 AND 5),
    date         TIMESTAMP NOT NULL
);

-- data/processed/item_text.parquet : chỉ dùng khi huấn luyện ST-HFT
CREATE TABLE item_text (
    business_id  VARCHAR PRIMARY KEY REFERENCES restaurants(business_id),
    review_doc   VARCHAR NOT NULL DEFAULT '',   -- 30 review gần nhất trước CUTOFF
    tip_doc      VARCHAR NOT NULL DEFAULT ''    -- 30 tip gần nhất trước CUTOFF
);

-- data/app.db (SQLite), giữ nguyên
CREATE TABLE accounts (
    id            INTEGER PRIMARY KEY,
    email         TEXT UNIQUE NOT NULL,
    name          TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    yelp_user_id  TEXT,
    profile       TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
CREATE TABLE account_ratings (
    account_id  INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    business_id TEXT NOT NULL,
    stars       REAL NOT NULL,
    created_at  TEXT NOT NULL,
    PRIMARY KEY (account_id, business_id)
);
```

## 4. Cảnh báo: dữ liệu còn thiếu hoặc hạn chế

- **Không có ảnh quán.** Ảnh Yelp nằm ở gói tải riêng; giao diện tiếp tục dùng icon theo loại món, không thêm `image_url`.
- **Tip chưa được dùng làm phản hồi ẩn.** Ablation ở D2 cho thấy thêm tip giúp ALS tăng khoảng 9% NDCG@10 trên tập
  validation, nhưng tip chỉ có mặt dưới dạng văn bản trong `item_text`. Hướng phát triển: thêm cột `kind` (review | tip)
  vào `interactions` với `stars` NULL cho tip, để ST-ALS và ST-LightGCN dùng làm cạnh có trọng số thấp.
- **`is_open` là trạng thái năm 2022**, không phải tại mốc 2019-07-01. Chỉ dùng để lọc danh sách gợi ý trên web, không
  dùng khi đánh giá (D5).
- **Văn bản của ST-HFT gộp theo quán**, không theo từng cặp (user, quán). Điều này đúng với HFT (McAuley & Leskovec, 2013),
  nhưng không cho phép mô hình hoá văn bản theo từng người viết.

## 5. Kế hoạch triển khai

1. **Cấu hình và parser**
   - `recsys/config.py`: `TABLES` đổi `item_context` thành `item_text`.
   - `recsys/data/parsing.py`: bỏ `BusinessParking`, `RestaurantsAttire`, `BusinessAcceptsCreditCards`.
2. **ETL** (`recsys/data/etl.py`)
   - Chỉ giữ review có `date < TEST_END`.
   - Chỉ giữ user có tương tác sau khi cắt; bỏ `yelping_since`.
   - Gộp `n_reviews`, `n_tips`, `avg_review_stars`, `snippets` vào `restaurants`; ghi riêng `item_text`.
3. **Đọc dữ liệu**
   - `recsys/data/dataset.py`: `load_item_context` đổi thành `load_item_text`.
   - `recsys/models/st_hft.py`: đọc văn bản từ `item_text`.
   - `recsys/serving/service.py`: lấy khối ngữ cảnh từ `restaurants`, loại các cột này khỏi `attributes`.
4. **Frontend**: bỏ nhãn `credit_cards` ở `Restaurant.tsx`.
5. **EDA**: sửa `recsys/eda/common.py`, `scripts/eda_processed.py` và notebook `01`, `02`, `06`, `08` để bỏ các phân tích
   dùng trường đã xoá.
6. **Triển khai và tài liệu**
   - `Dockerfile`: chỉ copy `restaurants.parquet` và `users.parquet`.
   - Thêm D12 vào `docs/DATA_DECISIONS.md`.
   - Cập nhật README, CLAUDE.md, `data/README.md`.
7. **Chạy lại trên `data/raw/`** (ghi đè `data/processed/`; `data/processed.zip` còn giữ bản cũ)
   - `recsys.data.etl`, rồi kiểm tra cột và số dòng theo mục 3.
   - `recsys.serving.build`.
   - `recsys.experiments.run` chạy nền.
   - Mở web để kiểm tra.
