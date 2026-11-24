# Ăn gì ở Philly — Hệ gợi ý nhà hàng trên Yelp Open Dataset

Đồ án môn **Hệ gợi ý (IT4613)**, SOICT – HUST. Website gợi ý nhà hàng tại vùng đô thị Philadelphia với
4 phương pháp xếp thành một trục tiến hoá (Evolutionary Hybrid Framework): mỗi bước giữ bộ lọc ràng buộc tri thức và
thay bước xếp hạng của bước trước. Chọn qua thanh điều hướng:

| Tab | Phương pháp | Động lực | Cài đặt |
|---|---|---|---|
| 1 · Dựa trên tri thức | Lọc ràng buộc 3 giá trị → nới lỏng tối thiểu → xếp hạng MAUT → critiquing | người dùng mới có nhu cầu tường minh | `recsys/models/kb.py` |
| 2 · Hybrid Item-kNN | Lọc ràng buộc tri thức → xếp hạng bằng Item-kNN trên ma trận số sao 1–5 (cosine giữa các cột sao của quán, shrinkage; điểm = Σ sim · số sao) | MAUT dùng trọng số đặt tay; Item-kNN cá nhân hoá theo lịch sử | `recsys/models/knn.py` |
| 3 · Hybrid HFT | Lọc ràng buộc tri thức → xếp hạng bằng HFT thuần (MF + chủ đề review, MSE không trọng số) | Item-kNN bỏ qua nội dung review | `recsys/models/st_hft.py` (`HFT`) |
| 4 · Hybrid ST-HFT | Lọc ràng buộc tri thức → xếp hạng bằng HFT + trọng số tin cậy + Time-Decay + KDE 2D (trộn z-score) | HFT là mô hình tĩnh, không biết thói quen theo thời gian và vị trí | `recsys/models/st_hft.py` (`SpatioTemporalHFT`) |

Ở các bản lai (2–4), ràng buộc bắt buộc lọc ứng viên, ràng buộc tuỳ chọn cộng thêm một chút điểm; còn ít hơn 5 kết quả
thì vẫn dùng nới lỏng tối thiểu của tri thức.

Chỉ khách hàng đã **đăng ký và đăng nhập** mới xem được gợi ý. Form đăng ký gồm 3 bước và là dữ liệu đầu vào
để gợi ý ngay cho khách hàng mới:

1. **Tài khoản**: họ tên, email, mật khẩu.
2. **Sở thích**: khu vực hay ăn và bán kính tối đa, loại món yêu thích (bắt buộc), ngân sách, tiện ích quan tâm,
   không khí, bữa ăn → điều kiện mặc định của gợi ý dựa trên tri thức và vị trí khi tính khoảng cách.
3. **Chấm điểm quán**: chấm ít nhất 3 quán (gợi ý theo khu vực + loại món vừa chọn) → lịch sử cho 3 phương pháp lai
   (Item-kNN dùng trực tiếp; HFT, ST-HFT fold-in, không cần huấn luyện lại).

Tài khoản và đánh giá lưu trong `data/app.db` (SQLite, tự tạo khi chạy; tách riêng khỏi 4 bảng dữ liệu Yelp).
Trang đăng nhập cũng cho phép mở tài khoản demo của một người dùng Yelp thật (lịch sử Yelp trước mốc).

Kết quả đánh giá offline: [docs/RESULTS.md](docs/RESULTS.md). Các quyết định dữ liệu: [docs/DATA_DECISIONS.md](docs/DATA_DECISIONS.md).
Schema dữ liệu: [docs/SCHEMA.md](docs/SCHEMA.md).

## 1. Dữ liệu: 4 bảng

`python -m recsys.data.etl` đọc file JSON gốc của Yelp và tạo 4 bảng trong `data/processed/`:

| Bảng | Một dòng là | Nội dung chính |
|---|---|---|
| `restaurants.parquet` | một nhà hàng | tên, địa chỉ, toạ độ, sao Yelp, loại món, thuộc tính dùng cho KB (giá, tiện ích, không khí, bữa ăn…), giờ mở cửa; số review/tip, sao trung bình và 3 đoạn trích review trước mốc `2019-07-01` |
| `users.parquet` | một người dùng | `user_id`, tên hiển thị |
| `interactions.parquet` | một review | `user_id`, `business_id`, số sao, thời điểm (giờ địa phương), chỉ review trước `2020-01-01` — không có văn bản |
| `item_text.parquet` | một nhà hàng | văn bản 30 review và 30 tip gần nhất trước mốc `2019-07-01`, chỉ dùng để huấn luyện ST-HFT |

Vai trò của từng trường và lý do lược bỏ các trường khác: [docs/SCHEMA.md](docs/SCHEMA.md).

Mốc thời gian (`recsys/config.py`): mô hình học từ mọi tương tác trước **2019-07-01**; giai đoạn
2019-07-01 – 2020-01-01 dùng để đánh giá và để tô xanh trên web những quán người dùng Yelp thật sự đã đến sau mốc.

## 2. Chạy nhanh

Yêu cầu: Python 3.11 (khuyến nghị cài qua [uv](https://docs.astral.sh/uv/)), Node.js ≥ 18, và đã có
`data/processed/*.parquet` cùng `artifacts/serving/` (kèm trong file nộp, hoặc tự tạo theo mục 3).
Bốn bảng `data/processed/*.parquet` tải từ Google Drive theo hướng dẫn trong [data/README.md](data/README.md).

```bash
uv sync
cd frontend && npm ci && npm run build && cd ..
uv run uvicorn backend.app.main:app --port 8000
```

Mở http://localhost:8000 (tài liệu API: http://localhost:8000/docs). Hoặc dùng Docker: `docker build -t philly . && docker run -p 8000:8000 philly`.

### Kịch bản dùng thử

1. Mở trang bất kỳ → bị chuyển tới **Đăng nhập**. Bấm **Đăng ký**, điền form 3 bước → vào thẳng tab Hybrid ST-HFT
   với gợi ý dựa trên các quán vừa chấm; tab tri thức đã điền sẵn sở thích đã khai báo.
2. Chấm thêm quán ở bất kỳ danh sách nào hoặc ở trang **Hồ sơ** → 3 tab dựa trên lịch sử thay đổi ngay.
3. Đăng xuất, chọn một **người dùng Yelp mẫu** ở trang đăng nhập: quán tô xanh là quán user đó **thực sự đến và chấm
   ≥ 4★ sau mốc** (mô hình chưa từng thấy).
4. Tab **Dựa trên tri thức**: đặt ràng buộc rất chặt (bán kính 0,5 km + Ethiopian + $) → hệ thống đề xuất cách nới
   lỏng tối thiểu; bấm “rẻ hơn / gần hơn / loại món khác” trên một kết quả để phản biện.

## 3. Build lại từ dữ liệu gốc

Cần bộ [Yelp Open Dataset](https://www.yelp.com/dataset) (`Yelp-JSON.zip`, khoảng 4,3 GB) và RAM ≥ 12 GB.

```bash
uv sync
uv run python -I scripts/extract_yelp.py path/to/Yelp-JSON.zip data/raw   # giải nén JSON vào data/raw
uv run python -m recsys.data.etl                     # 4 bảng -> data/processed (≈ 1 phút)
uv run python -m recsys.experiments.run              # đánh giá offline -> experiments/results, docs/RESULTS.md
uv run python -m recsys.serving.build                # mô hình cho web -> artifacts/serving
uv run pytest -q tests
```

Có `Makefile` cho các bước trên (`make data`, `make experiments`, `make serving`, …).

## 4. Cấu trúc mã nguồn

```
recsys/
  config.py              đường dẫn 4 bảng, mốc thời gian, ngưỡng
  data/etl.py            JSON gốc -> 4 bảng; parsing.py: parser attributes/hours; dataset.py: chia tập theo thời gian
  models/                base (+ baseline Popularity), knn (Item-kNN), st_hft (HFT thuần và ST-HFT), spatiotemporal (thời gian/KDE/trộn điểm của ST-HFT), registry (siêu tham số PARAMS + build), kb (tri thức, kèm độ tương đồng loại món cho trang quán và critiquing)
  eval/                  metric + giao thức xếp hạng trên toàn bộ catalog
  experiments/run.py     đánh giá các thuật toán dựa trên lịch sử, sinh docs/RESULTS.md
  serving/               build.py (huấn luyện mô hình cho web), service.py (logic gợi ý trực tuyến)
backend/app/             FastAPI: main.py (REST API, phục vụ giao diện đã build), auth.py (mật khẩu PBKDF2,
                         token ký HMAC), db.py (SQLite: tài khoản, câu trả lời form đăng ký, đánh giá)
frontend/                React + TypeScript + Vite + Tailwind + Leaflet
tests/                   pytest cho metric, parser, Item-kNN, HFT/ST-HFT, gợi ý lai, knowledge-based, mật khẩu/token
```

## 5. Thư viện và dữ liệu bên ngoài

| Thành phần | Dùng để | Giấy phép |
|---|---|---|
| Yelp Open Dataset | dữ liệu (chỉ dùng cho học thuật, theo Dataset User Agreement) | Yelp ToS |
| DuckDB, pandas, PyArrow, NumPy, SciPy | ETL, ma trận thưa | MIT / BSD / Apache-2.0 |
| scikit-learn | đếm từ và LDA khởi tạo chủ đề cho HFT/ST-HFT | BSD-3 |
| FastAPI, Uvicorn | backend | MIT / BSD |
| React, React Router, Vite, Tailwind CSS, Leaflet, react-leaflet | frontend | MIT / BSD-2 (Leaflet) |
| OpenStreetMap tiles, font Be Vietnam Pro | bản đồ, giao diện | ODbL / OFL |

**Tự cài đặt**: Item-kNN, HFT và ST-HFT, fold-in người dùng mới có trọng số thời gian, KDE 2D, engine knowledge-based (lọc ràng buộc, nới lỏng tối thiểu, MAUT, critiquing), toàn bộ metric
và giao thức đánh giá.

## 6. Ghi chú

- Trạng thái mở/đóng cửa của quán lấy từ ảnh chụp năm 2022 của Yelp; danh sách gợi ý chỉ gồm quán còn hoạt động.
- Biến môi trường: `RECSYS_DATA`, `RECSYS_ARTIFACTS`, `APP_DB` (đường dẫn SQLite), `APP_SECRET` (khoá ký token —
  đổi khi triển khai thật).
- Khi chạy trên Windows trong thư mục có dấu tiếng Việt, `threadpoolctl` không nạp được DLL. Mã nguồn đã xử lý
  bằng cách đặt `OPENBLAS_NUM_THREADS=1` và bỏ bước kiểm tra BLAS của `implicit` (xem `recsys/__init__.py`).
- `docs/BAO_CAO.md` và `docs/eda/` là báo cáo của phiên bản đầy đủ trước khi rút gọn (nhiều thuật toán hơn).
- EDA trên 4 bảng đã xử lý: `notebooks/eda/01–08` → `docs/eda_v2/EDA_REPORT.md` (chạy lại: `uv sync --group eda`
  rồi `make eda`).
