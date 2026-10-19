# Ăn gì ở Philly — Hệ gợi ý nhà hàng trên Yelp Open Dataset

Đồ án môn **Hệ gợi ý (IT4613)**, SOICT – HUST. Website full-stack gợi ý nhà hàng tại vùng đô thị
Philadelphia, kết hợp lọc cộng tác (cơ bản và nâng cao), gợi ý dựa trên nội dung, dựa trên tri thức,
dựa trên phiên và các phương pháp lai. Mọi mô hình được đánh giá offline bằng cùng một giao thức
chia theo thời gian.

- Phân tích dữ liệu và các quyết định: [docs/eda/EDA_REPORT.md](docs/eda/EDA_REPORT.md), [docs/DATA_DECISIONS.md](docs/DATA_DECISIONS.md)
- Kết quả thực nghiệm: [docs/RESULTS.md](docs/RESULTS.md)
- Báo cáo đồ án: [docs/BAO_CAO.md](docs/BAO_CAO.md)

## 1. Chạy nhanh (dành cho giảng viên)

### Cách A — Docker (khuyến nghị)

Yêu cầu: Docker Desktop. Thư mục `artifacts/serving` (mô hình đã huấn luyện) và
`data/processed/{restaurants,users}.parquet` phải có sẵn (đã kèm trong file nộp, hoặc tự tạo theo mục 3).

```bash
docker compose up --build
```

Mở http://localhost:8000. Lệnh này chạy hai container: PostgreSQL (lưu tài khoản, phản hồi, click) và ứng dụng
(API + giao diện đã build). Lần build đầu cần Internet để tải image và thư viện.
Tài liệu API (Swagger): http://localhost:8000/docs.

### Cách B — Chạy trực tiếp (Windows / Linux / macOS)

Yêu cầu: Python 3.11 (khuyến nghị cài qua [uv](https://docs.astral.sh/uv/)), Node.js ≥ 18.

```bash
uv sync                       # tạo .venv với Python 3.11 và cài thư viện
cd frontend && npm ci && npm run build && cd ..
uv run uvicorn backend.app.main:app --port 8000
```

Mở http://localhost:8000. Không cài PostgreSQL thì ứng dụng tự dùng SQLite (`data/app.db`).

### Gợi ý kịch bản kiểm thử

1. **Lab đánh giá** (`/lab`): chọn một user Yelp thật → xem 8 thuật toán gợi ý gì cho user đó. Quán tô xanh
   là quán user **thực sự đến và chấm ≥ 4★ trong 6 tháng sau mốc huấn luyện** (mô hình chưa từng thấy).
   Bấm “Dùng website với tư cách user này” để duyệt web bằng lịch sử của user đó.
2. **Người dùng mới**: Đăng nhập → Tạo tài khoản → chọn loại món, ngân sách, tiện ích → chấm vài quán →
   trang chủ được cá nhân hoá ngay (ALS fold-in, không cần huấn luyện lại).
3. **Phản hồi trực tuyến**: bấm “Thích” hoặc “Không quan tâm” ở trang chủ, danh sách “Dành cho bạn” đổi ngay.
4. **Phiên**: mở vài trang chi tiết nhà hàng rồi quay lại trang chủ → xuất hiện hàng “Tiếp tục khám phá” (V-SKNN).
5. **Tìm theo yêu cầu** (`/search`): đặt ràng buộc rất chặt (ví dụ bán kính 0,5 km + Ethiopian + $ + đang mở)
   → hệ thống đề xuất cách nới lỏng tối thiểu; bấm “rẻ hơn / gần hơn / loại món khác” trên một kết quả để phản biện.
6. Đổi **vị trí** và **thời điểm** ở câu đầu trang (hoặc bấm lên bản đồ) để thấy gợi ý theo ngữ cảnh.

## 2. Cấu trúc mã nguồn

```
recsys/                    thư viện gợi ý (dùng chung cho thực nghiệm và web)
  config.py                đường dẫn + các quyết định dữ liệu (thành phố, mốc thời gian, ngưỡng)
  data/                    nạp JSON thô (DuckDB), ETL, parser attributes/hours, chia tập theo thời gian
  models/                  baselines, knn (ItemKNN/UserKNN/EASE), mf (FunkSVD/SVD++), implicit_mf (ALS/BPR),
                           content, kb (knowledge-based), session (SKNN/V-SKNN/Markov), hybrid (weighted/switching/LTR)
  eval/                    metric + giao thức full-ranking
  experiments/             run.py (mọi thí nghiệm), report.py (sinh docs/RESULTS.md)
  serving/                 build.py (huấn luyện mô hình phục vụ web), service.py (logic gợi ý trực tuyến)
backend/app/               FastAPI: auth JWT, CSDL (SQLAlchemy), REST API, phục vụ giao diện đã build
frontend/                  React + TypeScript + Vite + Tailwind + Leaflet
scripts/                   extract_yelp.py (giải nén), eda.py (báo cáo Pha 0)
tests/                     pytest cho metric, parser, KB
docs/                      EDA, quyết định dữ liệu, kết quả, báo cáo
```

## 3. Build lại toàn bộ từ dữ liệu gốc

Cần bộ [Yelp Open Dataset](https://www.yelp.com/dataset) (file `Yelp-JSON.zip`, khoảng 4,3 GB), ổ đĩa trống khoảng 20 GB
và RAM ≥ 12 GB. Thời gian trên laptop 16 nhân CPU: ETL vài phút, toàn bộ thực nghiệm khoảng 1–2 giờ.

```bash
uv sync
uv run python -I scripts/extract_yelp.py path/to/Yelp-JSON.zip data/raw   # giải nén (stream, không ghi file tar trung gian)
uv run python scripts/eda.py                         # Pha 0: docs/eda/EDA_REPORT.md
uv run python -m recsys.data.etl                     # data/processed/*.parquet
uv run python -u -m recsys.experiments.run           # thực nghiệm -> experiments/results/
uv run python -m recsys.experiments.report           # docs/RESULTS.md
uv run python -m recsys.serving.build                # artifacts/serving (mô hình cho web)
uv run pytest -q tests
```

Lần chạy đầu tải mô hình embedding `all-MiniLM-L6-v2` (ONNX, khoảng 90 MB) vào `artifacts/models`.
Có `Makefile` cho các bước trên (`make data`, `make experiments`, …).

Đóng gói bài nộp (mã nguồn + mô hình đã huấn luyện + dữ liệu tối thiểu cho web, không kèm dữ liệu thô):

```bash
uv run python scripts/package_submission.py
```

## 4. Gói phần mềm, mô hình và dữ liệu bên ngoài

| Thành phần | Dùng để | Giấy phép |
|---|---|---|
| Yelp Open Dataset | dữ liệu (chỉ dùng cho học thuật, theo Dataset User Agreement) | Yelp ToS |
| DuckDB, pandas, PyArrow, NumPy, SciPy | ETL, ma trận thưa | MIT / BSD / Apache-2.0 |
| scikit-learn | TF-IDF, chuẩn hoá vector | BSD-3 |
| implicit | ALS, BPR (phản hồi ẩn) | MIT |
| LightGBM | LambdaMART (hybrid học xếp hạng) | MIT |
| numba | tăng tốc SGD cho FunkSVD/SVD++ tự cài đặt | BSD-2 |
| fastembed + `sentence-transformers/all-MiniLM-L6-v2` (ONNX) | embedding câu cho content-based và tìm kiếm ngữ nghĩa | Apache-2.0 |
| FastAPI, Uvicorn, SQLAlchemy, PyJWT, bcrypt, psycopg | backend | MIT / BSD / Apache-2.0 / LGPL |
| React, React Router, Vite, Tailwind CSS, Leaflet, react-leaflet | frontend | MIT / BSD-2 (Leaflet) |
| OpenStreetMap tiles | nền bản đồ | ODbL |
| Font Be Vietnam Pro (Google Fonts) | giao diện | OFL |

**Tự cài đặt** (không dùng thư viện gợi ý có sẵn): ItemKNN/UserKNN (cosine, adjusted cosine, shrinkage),
EASE, FunkSVD và SVD++ (SGD + numba), fold-in người dùng mới cho ALS/MF, content-based đa khối đặc trưng,
engine knowledge-based (lọc ràng buộc, nới lỏng tối thiểu, MAUT, critiquing), SKNN/V-SKNN/Markov,
hybrid weighted/switching và pipeline học xếp hạng, toàn bộ metric và giao thức đánh giá.

## 5. Ghi chú

- Mốc dữ liệu của mô hình trên web là **2019-07-01**. Giai đoạn sau đó dùng làm “đáp án” cho trang Lab.
  Trạng thái mở/đóng cửa của quán lấy từ ảnh chụp năm 2022 của Yelp.
- Biến môi trường: `DATABASE_URL` (mặc định SQLite), `JWT_SECRET`, `RECSYS_DATA`, `RECSYS_ARTIFACTS`.
- Khi chạy trên Windows trong thư mục có dấu tiếng Việt, `threadpoolctl` không nạp được DLL. Mã nguồn đã xử lý
  bằng cách đặt `OPENBLAS_NUM_THREADS=1` và bỏ bước kiểm tra BLAS của `implicit` (xem `recsys/__init__.py`).
