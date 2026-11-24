# Thư mục `data/`

Dữ liệu không được đưa lên Git vì quá nặng (khoảng 185 MB sau khi giải nén). Tải về từ Google Drive:

**https://drive.google.com/drive/folders/1P4Agx5TauiMNJSzozXcVHCDCNBjXHSyc?usp=sharing**

## Cách tải

1. Mở link trên, tải file `processed.zip` (khoảng 150 MB) về thư mục `data/` này.
2. Giải nén ngay tại `data/`, sao cho được đúng cấu trúc sau:

```text
data/
├── README.md
├── processed.zip              (có thể xoá sau khi giải nén)
└── processed/
    ├── interactions.parquet   review trước 2020-01-01 (user, nhà hàng, số sao, thời điểm)
    ├── item_text.parquet      văn bản review/tip của từng nhà hàng (chỉ trước 2019-07-01, cho ST-HFT)
    ├── restaurants.parquet    thông tin nhà hàng (vị trí, loại món, thuộc tính, giờ mở cửa, số review/tip, trích đoạn)
    └── users.parquet          id và tên người dùng
```

Lệnh giải nén (chạy ở thư mục gốc của repo):

```bash
# Git Bash / Linux / macOS
unzip data/processed.zip -d data
```

```powershell
# PowerShell
Expand-Archive data/processed.zip -DestinationPath data
```

## Sau khi có dữ liệu

```bash
uv sync
uv run python -m recsys.experiments.run   # đánh giá offline -> experiments/results, docs/RESULTS.md
uv run python -m recsys.serving.build     # mô hình cho web -> artifacts/serving (khoảng 25–30 phút)
uv run uvicorn backend.app.main:app --port 8000
```

`artifacts/serving/` không có trên Drive mà phải tự tạo bằng `serving.build` như trên. Các lệnh chạy lâu cần máy
không chuyển sang chế độ ngủ. Muốn tự tạo lại 4 bảng từ dữ liệu gốc của Yelp thì xem mục 3 của
[README chính](../README.md). Cấu trúc và vai trò từng trường: [docs/SCHEMA.md](../docs/SCHEMA.md).

Ngoài ra, website tự tạo file `data/app.db` (SQLite: tài khoản và đánh giá trên web) khi chạy lần đầu. File này
không nằm trên Drive.
