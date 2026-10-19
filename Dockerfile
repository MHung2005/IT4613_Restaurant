# ---- 1. build the React frontend
FROM node:20-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- 2. Python runtime with the pre-built recommender artifacts
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    RECSYS_DATA=/app/data \
    RECSYS_ARTIFACTS=/app/artifacts \
    OPENBLAS_NUM_THREADS=1
WORKDIR /app
RUN pip install --no-cache-dir uv==0.13.1
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project
COPY recsys/ recsys/
COPY backend/ backend/
COPY --from=web /web/dist frontend/dist
# Only what the online service needs (see README "Build lại từ dữ liệu gốc" to regenerate):
COPY data/processed/restaurants.parquet data/processed/users.parquet data/processed/
COPY artifacts/serving/ artifacts/serving/
COPY artifacts/models/ artifacts/models/
EXPOSE 8000
CMD [".venv/bin/uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
