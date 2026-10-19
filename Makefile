# Convenience targets (Git Bash / Linux / macOS). On Windows PowerShell run the commands directly.
PY ?= .venv/Scripts/python
ifeq ($(OS),)
PY = .venv/bin/python
endif
YELP_ZIP ?= $(HOME)/Downloads/Yelp-JSON.zip

.PHONY: setup extract eda data experiments serving web dev test docker

setup:            ## install Python (uv) and Node dependencies
	uv sync
	cd frontend && npm ci

extract:          ## unpack the Yelp archive into data/raw
	$(PY) -I scripts/extract_yelp.py "$(YELP_ZIP)" data/raw

eda:              ## Phase 0 report -> docs/eda/EDA_REPORT.md
	$(PY) scripts/eda.py

data:             ## processed Parquet tables -> data/processed
	$(PY) -m recsys.data.etl

experiments:      ## all offline experiments -> experiments/results (about 1-2 h on CPU)
	$(PY) -u -m recsys.experiments.run --stages tune hybrid session covid
	$(PY) -m recsys.experiments.report

serving:          ## fit the served models -> artifacts/serving
	$(PY) -m recsys.serving.build

web:              ## build the React app (served by FastAPI at /)
	cd frontend && npm run build

dev:              ## API on :8000 (open http://localhost:8000 after `make web`)
	$(PY) -m uvicorn backend.app.main:app --port 8000

test:
	$(PY) -m pytest -q tests

docker:
	docker compose up --build
