# Convenience targets (Git Bash / Linux / macOS). On Windows PowerShell run the commands directly.
PY ?= .venv/Scripts/python
ifeq ($(OS),)
PY = .venv/bin/python
endif
YELP_ZIP ?= $(HOME)/Downloads/Yelp-JSON.zip

.PHONY: setup extract data eda experiments serving web dev test

setup:            ## install Python (uv) and Node dependencies
	uv sync
	cd frontend && npm ci

extract:          ## unpack the Yelp archive into data/raw
	$(PY) -I scripts/extract_yelp.py "$(YELP_ZIP)" data/raw

data:             ## the four processed tables -> data/processed
	$(PY) -m recsys.data.etl

eda:              ## run the EDA notebooks 01 -> 08 -> docs/eda_v2 (needs `uv sync --group eda`)
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/eda/0*.ipynb

experiments:      ## offline evaluation -> experiments/results, docs/RESULTS.md
	$(PY) -u -m recsys.experiments.run

serving:          ## fit the served models -> artifacts/serving
	$(PY) -m recsys.serving.build

web:              ## build the React app (served by FastAPI at /)
	cd frontend && npm run build

dev:              ## API on :8000 (open http://localhost:8000 after `make web`)
	$(PY) -m uvicorn backend.app.main:app --port 8000

test:
	$(PY) -m pytest -q tests
