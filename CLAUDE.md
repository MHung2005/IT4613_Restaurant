# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Restaurant recommender for the Philadelphia metro area on the Yelp Open Dataset (course project IT4613, SOICT–HUST). The UI text, README and docs are in Vietnamese; code and docstrings are in English. Keep user-facing strings (algorithm titles, KB labels such as `LABELS_VI`, frontend copy) in Vietnamese.

## Commands

Python 3.11 only (`requires-python = ">=3.11,<3.12"`), managed with `uv`. On Windows the venv interpreter is `.venv/Scripts/python`. The Makefile targets work in Git Bash; in PowerShell run the underlying commands.

```bash
uv sync                                    # deps (+ `uv sync --group eda` for notebooks)
uv run pytest -q tests                     # all tests
uv run pytest -q tests/test_kb.py::test_required_unknown_fails_but_optional_does_not   # single test
uv run ruff check . && uv run ruff format .   # lint/format (line length 120, rules E,F,I,UP,B)

# pipeline (needs data/raw from the Yelp zip; ~12 GB RAM)
uv run python -I scripts/extract_yelp.py path/to/Yelp-JSON.zip data/raw
uv run python -m recsys.data.etl           # -> data/processed/*.parquet (the 4 tables)
uv run python -m recsys.experiments.run    # offline eval -> experiments/results, docs/RESULTS.md
uv run python -m recsys.serving.build      # fit served models -> artifacts/serving/*.pkl

# web
cd frontend && npm ci && npm run build     # tsc -b && vite build -> frontend/dist (served by FastAPI at /)
uv run uvicorn backend.app.main:app --port 8000   # API under /api, docs at /docs
cd frontend && npm run dev                 # Vite on :5173, proxies /api -> :8000
```

The tests are self-contained (synthetic data) and do not need `data/` or `artifacts/`. The backend does: it loads `artifacts/serving/` and `data/processed/{restaurants,users,item_context}.parquet` at startup. Both `data/` and `artifacts/` are gitignored. There is no frontend lint or test script; `npm run build` (which runs `tsc -b`) is the type check.

## Architecture

Pipeline: **raw Yelp JSON → 4 parquet tables → time split → models → pickled artifacts → `RecService` → FastAPI → React SPA**.

- **`recsys/config.py`** is the single source for paths (overridable with `RECSYS_DATA`, `RECSYS_ARTIFACTS`), the four table paths (`TABLES`) and the data decisions D1–D7 from `docs/DATA_DECISIONS.md`: `CUTOFF = 2019-07-01`, `TEST_END = 2020-01-01`, `LIKE_THRESHOLD = 4`, `MIN_ITEM_TRAIN = 10`. Models only ever learn from data before `CUTOFF`, and `item_context` (review/tip text) is also restricted to before `CUTOFF` to avoid leakage. Interaction timestamps are converted to local time (`America/New_York`).
- **`recsys/data/dataset.py`**: `make_split()` (lru-cached) builds a `Split`: a user×item CSR matrix `X` of stars (latest review per pair before the cutoff), restricted to items with ≥10 users, plus `target` (first review per pair in the test window, with `uidx`/`iidx` = -1 when unknown), and `T`, the review day (days since 1970) of every entry of `X` with the same sparsity pattern, which ST-HFT needs for the time-decay.
- **Models** (`recsys/models/`). The history-based ones subclass `Recommender` (`base.py`) and implement `score_history(H)`: score *every* item of the CF universe for an arbitrary history matrix `H` (rows = users, values = stars). That is how the web app personalises a newly registered user without retraining (fold-in): `knn.py` (Item-kNN), `mf.py` (ALS via `implicit`, `fold_in` computes user factors from `H`), `content.py` (TF-IDF over `item_context` text; `ContentIndex` is indexed by *restaurants-table rows*, not CF columns). `st_hft.py` (ST-HFT: HFT item-topics + time-decay + personalised 2D KDE) also subclasses `Recommender`, but its `score_history(H, T, t_ref)` additionally takes the review-time matrix and a reference day. `st_als.py` (ST-ALS) has the same interface but shares the item factors `V` of the fitted `ALS` instead of learning its own (`compact()` drops them before pickling, `RecService.__init__` re-attaches them with `attach(models["ALS"])`). `st_lightgcn.py` (ST-LightGCN) trains LightGCN with BPR in plain NumPy/SciPy (no torch) and keeps only `item_embeddings`; ST-ALS and ST-LightGCN share the time-decay/KDE/z-score fusion in `spatiotemporal.py`, and the standalone LightGCN row of the evaluation is `variant(use_time=False, use_geo=False, use_stars=False)` of the same fit. `kb.py` is separate: a constraint-based `KnowledgeBase` (three-valued constraint evaluation with unknown attributes, minimal relaxations, MAUT utility, critiquing) over the whole restaurants table.
- **Evaluation baselines**: `experiments/run.py` also fits a `Popularity` baseline (`base.py`, not served) and reports a paired-bootstrap significance table (`recsys/eval/metrics.py::paired_bootstrap`) in `RESULTS.md`.
- **Hyperparameters** live in `PARAMS` in `recsys/experiments/run.py`, and `serving/build.py` imports `PARAMS` and `build()` from there, so changing them affects both the offline evaluation and the served models.
- **`recsys/serving/build.py`** fits the models on the full pre-cutoff split, removes heavy or redundant state before pickling (`ALS.U`, `Content.index`/`V`, every `m.split`) and writes `split.pkl`, `models.pkl`, `content.pkl`, `personas.parquet` and `meta.json`. **`service.py`**'s `RecService.__init__` reattaches these (`m.split = self.split`, `Content.attach(content)`). If you add model state, keep build and service in sync, and rerun `serving.build` after changing model classes, since the pickles depend on the class definitions.
- **Two index spaces** in `RecService`: CF columns (`split.items`, `self.upos`) and restaurants-table rows (`self.rpos`, used by the content index and the KB), mapped by `item_rest_row`. Mixing them up is the most likely source of wrong results.
- **Algorithm keys**: the API and frontend use `cf_basic` / `cf_advanced` / `content` / `st_hft` / `st_als` / `st_lightgcn` (the `ALGORITHMS` dict in `service.py`), which map to the model names `ItemKNN` / `ALS` / `Content` / `STHFT` / `STALS` / `STLightGCN`. The knowledge-based recommender goes through `/api/knowledge/search` and `/api/knowledge/critique`.
- **Backend** (`backend/app/`): `main.py` builds one `RecService` in the lifespan (in `STATE`). All recommendation endpoints require auth (`current_account`: PBKDF2 passwords and HMAC-signed tokens in `auth.py`, key from `APP_SECRET`). `db.py` is a SQLite app DB (`APP_DB`, default `data/app.db`) holding the accounts, the signup-form `profile` JSON (which becomes the default KB constraints and location) and the ratings given on the website. `/api/recommend/{algo}` uses `history_timed` for every algorithm flagged `"timed": True` in `ALGORITHMS` (`st_hft`, `st_als`, `st_lightgcn`; history + review times + `t_ref`; for accounts with a Yelp history, web ratings are capped at the cutoff day so they do not age the Yelp history). A user's history = their Yelp history (demo accounts linked to a sample Yelp user via `yelp_user_id`), overridden by their website ratings. For demo users, items they liked after the cutoff are flagged as `hit` in the results. When `frontend/dist` exists, `main.py` also serves the SPA (catch-all route).
- **Frontend** (`frontend/src/`): React 18 + React Router + Tailwind + react-leaflet. `api.ts` holds the typed API client and the shared types (keep these in sync with the backend response shapes), `state.tsx` holds the auth/user context, and `main.tsx` wraps every route except login/register in `RequireAuth`.

## Gotchas

- `recsys/__init__.py` sets `OPENBLAS_NUM_THREADS=1` and reconfigures stdout to UTF-8, and `mf.py` skips `implicit`'s BLAS check, because `threadpoolctl` cannot load DLLs from non-ASCII (Vietnamese) paths on Windows. Keep `import recsys...` ahead of numpy-heavy imports in entry points.
- `.gitignore` anchors `/data/` to the repo root on purpose, so that the `recsys/data/` package is not ignored.
- `docs/BAO_CAO.md` and `docs/eda/` describe an earlier, larger version of the project (more algorithms and tables). `docs/SLIDES_KIEN_TRUC.md` and `docs/RESULTS.md` match the earlier 4-algorithm version (before ST-HFT; rerun `experiments.run` to regenerate `RESULTS.md` with all three ST models: ST-HFT, ST-ALS and ST-LightGCN). The current EDA is `notebooks/eda/01–08` → `docs/eda_v2/` (`make eda`).
