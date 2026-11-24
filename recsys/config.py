"""Project-wide paths and the data decisions from docs/DATA_DECISIONS.md."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("RECSYS_DATA", ROOT / "data"))
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
ARTIFACTS = Path(os.environ.get("RECSYS_ARTIFACTS", ROOT / "artifacts"))
RESULTS = ROOT / "experiments" / "results"
DOCS = ROOT / "docs"

# The four processed tables every other module reads (built by ``python -m recsys.data.etl``)
TABLES = {name: PROCESSED / f"{name}.parquet" for name in ("restaurants", "users", "interactions", "item_text")}

METRO = "Philadelphia, PA"  # D1
LOCAL_TZ = "America/New_York"  # D7: raw timestamps are UTC
CITY_CENTER = (39.9526, -75.1652)  # Philadelphia City Hall, default location in the web app

LIKE_THRESHOLD = 4  # D2: relevant <=> stars >= 4
MIN_ITEM_TRAIN = 10  # D3: item universe = restaurants with >= 10 users in the fit period
COLD_USER_MAX = 4  # D3: users with <= 4 fit interactions are "cold"
SEED = 42

# D4: models are fitted on everything before CUTOFF and evaluated on the following six months.
# ``item_text`` (review/tip text) and the review/tip counts of ``restaurants`` only use data before CUTOFF, so no
# model sees the future; ``interactions`` stops at TEST_END (docs/SCHEMA.md).
CUTOFF = "2019-07-01"
TEST_END = "2020-01-01"

# Time-decay, KDE and fusion weight shared by the three spatio-temporal models (recsys/models/spatiotemporal.py), so
# ST-HFT, ST-ALS and ST-LightGCN differ only in their preference part.
ST_SHARED = {
    "half_life_days": 365.0,  # H of the time-decay weight exp(-ln2/H * dt)
    "kde_bandwidth_km": 1.5,  # h of the Gaussian kernel
    "beta_geo": 0.25,  # score = (1 - beta_geo) z(preference) + beta_geo z(log KDE)
}

# Spatio-temporal HFT (recsys/models/st_hft.py): HFT item-topics + the shared time-decay and KDE
ST_HFT = {
    "K": 16,  # topics = latent factors
    "half_life_days": ST_SHARED["half_life_days"],
    "lambda_text": 0.1,  # weight of the review-text log-likelihood
    "kde_bandwidth_km": ST_SHARED["kde_bandwidth_km"],
    "beta_geo": ST_SHARED["beta_geo"],
}
