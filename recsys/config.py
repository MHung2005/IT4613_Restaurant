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
TABLES = {name: PROCESSED / f"{name}.parquet" for name in ("restaurants", "users", "interactions", "item_context")}

METRO = "Philadelphia, PA"  # D1
LOCAL_TZ = "America/New_York"  # D7: raw timestamps are UTC
CITY_CENTER = (39.9526, -75.1652)  # Philadelphia City Hall, default location in the web app

LIKE_THRESHOLD = 4  # D2: relevant <=> stars >= 4
MIN_ITEM_TRAIN = 10  # D3: item universe = restaurants with >= 10 users in the fit period
COLD_USER_MAX = 4  # D3: users with <= 4 fit interactions are "cold"
SEED = 42

# D4: models are fitted on everything before CUTOFF and evaluated on the following six months.
# ``item_context`` (review/tip text) only uses data before CUTOFF, so the content model never sees the future.
CUTOFF = "2019-07-01"
TEST_END = "2020-01-01"

# Spatio-temporal HFT (recsys/models/st_hft.py): HFT item-topics + time-decay + personalised 2D KDE
ST_HFT = {
    "K": 16,  # topics = latent factors
    "half_life_days": 365.0,  # H of the time-decay weight exp(-ln2/H * dt)
    "lambda_text": 0.1,  # weight of the review-text log-likelihood
    "kde_bandwidth_km": 1.5,  # h of the Gaussian kernel
    "beta_geo": 0.25,  # weight of the (z-scored) log KDE density in the final score
}

# Spatio-temporal LightGCN (recsys/models/st_lightgcn.py): same decay / KDE / fusion weights as ST-HFT and ST-ALS.
ST_LIGHTGCN = {
    "half_life_days": ST_HFT["half_life_days"],
    "kde_bandwidth_km": ST_HFT["kde_bandwidth_km"],
    "beta_geo": ST_HFT["beta_geo"],
}

# Spatio-temporal ALS (recsys/models/st_als.py): time-weighted ALS fold-in + the same 2D KDE as ST-HFT.
# Decay and KDE use the ST-HFT values so the two spatio-temporal models are comparable.
ST_ALS = {
    "half_life_days": ST_HFT["half_life_days"],
    "kde_bandwidth_km": ST_HFT["kde_bandwidth_km"],
    "beta_geo": ST_HFT["beta_geo"],  # score = (1 - beta_geo) z(preference) + beta_geo z(log KDE)
}
