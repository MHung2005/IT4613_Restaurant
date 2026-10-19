"""Project-wide paths and the data decisions from docs/DATA_DECISIONS.md."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("RECSYS_DATA", ROOT / "data"))
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
ARTIFACTS = Path(os.environ.get("RECSYS_ARTIFACTS", ROOT / "artifacts"))
RESULTS = ROOT / "experiments" / "results"
DOCS = ROOT / "docs"

METRO = "Philadelphia, PA"  # D1
LOCAL_TZ = "America/New_York"  # D7: raw timestamps are UTC
CITY_CENTER = (39.9526, -75.1652)  # Philadelphia City Hall, default location in the web app

LIKE_THRESHOLD = 4  # D2: relevant <=> stars >= 4
MIN_ITEM_TRAIN = 10  # D3: item universe = restaurants with >= 10 users in the fit period
COLD_USER_MAX = 4  # D3: users with <= 4 fit interactions are "cold"
SESSION_GAP_DAYS = 1.0  # D6
SEED = 42


@dataclass(frozen=True)
class Protocol:
    """A temporal evaluation protocol (D4). Dates are local, half-open intervals."""

    name: str
    train_end: str  # fit period for tuning = [start, train_end)
    val_end: str | None  # val = [train_end, val_end); test fit period = [start, val_end)
    test_end: str  # test = [val_end or train_end, test_end)


MAIN = Protocol("main", train_end="2019-01-01", val_end="2019-07-01", test_end="2020-01-01")
COVID = Protocol("covid", train_end="2020-03-01", val_end=None, test_end="2022-02-01")
PROTOCOLS = {p.name: p for p in (MAIN, COVID)}

# The web app serves models fitted on everything before this date, so the "Lab" page can show
# which recommendations a Yelp user really visited afterwards (the main test period).
SERVING_CUTOFF = MAIN.val_end
