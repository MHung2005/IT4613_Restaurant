"""Common interface of the history-based recommenders (ItemKNN, ALS, content-based).

Every model scores *all* items of the split's universe for a batch of users. Two entry points:

* ``score(uidx)`` for users seen in the fit period (offline evaluation);
* ``score_history(H)`` for an arbitrary history matrix ``H`` (rows = users, values = stars),
  which is how the web app scores a guest who rated a few restaurants (fold-in) without retraining.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from recsys.data.dataset import Split

EARTH_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance; broadcasts (b,1) against (n,)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def to_binary(H: sp.csr_matrix) -> sp.csr_matrix:
    B = H.copy().astype(np.float32)
    B.data = np.ones_like(B.data)
    return B


def mask_seen(scores: np.ndarray, H: sp.csr_matrix, value: float = -np.inf) -> np.ndarray:
    """Set ``scores[r, i] = value`` for every item ``i`` in history row ``r`` (in place; returns ``scores``)."""
    rows = np.repeat(np.arange(H.shape[0]), np.diff(H.indptr))
    scores[rows, H.indices] = value
    return scores


class Recommender:
    name = "base"

    def fit(self, split: Split) -> Recommender:
        self.split = split
        return self

    def score_history(self, H: sp.csr_matrix) -> np.ndarray:
        raise NotImplementedError

    def score(self, uidx: np.ndarray) -> np.ndarray:
        return self.score_history(self.split.X[uidx])

    def __repr__(self) -> str:
        return self.name


class Popularity(Recommender):
    """Baseline: every user gets the items ordered by their number of fit-period users (same list for everyone)."""

    name = "Popularity"

    def fit(self, split: Split) -> Popularity:
        super().fit(split)
        self.pop = split.item_popularity().astype(np.float32)
        return self

    def score_history(self, H: sp.csr_matrix) -> np.ndarray:
        return np.tile(self.pop, (H.shape[0], 1))
