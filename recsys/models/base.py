"""Common interface of all recommenders.

Every model scores *all* items of the split's universe for a batch of users. Two entry points:

* ``score(uidx, ctx)`` for users seen in the fit period (offline evaluation);
* ``score_history(H, ctx)`` for an arbitrary history matrix ``H`` (rows = users, values = stars),
  which is how the web app scores brand-new users (fold-in) without retraining.

``ctx`` carries request context, currently the user's location ``{"lat": arr, "lon": arr}``.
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


def history_centroid(H: sp.csr_matrix, lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean location of the restaurants in each history row (the evaluation proxy for 'where the user is')."""
    B = H.copy()
    B.data = np.ones_like(B.data)
    n = np.maximum(np.asarray(B.sum(axis=1)).ravel(), 1)
    return (B @ lat) / n, (B @ lon) / n


def to_binary(H: sp.csr_matrix) -> sp.csr_matrix:
    B = H.copy().astype(np.float32)
    B.data = np.ones_like(B.data)
    return B


class Recommender:
    name = "base"

    def fit(self, split: Split) -> Recommender:
        self.split = split
        return self

    def score_history(self, H: sp.csr_matrix, ctx: dict | None = None) -> np.ndarray:
        raise NotImplementedError

    def score(self, uidx: np.ndarray, ctx: dict | None = None) -> np.ndarray:
        return self.score_history(self.split.X[uidx], ctx)

    def __repr__(self) -> str:
        return self.name
