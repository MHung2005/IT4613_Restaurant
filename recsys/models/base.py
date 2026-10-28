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


def mask_seen(scores: np.ndarray, H: sp.csr_matrix, value: float = -np.inf) -> np.ndarray:
    """Set ``scores[r, i] = value`` for every item ``i`` in history row ``r`` (in place; returns ``scores``)."""
    rows = np.repeat(np.arange(H.shape[0]), np.diff(H.indptr))
    scores[rows, H.indices] = value
    return scores


def mmr_select(rel: np.ndarray, vecs: np.ndarray, k: int, lam: float) -> np.ndarray:
    """Maximal Marginal Relevance: positions of ``k`` candidates maximising lam * rel - (1 - lam) * max sim to
    the already chosen ones. ``rel`` is sorted descending; ``vecs`` are the L2-normalised candidate vectors."""
    if len(rel) <= k:
        return np.arange(len(rel))
    rel = (rel - rel.min()) / (rel.max() - rel.min() + 1e-9)
    sim = vecs @ vecs.T
    chosen = [0]
    maxsim = sim[0].copy()
    for _ in range(1, k):
        val = lam * rel - (1 - lam) * maxsim
        val[chosen] = -np.inf
        j = int(np.argmax(val))
        chosen.append(j)
        maxsim = np.maximum(maxsim, sim[j])
    return np.array(chosen)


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
