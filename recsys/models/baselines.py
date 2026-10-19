"""Non-personalised and lightly contextual baselines."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from recsys.data.dataset import Split
from recsys.models.base import Recommender, haversine_km, history_centroid


class Popularity(Recommender):
    """Most-reviewed restaurants of the fit period."""

    name = "Pop"

    def fit(self, split: Split) -> Popularity:
        super().fit(split)
        self.scores = np.log1p(split.item_popularity()).astype(np.float32)
        return self

    def score_history(self, H: sp.csr_matrix, ctx: dict | None = None) -> np.ndarray:
        return np.broadcast_to(self.scores, (H.shape[0], len(self.scores))).copy()


class BayesianRating(Recommender):
    """Best-rated restaurants with a Bayesian prior: (C*m + sum) / (C + n)."""

    name = "BayesRating"

    def __init__(self, prior_weight: float = 20.0):
        self.C = prior_weight

    def fit(self, split: Split) -> BayesianRating:
        super().fit(split)
        n = np.asarray((split.X > 0).sum(axis=0)).ravel()
        s = np.asarray(split.X.sum(axis=0)).ravel()
        m = s.sum() / n.sum()
        self.scores = ((self.C * m + s) / (self.C + n)).astype(np.float32)
        return self

    def score_history(self, H: sp.csr_matrix, ctx: dict | None = None) -> np.ndarray:
        return np.broadcast_to(self.scores, (H.shape[0], len(self.scores))).copy()


class GeoPopular(Recommender):
    """Popularity discounted by distance: log(1+pop) - d_km / scale.

    Location = ``ctx['lat'|'lon']`` when given (web app), else the centroid of the user's history.
    """

    name = "GeoPop"

    def __init__(self, scale_km: float = 2.0):
        self.scale_km = scale_km

    def fit(self, split: Split) -> GeoPopular:
        super().fit(split)
        self.pop = np.log1p(split.item_popularity()).astype(np.float32)
        return self

    def score_history(self, H: sp.csr_matrix, ctx: dict | None = None) -> np.ndarray:
        if ctx and "lat" in ctx:
            lat, lon = np.asarray(ctx["lat"]), np.asarray(ctx["lon"])
        else:
            lat, lon = history_centroid(H, self.split.item_lat, self.split.item_lon)
        d = haversine_km(lat[:, None], lon[:, None], self.split.item_lat[None, :], self.split.item_lon[None, :])
        return (self.pop[None, :] - d / self.scale_km).astype(np.float32)
