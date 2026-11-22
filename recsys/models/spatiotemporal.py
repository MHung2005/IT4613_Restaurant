"""Shared scoring of the spatio-temporal CF models (ST-ALS, ST-LightGCN).

A model supplies ``_preference(H, T, t_ref)`` (preference scores over the CF universe from a timed history) and the
attributes below; this mixin adds the exponential time-decay, the personalised 2D KDE and the z-score fusion

    score = (1 - b) * z(preference) + b * z(log(p_KDE + eps))

with z-scores over the items the user has not seen, ``b = beta_geo`` for a user with usable coordinates and
``b = 0`` for one without (constant log-density), i.e. the same convex combination as ST-HFT so the three
spatio-temporal models are comparable. Both use the same helpers as :mod:`recsys.models.st_hft`.
"""

from __future__ import annotations

import copy

import numpy as np
import scipy.sparse as sp

import recsys  # noqa: F401  (before numpy-heavy imports in entry points: BLAS thread settings)
from recsys.models.st_hft import KDE_EPS, day_of, decay_weight, kde_density, zscore


class SpatioTemporalScoring:
    """Mixin for :class:`recsys.models.base.Recommender` subclasses.

    Expects ``half_life_days``, ``h`` (KDE bandwidth in km), ``beta_geo``, ``use_time``, ``use_geo``, ``xy`` (the
    (n_items, 2) km plane of the items), ``split`` and a ``_preference`` method."""

    half_life_days: float
    h: float
    beta_geo: float
    use_time: bool
    use_geo: bool
    xy: np.ndarray | None

    def _preference(self, H: sp.csr_matrix, T: sp.csr_matrix | None, t_ref: float | None) -> np.ndarray:
        raise NotImplementedError

    def variant(self, **changes):
        """Shallow copy sharing the fitted arrays with some scoring options changed (e.g. ``beta_geo``)."""
        m = copy.copy(self)
        for k, v in changes.items():
            setattr(m, k, v)
        return m

    def time_weight(self, age_days: np.ndarray) -> np.ndarray:
        if not self.use_time:
            return np.ones_like(np.asarray(age_days, dtype=np.float64))
        return decay_weight(age_days, self.half_life_days)

    def area_fit(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None, t_ref: float | None = None) -> np.ndarray:
        """KDE density (rows x n_items, in [0, 1]) of how well each item fits the user's usual dining areas."""
        return kde_density(self.xy, self.h, H, T, self.time_weight, t_ref)[0]

    def score_parts(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None, t_ref: float | None = None):
        """``(preference scores, log KDE scores)``, both (rows x n_items) over the CF universe, before fusion."""
        H = H.tocsr()
        pref = self._preference(H, T, t_ref).astype(np.float32)
        if self.use_geo and self.beta_geo > 0:
            log_kde = np.log(self.area_fit(H, T, t_ref) + KDE_EPS).astype(np.float32)
        else:
            log_kde = np.zeros_like(pref)
        return pref, log_kde

    def fuse(self, pref: np.ndarray, log_kde: np.ndarray, H: sp.csr_matrix) -> np.ndarray:
        """``(1 - b) z(pref) + b z(log_kde)``, z-scores over the unseen items of each row; ``b = 0`` where the
        row has no usable coordinates (then the score is ``z(pref)``)."""
        H = H.tocsr()
        unseen = np.ones(pref.shape, dtype=bool)
        unseen[np.repeat(np.arange(H.shape[0]), np.diff(H.indptr)), H.indices] = False
        score = zscore(pref, unseen)
        has_geo = (log_kde.max(1) - log_kde.min(1)) > 1e-6  # constant log-density = no usable coordinates
        if self.use_geo and self.beta_geo > 0:
            b = (self.beta_geo * has_geo)[:, None]
            score = (1 - b) * score + b * zscore(log_kde, unseen)
        return score.astype(np.float32)

    def score_history(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None,
                      t_ref: float | None = None) -> np.ndarray:
        return self.fuse(*self.score_parts(H, T, t_ref), H)

    def score(self, uidx: np.ndarray) -> np.ndarray:
        T = self.split.T[uidx] if self.split.T is not None else None
        return self.score_history(self.split.X[uidx], T, day_of(self.split.fit_end))  # same reference as training

    def predict_for_user(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None, k: int = 20,
                         t_ref: float | None = None):
        """Top-``k`` unseen items (CF columns) and scores for one history row; ties go to the lower index."""
        s = self.score_history(H, T, t_ref)[0].astype(np.float64)
        s[H.indices] = -np.inf
        top = np.argsort(-s, kind="stable")[:k]
        return top, s[top]
