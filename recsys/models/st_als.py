"""Spatio-temporal ALS (ST-ALS): implicit-feedback ALS with recency-weighted fold-in + personalised 2D KDE.

It replaces the HFT review-topic component of :mod:`recsys.models.st_hft` by the plain ALS item factors ``Y`` of
:class:`recsys.models.mf.ALS`, so ALS vs ST-ALS vs ST-HFT isolates what each ingredient adds:

* **Preference**: the user vector is the closed-form ALS fold-in, but the confidence of an interaction decays with
  its age, ``c_ui = 1 + alpha * r_ui * w_time(t_ui)`` with the same ``w_time = exp(-ln2/H * dt)`` as ST-HFT.
  ``r_ui = 1`` for an observed interaction (implicit feedback, as in the ALS backbone, which is trained on the
  binary "has reviewed" matrix); the score is ``p_hat = x_u . y_i``.
* **Space**: the same 2D Gaussian KDE over the km plane as ST-HFT (:func:`recsys.models.st_hft.kde_density`).
* **Fusion**: ``score = (1 - b) z(p_hat) + b z(log(p_KDE + eps))``, z-scored over the items the user has not
  seen (``b = beta_geo``, or 0 for a user without usable coordinates): the same combination as ST-HFT.

The item factors are *shared* with a fitted ``ALS`` (``fit`` with ``als=``, or :meth:`attach` after unpickling) or
learned by a private ALS backbone when no ALS is given. ``compact()`` drops them before pickling so ``models.pkl``
does not store them twice.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

import recsys  # noqa: F401  (before numpy-heavy imports in entry points: BLAS thread settings)
from recsys.config import ST_ALS
from recsys.data.dataset import Split
from recsys.models.base import Recommender
from recsys.models.mf import ALS
from recsys.models.spatiotemporal import SpatioTemporalScoring
from recsys.models.st_hft import ages_since, row_days, to_km_plane


class SpatioTemporalALS(SpatioTemporalScoring, Recommender):
    name = "ST-ALS"

    def __init__(self, factors: int = 256, alpha: float = 20.0, reg: float = 0.05, iterations: int = 20,
                 half_life_days: float = ST_ALS["half_life_days"],
                 kde_bandwidth_km: float = ST_ALS["kde_bandwidth_km"], beta_geo: float = ST_ALS["beta_geo"],
                 use_time: bool = True, use_geo: bool = True, als: ALS | None = None):
        self.factors, self.alpha, self.reg, self.iterations = factors, alpha, reg, iterations
        self.half_life_days, self.h, self.beta_geo = half_life_days, kde_bandwidth_km, beta_geo
        self.use_time, self.use_geo = use_time, use_geo
        self.als = als  # fitted ALS whose item factors are shared (experiments / build); None = own backbone
        self.V: np.ndarray | None = None  # item factors Y (n_items x factors), see attach()
        self.xy: np.ndarray | None = None  # (x, y) km plane of the items
        self._gram: np.ndarray | None = None  # Y^T Y + reg I, computed in attach()

    # ------------------------------------------------------------------ fit / state
    def fit(self, split: Split) -> SpatioTemporalALS:
        super().fit(split)
        als = self.als
        if als is None:
            als = ALS(self.factors, self.reg, self.alpha, self.iterations).fit(split)
        self.attach(als)
        self.als = None
        self.xy = to_km_plane(split.item_lat, split.item_lon).astype(np.float32)
        return self

    def attach(self, als: ALS) -> SpatioTemporalALS:
        """Bind the item factors of a fitted ALS (and its ``alpha``/``reg``: the fold-in must match the backbone)."""
        if getattr(als, "V", None) is None:
            raise ValueError("ALS must be fitted before its item factors can be shared")
        self.V, self.alpha, self.reg = als.V, als.alpha, als.reg
        Y = self.V.astype(np.float64)
        self._gram = Y.T @ Y + self.reg * np.eye(Y.shape[1])
        return self

    def compact(self) -> SpatioTemporalALS:
        """Drop the shared item factors, their Gram matrix and the split before pickling (the service re-attaches)."""
        self.V, self.als, self.split, self._gram = None, None, None, None
        return self

    def fold_in(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None, t_ref: float | None = None) -> np.ndarray:
        """x_u = (Y^T Y + reg I + Y_I^T (C_I - I) Y_I)^-1 Y_I^T c_I with c_ui = 1 + alpha * w_time(t_ui)."""
        H = H.tocsr()
        Y = self.V.astype(np.float64)
        G = self._gram
        days = row_days(H, T)
        out = np.zeros((H.shape[0], Y.shape[1]))
        for r in range(H.shape[0]):
            s, e = H.indptr[r], H.indptr[r + 1]
            if e == s:
                continue
            Yi = Y[H.indices[s:e]]
            c = 1.0 + self.alpha * self.time_weight(ages_since(days[s:e], t_ref))
            out[r] = np.linalg.solve(G + Yi.T @ ((c - 1)[:, None] * Yi), Yi.T @ c)
        return out

    def _preference(self, H: sp.csr_matrix, T: sp.csr_matrix | None, t_ref: float | None) -> np.ndarray:
        return self.fold_in(H, T, t_ref) @ self.V.T.astype(np.float64)
