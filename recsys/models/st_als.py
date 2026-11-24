"""Spatio-temporal ALS (ST-ALS): implicit-feedback ALS item factors + recency-weighted fold-in + personalised 2D KDE.

It replaces the HFT review-topic component of :mod:`recsys.models.st_hft` by implicit-feedback ALS item factors
``Y`` (Hu, Koren & Volinsky, 2008), so ST-ALS vs ST-HFT isolates what the review topics add:

* **Item factors**: ALS on the binary "has reviewed" matrix with confidence ``c_ui = 1 + alpha``, trained with the
  ``implicit`` library (:meth:`SpatioTemporalALS.fit`). Only the item factors are kept; every user, including the
  users of the fit period, is folded in.
* **Preference**: the user vector is the closed-form ALS fold-in, but the confidence of an interaction decays with
  its age, ``c_ui = 1 + alpha * r_ui * w_time(t_ui)`` with the same ``w_time = exp(-ln2/H * dt)`` as ST-HFT.
  ``r_ui = 1`` for an observed interaction (implicit feedback); the score is ``p_hat = x_u . y_i``.
* **Space**: the same 2D Gaussian KDE over the km plane as ST-HFT (:func:`recsys.models.spatiotemporal.kde_density`).
* **Fusion**: ``score = (1 - b) z(p_hat) + b z(log(p_KDE + eps))``, z-scored over the items the user has not
  seen (``b = beta_geo``, or 0 for a user without usable coordinates): the same combination as ST-HFT.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

import recsys  # noqa: F401  (before numpy-heavy imports in entry points: BLAS thread settings)
from recsys.config import SEED, ST_SHARED
from recsys.data.dataset import Split
from recsys.models.base import Recommender, to_binary
from recsys.models.spatiotemporal import SpatioTemporalScoring, ages_since, row_days, to_km_plane


def _skip_blas_check() -> None:
    """implicit calls threadpoolctl to warn about BLAS threads; that crashes on non-ASCII paths."""
    import implicit.cpu.als
    import implicit.utils

    implicit.utils.check_blas_config = lambda: None
    implicit.cpu.als.check_blas_config = lambda: None


def als_item_factors(X: sp.csr_matrix, factors: int, reg: float, alpha: float, iterations: int) -> np.ndarray:
    """Item factors (n_items x factors) of implicit-feedback ALS on the binary matrix of ``X``."""
    from implicit.cpu.als import AlternatingLeastSquares

    _skip_blas_check()
    C = to_binary(X)
    C.data *= alpha  # implicit uses c_ui = 1 + data
    model = AlternatingLeastSquares(factors=factors, regularization=reg, alpha=1.0, iterations=iterations,
                                    random_state=SEED, calculate_training_loss=False)
    model.fit(C, show_progress=False)
    return np.asarray(model.item_factors, dtype=np.float32)


class SpatioTemporalALS(SpatioTemporalScoring, Recommender):
    name = "ST-ALS"

    def __init__(self, factors: int = 256, alpha: float = 20.0, reg: float = 0.05, iterations: int = 20,
                 half_life_days: float = ST_SHARED["half_life_days"],
                 kde_bandwidth_km: float = ST_SHARED["kde_bandwidth_km"], beta_geo: float = ST_SHARED["beta_geo"],
                 use_time: bool = True, use_geo: bool = True, item_factors: np.ndarray | None = None):
        self.factors, self.alpha, self.reg, self.iterations = factors, alpha, reg, iterations
        self.half_life_days, self.h, self.beta_geo = half_life_days, kde_bandwidth_km, beta_geo
        self.use_time, self.use_geo = use_time, use_geo
        self.V: np.ndarray | None = item_factors  # item factors Y (n_items x factors); given = no ALS training
        self.xy: np.ndarray | None = None  # (x, y) km plane of the items
        self._gram: np.ndarray | None = None  # Y^T Y + reg I, cached

    @property
    def item_vectors(self) -> np.ndarray:
        """Item vectors of the preference model (the ALS factors): the web app explains with their cosine."""
        return self.V

    # ------------------------------------------------------------------ fit / state
    def fit(self, split: Split) -> SpatioTemporalALS:
        super().fit(split)
        if self.V is None:
            self.V = als_item_factors(split.X, self.factors, self.reg, self.alpha, self.iterations)
        self._gram = None
        self.xy = to_km_plane(split.item_lat, split.item_lon).astype(np.float32)
        return self

    @property
    def gram(self) -> np.ndarray:
        if self._gram is None:
            Y = self.V.astype(np.float64)
            self._gram = Y.T @ Y + self.reg * np.eye(Y.shape[1])
        return self._gram

    def compact(self) -> SpatioTemporalALS:
        """Drop the split and the cached Gram matrix before pickling (the Gram matrix is recomputed on demand)."""
        self.split, self._gram = None, None
        return self

    def fold_in(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None, t_ref: float | None = None) -> np.ndarray:
        """x_u = (Y^T Y + reg I + Y_I^T (C_I - I) Y_I)^-1 Y_I^T c_I with c_ui = 1 + alpha * w_time(t_ui)."""
        H = H.tocsr()
        Y = self.V.astype(np.float64)
        G = self.gram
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
