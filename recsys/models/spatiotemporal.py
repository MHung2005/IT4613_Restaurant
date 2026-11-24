"""Time, space and score fusion of the spatio-temporal model ST-HFT (method 4 of the project).

A model supplies ``_preference(H, T, t_ref)`` (preference scores over the CF universe from a timed history) and the
attributes below; :class:`SpatioTemporalScoring` adds the exponential time-decay, the personalised 2D KDE and the
z-score fusion

    score = (1 - b) * z(preference) + b * z(log(p_KDE + eps))

with z-scores over the items the user has not seen, ``b = beta_geo`` for a user with usable coordinates and ``b = 0``
for one without. Plain HFT (method 3) uses the same class with ``use_time = use_geo = False``.

The module-level functions are the pure building blocks: review days and ages (``day_of``, ``row_days``,
``ages_since``, ``decay_weight``), the km plane and distances (``to_km_plane``, ``haversine_km``), the KDE
(``kde_density``) and the row-wise ``zscore``.
"""

from __future__ import annotations

import copy
from typing import NamedTuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

import recsys  # noqa: F401  (before numpy-heavy imports in entry points: BLAS thread settings)
from recsys.config import CITY_CENTER, LIKE_THRESHOLD

EPOCH = pd.Timestamp("1970-01-01")
EARTH_KM = 6371.0
KDE_EPS = 1e-8  # log-density floor: log(p_KDE + KDE_EPS)


# ---------------------------------------------------------------------------------------------- time
def day_of(ts) -> float:
    """Days since 1970-01-01 of a timestamp (used as the reference time ``t_ref`` of the time-decay)."""
    return (pd.Timestamp(ts) - EPOCH).total_seconds() / 86400.0


def decay_weight(age_days, half_life_days: float) -> np.ndarray:
    """Time-decay ``exp(-ln2/H * dt)`` (dt in days, clipped at 0): 1 today, 0.5 after one half-life."""
    return np.exp(-np.log(2.0) / half_life_days * np.maximum(np.asarray(age_days, dtype=np.float64), 0.0))


def row_days(H: sp.csr_matrix, T: sp.csr_matrix | None) -> np.ndarray:
    """Review day of every stored entry of ``H`` (NaN = unknown), aligned with ``H.data``."""
    if T is None:
        return np.full(H.nnz, np.nan)
    if T.shape == H.shape and np.array_equal(T.indptr, H.indptr) and np.array_equal(T.indices, H.indices):
        return T.data.astype(np.float64)
    out = np.full(H.nnz, np.nan)
    for r in range(H.shape[0]):
        s, e = H.indptr[r], H.indptr[r + 1]
        if e > s:
            out[s:e] = np.asarray(T[r, H.indices[s:e]].todense()).ravel()
    return out


def ages_since(days: np.ndarray, t_ref: float | None = None) -> np.ndarray:
    """Age in days relative to ``t_ref`` (days since 1970); unknown review times -> age 0.

    ``t_ref=None`` falls back to the newest review of the row. Callers that know the right reference pass it:
    training and offline scoring use the split's ``fit_end``; serving uses ``fit_end`` for accounts with a Yelp
    history, so that reviews given on the website today do not make the Yelp history look years old."""
    if t_ref is None:
        t_ref = np.nanmax(days) if np.isfinite(days).any() else 0.0
    return np.nan_to_num(t_ref - days, nan=0.0)


# ---------------------------------------------------------------------------------------------- space
def to_km_plane(lat, lon, center=CITY_CENTER) -> np.ndarray:
    """Local equirectangular projection around ``center``: (n, 2) array of (x, y) in km."""
    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    lat0, lon0 = np.radians(center[0]), np.radians(center[1])
    x = EARTH_KM * (np.radians(lon) - lon0) * np.cos(lat0)
    y = EARTH_KM * (np.radians(lat) - lat0)
    return np.column_stack([x, y])


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance; broadcasts (b,1) against (n,)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def liked(stars: np.ndarray) -> np.ndarray:
    """Mask of the liked entries of a history row (>= ``LIKE_THRESHOLD`` stars); every entry when none is liked."""
    keep = np.asarray(stars) >= LIKE_THRESHOLD
    return keep if keep.any() else np.ones_like(keep)


def kde_density(xy: np.ndarray, bandwidth_km: float, H: sp.csr_matrix, T: sp.csr_matrix | None,
                time_weight, t_ref: float | None = None, max_points: int = 200):
    """Personalised 2D Gaussian KDE of the liked restaurants (:func:`liked`) of every row of ``H`` at every item.

    Returns ``(density (rows x n_items), has_geo (rows,))``; a point weighs ``max(stars - 2.5, 0.2) *
    time_weight(age)``. ``xy`` is the (n_items, 2) km plane from :func:`to_km_plane`."""
    H = H.tocsr()
    out = np.zeros((H.shape[0], len(xy)), dtype=np.float32)
    has_geo = np.zeros(H.shape[0], dtype=bool)
    days = row_days(H, T)
    for r in range(H.shape[0]):
        s, e = H.indptr[r], H.indptr[r + 1]
        if e == s:
            continue
        idx, stars = H.indices[s:e], H.data[s:e].astype(np.float64)
        pos = liked(stars)
        idx, stars = idx[pos], stars[pos]
        d = days[s:e][pos]
        ok = np.isfinite(xy[idx]).all(1)
        if not ok.any():
            continue
        idx, stars, d = idx[ok], stars[ok], d[ok]
        w = np.maximum(stars - 2.5, 0.2) * time_weight(ages_since(d, t_ref))
        if len(idx) > max_points:
            keep = np.argsort(-w, kind="stable")[:max_points]
            idx, w = idx[keep], w[keep]
        P = xy[idx].astype(np.float32)
        d2 = ((xy[None, :, :] - P[:, None, :]) ** 2).sum(-1)
        out[r] = (w[:, None].astype(np.float32) * np.exp(-d2 / (2 * bandwidth_km**2))).sum(0) / w.sum()
        has_geo[r] = True
    return out, has_geo


# ---------------------------------------------------------------------------------------------- fusion
def zscore(S: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Row-wise z-score of ``S`` using only the entries where ``mask`` is True."""
    cnt = np.maximum(mask.sum(1, keepdims=True), 1)
    mean = (S * mask).sum(1, keepdims=True) / cnt
    var = (((S - mean) ** 2) * mask).sum(1, keepdims=True) / cnt
    return (S - mean) / np.sqrt(var + 1e-9)


def unseen_mask(H: sp.csr_matrix) -> np.ndarray:
    """Boolean (rows x n_items): True where the item is not in the history row."""
    H = H.tocsr()
    unseen = np.ones(H.shape, dtype=bool)
    unseen[np.repeat(np.arange(H.shape[0]), np.diff(H.indptr)), H.indices] = False
    return unseen


class ScoreParts(NamedTuple):
    """The two scores fused by :meth:`SpatioTemporalScoring.fuse`, plus what the web app shows about them."""

    pref: np.ndarray  # (rows, n_items) preference of the model (ST-HFT: predicted stars)
    log_kde: np.ndarray  # (rows, n_items) log(p_KDE + KDE_EPS); zeros when the geo part is off
    density: np.ndarray  # (rows, n_items) p_KDE in [0, 1]; zeros when the geo part is off
    has_geo: np.ndarray  # (rows,) the row has liked restaurants with coordinates (b = 0 otherwise)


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

    def kde(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None, t_ref: float | None = None,
            max_points: int = 200):
        """``(density, has_geo)`` of the KDE: how well each item fits the user's usual dining areas."""
        return kde_density(self.xy, self.h, H, T, self.time_weight, t_ref, max_points)

    def score_parts(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None,
                    t_ref: float | None = None) -> ScoreParts:
        """Preference and KDE scores (rows x n_items) over the CF universe, before fusion."""
        H = H.tocsr()
        pref = self._preference(H, T, t_ref).astype(np.float32)
        if self.use_geo and self.beta_geo > 0:
            density, has_geo = self.kde(H, T, t_ref)
            log_kde = np.log(density + KDE_EPS).astype(np.float32)
        else:
            density, log_kde = np.zeros_like(pref), np.zeros_like(pref)
            has_geo = np.zeros(H.shape[0], dtype=bool)
        return ScoreParts(pref, log_kde, density, has_geo)

    def fuse(self, parts: ScoreParts, H: sp.csr_matrix) -> np.ndarray:
        """``(1 - b) z(pref) + b z(log_kde)``, z-scores over the unseen items of each row; ``b = 0`` where the
        row has no usable coordinates (then the score is ``z(pref)``)."""
        unseen = unseen_mask(H)
        score = zscore(parts.pref, unseen)
        if parts.has_geo.any():
            b = (self.beta_geo * parts.has_geo)[:, None]
            score = (1 - b) * score + b * zscore(parts.log_kde, unseen)
        return score.astype(np.float32)

    def score_history(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None,
                      t_ref: float | None = None) -> np.ndarray:
        return self.fuse(self.score_parts(H, T, t_ref), H)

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
