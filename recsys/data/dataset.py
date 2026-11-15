"""Temporal split (D4) and the user x item matrix every model consumes.

A :class:`Split` is a *fit period* (what a model may learn from) plus a *target period*
(what we try to predict). Item universe = restaurants with >= ``MIN_ITEM_TRAIN`` distinct users
in the fit period (D3); every user with at least one fit interaction on the universe is kept,
so cold users (1-4 interactions) are part of the evaluation instead of being filtered out.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd
import scipy.sparse as sp

from recsys.config import CUTOFF, MIN_ITEM_TRAIN, TABLES, TEST_END


@lru_cache(maxsize=1)
def load_interactions() -> pd.DataFrame:
    return pd.read_parquet(TABLES["interactions"], columns=["review_id", "user_id", "business_id", "stars", "date"])


@lru_cache(maxsize=1)
def load_restaurants() -> pd.DataFrame:
    return pd.read_parquet(TABLES["restaurants"])


@lru_cache(maxsize=1)
def load_item_context() -> pd.DataFrame:
    return pd.read_parquet(TABLES["item_context"])


@dataclass
class Split:
    fit_end: pd.Timestamp
    target_end: pd.Timestamp
    target: pd.DataFrame  # interactions in the target period (first per pair), with uidx/iidx (-1 = unknown)
    users: np.ndarray  # user_id for each row index
    items: np.ndarray  # business_id for each column index
    X: sp.csr_matrix  # stars, n_users x n_items (latest fit-period review per pair)
    item_lat: np.ndarray
    item_lon: np.ndarray
    T: sp.csr_matrix | None = None  # day (since 1970-01-01) of each review in X; same sparsity pattern as X
    _bin: sp.csr_matrix | None = field(default=None, repr=False)

    @property
    def n_users(self) -> int:
        return self.X.shape[0]

    @property
    def n_items(self) -> int:
        return self.X.shape[1]

    @property
    def X_bin(self) -> sp.csr_matrix:
        if self._bin is None:
            b = self.X.copy()
            b.data = np.ones_like(b.data)
            self._bin = b
        return self._bin

    def item_popularity(self) -> np.ndarray:
        return np.asarray(self.X_bin.sum(axis=0)).ravel()

    def user_counts(self) -> np.ndarray:
        return np.diff(self.X.indptr)


@lru_cache(maxsize=1)
def make_split(fit_end: str = CUTOFF, target_end: str = TEST_END) -> Split:
    """Fit on interactions before ``fit_end``; target = interactions in ``[fit_end, target_end)``."""
    rv = load_interactions()
    t0, t1 = pd.Timestamp(fit_end), pd.Timestamp(target_end)
    fit = rv[rv.date < t0]
    fit = fit.sort_values(["date", "review_id"]).drop_duplicates(["user_id", "business_id"], keep="last")
    item_users = fit.groupby("business_id").size()
    items = np.sort(item_users[item_users >= MIN_ITEM_TRAIN].index.to_numpy())
    fit = fit[fit.business_id.isin(items)]
    users = np.sort(fit.user_id.unique())
    item_index, user_index = pd.Index(items), pd.Index(users)
    coords = (user_index.get_indexer(fit.user_id), item_index.get_indexer(fit.business_id))
    X = sp.csr_matrix((fit.stars.to_numpy(np.float32), coords), shape=(len(users), len(items)))
    days = (fit.date - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy() / 86400.0
    T = sp.csr_matrix((days.astype(np.float32), coords), shape=X.shape)  # same coords -> same pattern as X

    tgt = rv[(rv.date >= t0) & (rv.date < t1)]
    tgt = tgt.sort_values(["date", "review_id"]).drop_duplicates(["user_id", "business_id"], keep="first")
    tgt = tgt.assign(uidx=user_index.get_indexer(tgt.user_id), iidx=item_index.get_indexer(tgt.business_id))
    tgt = tgt.reset_index(drop=True)

    rest = load_restaurants().set_index("business_id").loc[items]
    return Split(fit_end=t0, target_end=t1, target=tgt, users=users, items=items, X=X, T=T,
                 item_lat=rest.latitude.to_numpy(), item_lon=rest.longitude.to_numpy())
