"""Temporal splits (D4) and the user x item matrices every model consumes.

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

from recsys.config import MIN_ITEM_TRAIN, PROCESSED, PROTOCOLS


@lru_cache(maxsize=1)
def load_reviews() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "reviews.parquet", columns=["review_id", "user_id", "business_id",
                                                                     "stars", "date"])


@lru_cache(maxsize=1)
def load_restaurants() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "restaurants.parquet")


@lru_cache(maxsize=1)
def load_tips() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "tips.parquet", columns=["user_id", "business_id", "date"])


@dataclass
class Split:
    name: str
    fit_end: pd.Timestamp
    target_start: pd.Timestamp
    target_end: pd.Timestamp
    fit: pd.DataFrame  # one row per (user, item) in the fit period, latest review kept; uidx/iidx columns
    target: pd.DataFrame  # reviews in the target period (first review per pair), with uidx/iidx (-1 = unknown)
    users: np.ndarray  # user_id for each row index
    items: np.ndarray  # business_id for each column index
    X: sp.csr_matrix  # stars, n_users x n_items
    item_lat: np.ndarray
    item_lon: np.ndarray
    tips: sp.csr_matrix | None = None  # binary tip matrix (fit period), only built on request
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


def _build(name: str, fit_end: str, target_start: str, target_end: str, with_tips: bool) -> Split:
    rv = load_reviews()
    fit_end_ts, t0, t1 = pd.Timestamp(fit_end), pd.Timestamp(target_start), pd.Timestamp(target_end)
    fit = rv[rv.date < fit_end_ts]
    fit = fit.sort_values(["date", "review_id"]).drop_duplicates(["user_id", "business_id"], keep="last")
    item_users = fit.groupby("business_id").size()
    items = np.sort(item_users[item_users >= MIN_ITEM_TRAIN].index.to_numpy())
    fit = fit[fit.business_id.isin(items)]
    users = np.sort(fit.user_id.unique())
    item_index = pd.Index(items)
    user_index = pd.Index(users)
    fit = fit.assign(uidx=user_index.get_indexer(fit.user_id), iidx=item_index.get_indexer(fit.business_id))
    fit = fit.sort_values(["uidx", "date"]).reset_index(drop=True)
    X = sp.csr_matrix((fit.stars.to_numpy(np.float32), (fit.uidx, fit.iidx)), shape=(len(users), len(items)))

    tgt = rv[(rv.date >= t0) & (rv.date < t1)]
    tgt = tgt.sort_values(["date", "review_id"]).drop_duplicates(["user_id", "business_id"], keep="first")
    tgt = tgt.assign(uidx=user_index.get_indexer(tgt.user_id), iidx=item_index.get_indexer(tgt.business_id))
    tgt = tgt.reset_index(drop=True)

    rest = load_restaurants().set_index("business_id").loc[items]
    split = Split(name=name, fit_end=fit_end_ts, target_start=t0, target_end=t1, fit=fit, target=tgt,
                  users=users, items=items, X=X, item_lat=rest.latitude.to_numpy(),
                  item_lon=rest.longitude.to_numpy())
    if with_tips:
        tp = load_tips()
        tp = tp[(tp.date < fit_end_ts)]
        tp = tp.assign(uidx=user_index.get_indexer(tp.user_id), iidx=item_index.get_indexer(tp.business_id))
        tp = tp[(tp.uidx >= 0) & (tp.iidx >= 0)].drop_duplicates(["uidx", "iidx"])
        split.tips = sp.csr_matrix((np.ones(len(tp), np.float32), (tp.uidx, tp.iidx)), shape=X.shape)
    return split


@lru_cache(maxsize=4)
def make_split(protocol: str = "main", phase: str = "val", with_tips: bool = False) -> Split:
    """``phase='val'``: fit on train, target = val. ``phase='test'``: fit on train+val, target = test."""
    p = PROTOCOLS[protocol]
    if phase == "val":
        if p.val_end is None:
            raise ValueError(f"protocol {protocol} has no validation period")
        return _build(f"{protocol}/val", p.train_end, p.train_end, p.val_end, with_tips)
    fit_end = p.val_end or p.train_end
    return _build(f"{protocol}/test", fit_end, fit_end, p.test_end, with_tips)


def make_serving_split(cutoff: str) -> Split:
    """Everything before ``cutoff`` (used to fit the models served by the web app)."""
    return _build("serving", cutoff, cutoff, cutoff, with_tips=False)
