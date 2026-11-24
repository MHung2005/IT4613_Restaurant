"""Common interface of the history-based recommenders (Popularity, Item-kNN, HFT, ST-HFT).

Every model scores *all* items of the split's universe for a batch of users. Entry points:

* ``score(uidx)`` for users seen in the fit period (offline evaluation);
* ``score_history(H)`` for an arbitrary history matrix ``H`` (rows = users, values = stars),
  which is how the web app scores a guest who rated a few restaurants (fold-in) without retraining;
* ``score_parts(H, T, t_ref)`` -> ``fuse(parts, H)``: the path of the web app. By default the preference is
  ``score_history(H)`` without a spatial part and ``fuse`` is its z-score over the unseen items;
  :class:`recsys.models.spatiotemporal.SpatioTemporalScoring` overrides both (time-decay + 2D KDE).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from recsys.data.dataset import Split
from recsys.models.spatiotemporal import ScoreParts, unseen_mask, zscore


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

    def score_parts(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None,
                    t_ref: float | None = None) -> ScoreParts:
        """Preference scores (rows x n_items) without a spatial part: review times are ignored, ``has_geo`` False."""
        H = H.tocsr()
        pref = np.asarray(self.score_history(H), dtype=np.float32)
        zeros = np.zeros_like(pref)
        return ScoreParts(pref, zeros, zeros, np.zeros(H.shape[0], dtype=bool))

    def fuse(self, parts: ScoreParts, H: sp.csr_matrix) -> np.ndarray:
        """``z(pref)`` over the unseen items of each row (same scale as the spatio-temporal fusion)."""
        return zscore(parts.pref, unseen_mask(H)).astype(np.float32)

    def compact(self) -> Recommender:
        """Drop the split (reattached by :class:`recsys.serving.service.RecService`) before pickling."""
        self.split = None
        return self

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
