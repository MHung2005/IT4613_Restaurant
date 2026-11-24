"""Basic collaborative filtering: item-based k-nearest neighbours on the rating matrix (from scratch on scipy.sparse).

Method 2 of the project (Hybrid Item-kNN): the knowledge-based filter keeps the candidates, Item-kNN ranks them by
the user's rating history instead of the hand-weighted MAUT utility. It ignores review text, review times and
locations (those come with HFT and ST-HFT).

The model works on the rating matrix X (x_uj = stars 1-5, 0 = not rated), never on a binary "has reviewed" matrix,
so a 1-star review weighs a fifth of a 5-star one, both in the similarities and in the scores:

    sim(i, j)  = cos(X[:, i], X[:, j]) * n_ij / (n_ij + shrink)   (n_ij = number of users who rated both)
    score(u, i) = sum_j sim(i, j) * x_uj   over the items j in the user's history

The similarities are pruned to the k largest per item.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from recsys.data.dataset import Split
from recsys.models.base import Recommender


def prune_topk_dense(S: np.ndarray, k: int) -> sp.csr_matrix:
    """Keep the k largest entries of each row of a dense similarity matrix."""
    n = S.shape[0]
    k = min(k, n - 1)
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(S, idx, axis=1)
    rows = np.repeat(np.arange(n), k)
    M = sp.csr_matrix((vals.ravel(), (rows, idx.ravel())), shape=S.shape)
    M.eliminate_zeros()
    return M


class ItemKNN(Recommender):
    name = "ItemKNN"

    def __init__(self, k: int = 200, shrink: float = 10.0):
        self.k, self.shrink = k, shrink

    def fit(self, split: Split) -> ItemKNN:
        super().fit(split)
        X = split.X.astype(np.float32)  # stars
        dots = (X.T @ X).toarray()
        norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=0)).ravel())
        rated = (X != 0).astype(np.float32)  # only to count n_ij for the shrinkage
        co = (rated.T @ rated).toarray()
        S = dots / (np.outer(norms, norms) + 1e-9)
        S *= co / (co + self.shrink + 1e-9)  # epsilon: shrink=0 must not turn 0/0 into NaN
        del dots, co
        np.fill_diagonal(S, 0.0)
        self.S = prune_topk_dense(S, self.k).T.tocsr()  # column j = neighbours of item j
        return self

    def score_history(self, H: sp.csr_matrix) -> np.ndarray:
        return np.asarray((H.astype(np.float32) @ self.S).todense(), dtype=np.float32)

    def neighbours(self, iidx: int, n: int = 10) -> list[tuple[int, float]]:
        col = self.S[:, iidx].toarray().ravel()
        top = np.argsort(-col)[:n]
        return [(int(j), float(col[j])) for j in top if col[j] > 0]
