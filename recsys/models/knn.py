"""Basic collaborative filtering: item-based k-nearest neighbours (implemented from scratch on scipy.sparse).

Method 2 of the project (Hybrid Item-kNN): the knowledge-based filter keeps the candidates, Item-kNN ranks them by
the user's rating history instead of the hand-weighted MAUT utility. It ignores review text, review times and
locations (those come with HFT and ST-HFT).

sim(i, j) = cosine between the item columns (implicit feedback, or adjusted cosine on user-mean-centred
ratings), multiplied by the shrinkage factor n_ij / (n_ij + shrink) and pruned to the k largest per item;
score(u, i) = sum_j sim(i, j) * x_uj over the items j in the user's history.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from recsys.data.dataset import Split
from recsys.models.base import Recommender, to_binary


def center_rows(X: sp.csr_matrix) -> sp.csr_matrix:
    """Subtract each user's mean rating from their non-zero entries (adjusted cosine / Pearson style)."""
    C = X.copy().astype(np.float32)
    n = np.diff(C.indptr)
    means = np.asarray(C.sum(axis=1)).ravel() / np.maximum(n, 1)
    C.data -= np.repeat(means, n)
    C.data[C.data == 0] = 1e-3  # keep explicit zeros (average ratings) as tiny positives
    return C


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

    def __init__(self, k: int = 200, shrink: float = 10.0, similarity: str = "cosine"):
        if similarity not in ("cosine", "adjusted"):
            raise ValueError(similarity)
        self.k, self.shrink, self.similarity = k, shrink, similarity

    def _features(self, H: sp.csr_matrix) -> sp.csr_matrix:
        return to_binary(H) if self.similarity == "cosine" else center_rows(H)

    def fit(self, split: Split) -> ItemKNN:
        super().fit(split)
        F = self._features(split.X)
        B = to_binary(split.X)
        dots = (F.T @ F).toarray().astype(np.float32)
        norms = np.sqrt(np.asarray(F.multiply(F).sum(axis=0)).ravel()).astype(np.float32)
        co = (B.T @ B).toarray().astype(np.float32)  # co-rating counts, for shrinkage
        S = dots / (np.outer(norms, norms) + 1e-9)
        S *= co / (co + self.shrink + 1e-9)  # epsilon: shrink=0 must not turn 0/0 into NaN
        del dots, co
        np.fill_diagonal(S, 0.0)
        if self.similarity == "adjusted":
            S = np.maximum(S, 0)  # negative neighbours do not recommend
        self.S = prune_topk_dense(S, self.k).T.tocsr()  # column j = neighbours of item j
        return self

    def score_history(self, H: sp.csr_matrix) -> np.ndarray:
        return np.asarray((self._features(H) @ self.S).todense(), dtype=np.float32)

    def neighbours(self, iidx: int, n: int = 10) -> list[tuple[int, float]]:
        col = self.S[:, iidx].toarray().ravel()
        top = np.argsort(-col)[:n]
        return [(int(j), float(col[j])) for j in top if col[j] > 0]
