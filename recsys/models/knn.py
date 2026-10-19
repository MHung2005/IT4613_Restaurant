"""Neighbourhood collaborative filtering (implemented from scratch on scipy.sparse).

* :class:`ItemKNN` - item-item similarity (cosine on implicit feedback, or adjusted cosine on
  user-mean-centred ratings) with shrinkage and top-k pruning; score(u, i) = sum_j sim(i, j) * x_uj.
* :class:`UserKNN` - user-user cosine with shrinkage; score(u, i) = sum_v sim(u, v) * x_vi.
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
    def __init__(self, k: int = 200, shrink: float = 10.0, similarity: str = "cosine"):
        if similarity not in ("cosine", "adjusted"):
            raise ValueError(similarity)
        self.k, self.shrink, self.similarity = k, shrink, similarity
        self.name = f"ItemKNN-{similarity}"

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

    def score_history(self, H: sp.csr_matrix, ctx: dict | None = None) -> np.ndarray:
        return np.asarray((self._features(H) @ self.S).todense(), dtype=np.float32)

    def neighbours(self, iidx: int, n: int = 10) -> list[tuple[int, float]]:
        col = self.S[:, iidx].toarray().ravel()
        top = np.argsort(-col)[:n]
        return [(int(j), float(col[j])) for j in top if col[j] > 0]


class UserKNN(Recommender):
    def __init__(self, k: int = 100, shrink: float = 10.0):
        self.k, self.shrink = k, shrink
        self.name = "UserKNN"

    def fit(self, split: Split) -> UserKNN:
        super().fit(split)
        self.B = to_binary(split.X)
        self.BT = self.B.T.tocsr()
        self.n = np.diff(self.B.indptr).astype(np.float32)
        return self

    def _scores(self, Hb: sp.csr_matrix, exclude: np.ndarray | None) -> np.ndarray:
        co = (Hb @ self.BT).tocsr()  # (b x n_users) co-rated counts
        n_h = np.diff(Hb.indptr).astype(np.float32)
        out = np.zeros((Hb.shape[0], self.B.shape[1]), dtype=np.float32)
        for r in range(Hb.shape[0]):
            s, e = co.indptr[r], co.indptr[r + 1]
            nb, c = co.indices[s:e], co.data[s:e].astype(np.float32)
            if exclude is not None:
                keep = nb != exclude[r]
                nb, c = nb[keep], c[keep]
            if len(nb) == 0:
                continue
            sim = c / np.sqrt(n_h[r] * self.n[nb]) * (c / (c + self.shrink))
            if len(nb) > self.k:
                top = np.argpartition(-sim, self.k - 1)[: self.k]
                nb, sim = nb[top], sim[top]
            out[r] = sim @ self.B[nb]
        return out

    def score(self, uidx: np.ndarray, ctx: dict | None = None) -> np.ndarray:
        return self._scores(self.B[uidx], exclude=np.asarray(uidx))

    def score_history(self, H: sp.csr_matrix, ctx: dict | None = None) -> np.ndarray:
        return self._scores(to_binary(H), exclude=None)


class EASE(Recommender):
    """Embarrassingly Shallow Autoencoder (Steck, 2019): closed-form item-item linear model."""

    name = "EASE"

    def __init__(self, lam: float = 200.0):
        self.lam = lam

    def fit(self, split: Split) -> EASE:
        super().fit(split)
        B = to_binary(split.X)
        G = (B.T @ B).toarray().astype(np.float64)
        G[np.diag_indices_from(G)] += self.lam
        P = np.linalg.inv(G)
        W = -P / np.diag(P)[None, :]
        np.fill_diagonal(W, 0.0)
        self.W = W.astype(np.float32)
        return self

    def score_history(self, H: sp.csr_matrix, ctx: dict | None = None) -> np.ndarray:
        R = to_binary(H) @ self.W  # W may be a pruned sparse matrix in serving
        return (R.toarray() if sp.issparse(R) else np.asarray(R)).astype(np.float32)
