"""Explicit-feedback matrix factorisation trained by SGD (implemented from scratch with numba).

* :class:`FunkSVD` - biased MF:  r_ui = mu + b_u + b_i + p_u . q_i
* :class:`SVDpp`   - SVD++ (Koren, 2008): p_u is augmented with |N(u)|^-1/2 * sum_{j in N(u)} y_j

Both optimise squared rating error, i.e. they are rating predictors. Ranking all items by the
predicted rating is exactly the "RMSE vs Top-K" question of experiment E3.
"""

from __future__ import annotations

import numba
import numpy as np
import scipy.sparse as sp

from recsys.config import SEED
from recsys.data.dataset import Split
from recsys.models.base import Recommender


@numba.njit(cache=True)
def _sgd_epoch(users, items, ratings, order, mu, bu, bi, P, Q, lr, reg, reg_b):
    loss = 0.0
    for t in order:
        u, i, r = users[t], items[t], ratings[t]
        pred = mu + bu[u] + bi[i] + np.dot(P[u], Q[i])
        e = r - pred
        loss += e * e
        bu[u] += lr * (e - reg_b * bu[u])
        bi[i] += lr * (e - reg_b * bi[i])
        pu = P[u].copy()
        P[u] += lr * (e * Q[i] - reg * P[u])
        Q[i] += lr * (e * pu - reg * Q[i])
    return loss / len(order)


@numba.njit(cache=True)
def _svdpp_epoch(indptr, indices, ratings, user_order, mu, bu, bi, P, Q, Y, lr, reg, reg_b, seed):
    np.random.seed(seed)
    loss = 0.0
    n = 0
    f = P.shape[1]
    for u in user_order:
        s, e_ = indptr[u], indptr[u + 1]
        if e_ == s:
            continue
        Nu = indices[s:e_]
        norm = 1.0 / np.sqrt(e_ - s)
        ysum = np.zeros(f)
        for j in Nu:
            ysum += Y[j]
        ysum *= norm
        grad_y = np.zeros(f)
        perm = np.random.permutation(e_ - s)
        for k in perm:
            i = indices[s + k]
            r = ratings[s + k]
            pu_eff = P[u] + ysum
            pred = mu + bu[u] + bi[i] + np.dot(pu_eff, Q[i])
            err = r - pred
            loss += err * err
            n += 1
            bu[u] += lr * (err - reg_b * bu[u])
            bi[i] += lr * (err - reg_b * bi[i])
            qi = Q[i].copy()
            Q[i] += lr * (err * pu_eff - reg * Q[i])
            P[u] += lr * (err * qi - reg * P[u])
            grad_y += err * norm * qi
        for j in Nu:  # one aggregated y update per user (standard speed-up)
            Y[j] += lr * (grad_y / (e_ - s) - reg * Y[j])
    return loss / max(n, 1)


class FunkSVD(Recommender):
    name = "FunkSVD"

    def __init__(self, factors: int = 64, epochs: int = 20, lr: float = 0.007, reg: float = 0.05,
                 reg_bias: float = 0.02, init_std: float = 0.05):
        self.f, self.epochs, self.lr, self.reg, self.reg_b, self.std = factors, epochs, lr, reg, reg_bias, init_std

    def _init(self, split: Split):
        rng = np.random.default_rng(SEED)
        coo = split.X.tocoo()
        self.mu = float(coo.data.mean())
        self.bu = np.zeros(split.n_users)
        self.bi = np.zeros(split.n_items)
        self.P = rng.normal(0, self.std, (split.n_users, self.f))
        self.Q = rng.normal(0, self.std, (split.n_items, self.f))
        return coo, rng

    def fit(self, split: Split) -> FunkSVD:
        super().fit(split)
        coo, rng = self._init(split)
        users, items = coo.row.astype(np.int64), coo.col.astype(np.int64)
        ratings = coo.data.astype(np.float64)
        self.history_ = []
        for _ in range(self.epochs):
            order = rng.permutation(len(ratings))
            self.history_.append(_sgd_epoch(users, items, ratings, order, self.mu, self.bu, self.bi,
                                            self.P, self.Q, self.lr, self.reg, self.reg_b))
        return self

    def predict(self, uidx: np.ndarray, iidx: np.ndarray) -> np.ndarray:
        p = self.mu + self.bu[uidx] + self.bi[iidx] + np.einsum("nf,nf->n", self.P[uidx], self.Q[iidx])
        return np.clip(p, 1, 5)

    def _user_vec(self, uidx):
        return self.P[uidx]

    def score(self, uidx: np.ndarray, ctx: dict | None = None) -> np.ndarray:
        s = self.bu[uidx][:, None] + self.bi[None, :] + self._user_vec(uidx) @ self.Q.T
        return (self.mu + s).astype(np.float32)

    def fold_in(self, H: sp.csr_matrix, reg: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Ridge solve of (b_u, p_u) for unseen users with item parameters fixed."""
        reg = self.reg * 10 if reg is None else reg
        out_b, out_p = np.zeros(H.shape[0]), np.zeros((H.shape[0], self.f))
        for r in range(H.shape[0]):
            s, e = H.indptr[r], H.indptr[r + 1]
            if s == e:
                continue
            items, y = H.indices[s:e], H.data[s:e] - self.mu - self.bi[H.indices[s:e]]
            A = np.hstack([np.ones((len(items), 1)), self.Q[items]])
            sol = np.linalg.solve(A.T @ A + reg * np.eye(self.f + 1), A.T @ y)
            out_b[r], out_p[r] = sol[0], sol[1:]
        return out_b, out_p

    def score_history(self, H: sp.csr_matrix, ctx: dict | None = None) -> np.ndarray:
        b, p = self.fold_in(H)
        return (self.mu + b[:, None] + self.bi[None, :] + p @ self.Q.T).astype(np.float32)


class SVDpp(FunkSVD):
    name = "SVD++"

    def fit(self, split: Split) -> SVDpp:
        Recommender.fit(self, split)
        _, rng = self._init(split)
        self.Y = rng.normal(0, self.std, (split.n_items, self.f))
        X = split.X.tocsr()
        indptr, indices = X.indptr.astype(np.int64), X.indices.astype(np.int64)
        ratings = X.data.astype(np.float64)
        self.history_ = []
        for ep in range(self.epochs):
            order = rng.permutation(split.n_users)
            self.history_.append(_svdpp_epoch(indptr, indices, ratings, order, self.mu, self.bu, self.bi,
                                              self.P, self.Q, self.Y, self.lr, self.reg, self.reg_b, SEED + ep))
        n = np.maximum(np.diff(indptr), 1)
        B = X.copy()
        B.data = np.ones_like(B.data)
        self.implicit_ = (B @ self.Y) / np.sqrt(n)[:, None]
        return self

    def _user_vec(self, uidx):
        return self.P[uidx] + self.implicit_[uidx]

    def predict(self, uidx: np.ndarray, iidx: np.ndarray) -> np.ndarray:
        p = self.mu + self.bu[uidx] + self.bi[iidx] + np.einsum("nf,nf->n", self._user_vec(uidx), self.Q[iidx])
        return np.clip(p, 1, 5)
