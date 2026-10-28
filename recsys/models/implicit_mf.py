"""Implicit-feedback matrix factorisation using the ``implicit`` library (ALS, BPR).

ALS (Hu, Koren & Volinsky, 2008) uses confidence c_ui = 1 + alpha * w_ui; BPR (Rendle et al., 2009)
optimises pairwise ranking. New users are folded in with the closed-form ALS user update
(implemented here), which is what lets the web app personalise right after a few likes.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from recsys.config import SEED
from recsys.data.dataset import Split
from recsys.models.base import Recommender, to_binary


def _skip_blas_check() -> None:
    """implicit calls threadpoolctl to warn about BLAS threads; that crashes on non-ASCII paths."""
    import implicit.cpu.als
    import implicit.utils

    implicit.utils.check_blas_config = lambda: None
    implicit.cpu.als.check_blas_config = lambda: None


def _weights(X: sp.csr_matrix, mode: str) -> sp.csr_matrix:
    if mode == "binary":
        return to_binary(X)
    if mode == "stars":  # 1 star -> 0.2, 5 stars -> 1.0
        W = X.copy().astype(np.float32)
        W.data = W.data / 5.0
        return W
    raise ValueError(mode)


class _FactorModel(Recommender):
    # fold-in defaults; ALS overrides them with its own hyper-parameters
    reg = 0.01
    alpha = 1.0
    weighting = "binary"
    U: np.ndarray | None = None  # serving drops U (296k x f); fold-in recomputes it exactly

    def score(self, uidx: np.ndarray, ctx: dict | None = None) -> np.ndarray:
        if self.U is None:
            return self.score_history(self.split.X[uidx], ctx)
        return (self.U[uidx] @ self.V.T).astype(np.float32)

    def fold_in(self, H: sp.csr_matrix, alpha: float = 1.0) -> np.ndarray:
        """x_u = (V^T V + V_I^T (C_I - I) V_I + reg I)^-1 V_I^T c_I  (one ALS half-step)."""
        V = self.V.astype(np.float64)
        G = V.T @ V + self.reg * np.eye(V.shape[1])
        W = _weights(H, self.weighting)
        out = np.zeros((H.shape[0], V.shape[1]))
        for r in range(H.shape[0]):
            s, e = W.indptr[r], W.indptr[r + 1]
            if s == e:
                continue
            items, c = W.indices[s:e], 1 + alpha * W.data[s:e]
            Vi = V[items]
            out[r] = np.linalg.solve(G + Vi.T @ ((c - 1)[:, None] * Vi), Vi.T @ c)
        return out

    def score_history(self, H: sp.csr_matrix, ctx: dict | None = None) -> np.ndarray:
        return (self.fold_in(H, self.alpha) @ self.V.T).astype(np.float32)


class ALS(_FactorModel):
    name = "ALS"

    def __init__(self, factors: int = 128, reg: float = 0.05, alpha: float = 10.0, iterations: int = 20,
                 weighting: str = "binary", tips_weight: float = 0.0):
        self.factors, self.reg, self.alpha, self.iterations = factors, reg, alpha, iterations
        self.weighting, self.tips_weight = weighting, tips_weight

    def fit(self, split: Split) -> ALS:
        from implicit.cpu.als import AlternatingLeastSquares

        _skip_blas_check()
        super().fit(split)
        W = _weights(split.X, self.weighting)
        if self.tips_weight > 0 and split.tips is not None:
            T = split.tips.copy()
            T.data *= self.tips_weight
            W = W.maximum(T).tocsr()  # a tip counts as a weaker visit signal (ablation)
        C = W.copy()
        C.data = self.alpha * C.data  # implicit uses c_ui = 1 + data
        model = AlternatingLeastSquares(factors=self.factors, regularization=self.reg, alpha=1.0,
                                        iterations=self.iterations, random_state=SEED,
                                        calculate_training_loss=False)
        model.fit(C, show_progress=False)
        self.U, self.V = np.asarray(model.user_factors), np.asarray(model.item_factors)
        return self


class BPR(_FactorModel):
    name = "BPR"

    def __init__(self, factors: int = 128, lr: float = 0.05, reg: float = 0.01, iterations: int = 100):
        self.factors, self.lr, self.reg_bpr, self.iterations = factors, lr, reg, iterations
        self.reg = 0.1  # used only for fold-in of unseen users

    def fit(self, split: Split) -> BPR:
        from implicit.cpu.bpr import BayesianPersonalizedRanking

        _skip_blas_check()
        super().fit(split)
        model = BayesianPersonalizedRanking(factors=self.factors, learning_rate=self.lr,
                                            regularization=self.reg_bpr, iterations=self.iterations,
                                            random_state=SEED)
        model.fit(to_binary(split.X), show_progress=False)
        # implicit's BPR appends a bias column to item factors and a ones column to user factors
        self.U, self.V = np.asarray(model.user_factors), np.asarray(model.item_factors)
        return self
