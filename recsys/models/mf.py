"""Advanced collaborative filtering: implicit-feedback matrix factorisation by Alternating Least Squares.

ALS (Hu, Koren & Volinsky, 2008) factorises the binary "has reviewed" matrix P ~ U V^T with confidence
c_ui = 1 + alpha * p_ui, minimising sum_ui c_ui (p_ui - u_u . v_i)^2 + reg (|U|^2 + |V|^2).
Training uses the ``implicit`` library; unseen users (web guests) are folded in with the closed-form
ALS user update implemented here, so the web app personalises after a few ratings without retraining.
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


class ALS(Recommender):
    name = "ALS"

    def __init__(self, factors: int = 256, reg: float = 0.05, alpha: float = 20.0, iterations: int = 20):
        self.factors, self.reg, self.alpha, self.iterations = factors, reg, alpha, iterations
        self.U: np.ndarray | None = None  # serving drops U (users x f); fold-in recomputes it exactly

    def fit(self, split: Split) -> ALS:
        from implicit.cpu.als import AlternatingLeastSquares

        _skip_blas_check()
        super().fit(split)
        C = to_binary(split.X)
        C.data *= self.alpha  # implicit uses c_ui = 1 + data
        model = AlternatingLeastSquares(factors=self.factors, regularization=self.reg, alpha=1.0,
                                        iterations=self.iterations, random_state=SEED,
                                        calculate_training_loss=False)
        model.fit(C, show_progress=False)
        self.U, self.V = np.asarray(model.user_factors), np.asarray(model.item_factors)
        return self

    def fold_in(self, H: sp.csr_matrix) -> np.ndarray:
        """x_u = (V^T V + V_I^T (C_I - I) V_I + reg I)^-1 V_I^T c_I  (one ALS half-step)."""
        V = self.V.astype(np.float64)
        G = V.T @ V + self.reg * np.eye(V.shape[1])
        B = to_binary(H)
        out = np.zeros((H.shape[0], V.shape[1]))
        for r in range(H.shape[0]):
            items = B.indices[B.indptr[r]:B.indptr[r + 1]]
            if len(items) == 0:
                continue
            c = np.full(len(items), 1 + self.alpha)
            Vi = V[items]
            out[r] = np.linalg.solve(G + Vi.T @ ((c - 1)[:, None] * Vi), Vi.T @ c)
        return out

    def score(self, uidx: np.ndarray) -> np.ndarray:
        if self.U is None:
            return self.score_history(self.split.X[uidx])
        return (self.U[uidx] @ self.V.T).astype(np.float32)

    def score_history(self, H: sp.csr_matrix) -> np.ndarray:
        return (self.fold_in(H) @ self.V.T).astype(np.float32)
