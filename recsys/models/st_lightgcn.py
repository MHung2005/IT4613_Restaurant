"""Spatio-temporal LightGCN (ST-LightGCN): LightGCN item embeddings + recency-weighted fold-in + 2D KDE.

* **Graph CF** (He et al., SIGIR 2020). The bipartite user-item graph has an edge for every positive interaction
  (``stars >= LIKE_THRESHOLD``) of the fit period, ``A_norm = D^-1/2 A D^-1/2``, and the final embeddings are the
  mean of the linear propagation layers ``E = 1/(L+1) sum_l A_norm^l E0`` (no feature transform, no non-linearity).
  ``E0`` is trained with the BPR loss and L2 regularisation on (user, positive item, sampled negative) triplets.
  Training is plain NumPy/SciPy (the propagation is linear, so the gradient w.r.t. ``E0`` is the same propagation
  applied to the gradient w.r.t. ``E``): no PyTorch dependency, and the fitted model only keeps the
  ``item_embeddings`` matrix, so online scoring is a few NumPy products.
* **Fold-in** (any user, no retraining). ``e_u = normalize(sum_i w_ui e_i)`` over the positive interactions of the
  history, ``w_ui = r_ui * w_time(t_ui)`` with the time-decay of :mod:`recsys.models.spatiotemporal`;
  ``use_stars=False`` drops the star factor and ``use_time=False`` the decay (each factor becomes 1).
  Score: ``p_hat = e_u . e_i``.
  Note: the user vector is the normalised mean of the liked restaurants' vectors (a fold-in), *not* a user
  embedding learned through the propagation as in the original LightGCN (He et al., SIGIR 2020).
* **Space and fusion**: :class:`recsys.models.spatiotemporal.SpatioTemporalScoring`
  (``score = (1 - b) z(p_hat) + b z(log KDE)``, the same combination as ST-HFT).

``variant(use_time=False, use_geo=False, use_stars=False)`` is the standalone LightGCN: same embeddings, uniform
weights, beta = 0, so it differs from ST-LightGCN by exactly the three ingredients.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from scipy.special import expit

import recsys  # noqa: F401  (before numpy-heavy imports in entry points: BLAS thread settings)
from recsys.config import LIKE_THRESHOLD, SEED, ST_SHARED
from recsys.data.dataset import Split
from recsys.models.base import Recommender
from recsys.models.spatiotemporal import SpatioTemporalScoring, ages_since, liked, row_days, to_km_plane


def normalized_adjacency(B: sp.csr_matrix) -> sp.csr_matrix:
    """Symmetric normalised adjacency ``D^-1/2 A D^-1/2`` of the bipartite graph of the binary user x item ``B``.

    Rows/columns are the users first, then the items; isolated nodes (degree 0) stay zero."""
    B = B.tocsr().astype(np.float32)
    A = sp.bmat([[None, B], [B.T, None]], format="csr")
    deg = np.asarray(A.sum(1)).ravel()
    inv_sqrt = np.divide(1.0, np.sqrt(deg), out=np.zeros_like(deg), where=deg > 0)
    D = sp.diags(inv_sqrt)
    return (D @ A @ D).tocsr().astype(np.float32)


def propagate(A_norm: sp.csr_matrix, E0: np.ndarray, layers: int) -> np.ndarray:
    """``E = 1/(L+1) sum_{l=0..L} A_norm^l E0``. The operator is symmetric, so applying it to a gradient gives the
    gradient with respect to ``E0``."""
    layer, acc = E0, E0.copy()
    for _ in range(layers):
        layer = A_norm @ layer
        acc += layer
    return acc / (layers + 1)


def bpr_loss_grad(E: np.ndarray, n_users: int, u, pos, neg, E0: np.ndarray, reg: float):
    """BPR loss on a batch of triplets and its gradient w.r.t. the final embeddings ``E``.

    Returns ``(loss, margin, dE, dE0_reg)``: ``dE0_reg`` is the L2 gradient on the rows of ``E0`` the triplets touch."""
    eu, ep, en = E[u], E[n_users + pos], E[n_users + neg]
    x = ((ep - en) * eu).sum(1)
    B = len(u)
    rows = np.concatenate([u, n_users + pos, n_users + neg])
    e0 = E0[rows]
    loss = float(np.logaddexp(0.0, -x).mean() + 0.5 * reg * (e0 * e0).sum() / B)
    coef = (-expit(-x) / B).astype(np.float32)[:, None]  # d/dx of log(1 + exp(-x)), overflow-free
    vals = np.concatenate([coef * (ep - en), coef * eu, -coef * eu])
    S = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, np.arange(len(rows)))), shape=(len(E), len(rows)))
    return loss, float(x.mean()), S @ vals, S @ ((reg / B) * e0)


class SpatioTemporalLightGCN(SpatioTemporalScoring, Recommender):
    name = "ST-LightGCN"

    def __init__(self, dim: int = 64, layers: int = 3, epochs: int = 30, batch_size: int = 32768, lr: float = 0.01,
                 reg: float = 1e-4, half_life_days: float = ST_SHARED["half_life_days"],
                 kde_bandwidth_km: float = ST_SHARED["kde_bandwidth_km"], beta_geo: float = ST_SHARED["beta_geo"],
                 use_time: bool = True, use_geo: bool = True, use_stars: bool = True, seed: int = SEED,
                 verbose: bool = False):
        self.dim, self.layers, self.epochs = dim, layers, epochs
        self.batch_size, self.lr, self.reg = batch_size, lr, reg
        self.half_life_days, self.h, self.beta_geo = half_life_days, kde_bandwidth_km, beta_geo
        self.use_time, self.use_geo, self.use_stars = use_time, use_geo, use_stars
        self.seed, self.verbose = seed, verbose
        self.item_embeddings: np.ndarray | None = None  # (n_items, dim) float32: the only learned state kept
        self.xy: np.ndarray | None = None  # (x, y) km plane of the items
        self.loss_history: list[float] = []  # mean BPR loss per epoch
        self.margin_history: list[float] = []  # mean (positive - negative) score per epoch
        self.norm_history: list[float] = []  # mean norm of the 0-th layer embeddings per epoch (are they blowing up?)

    # ------------------------------------------------------------------ training
    def fit(self, split: Split) -> SpatioTemporalLightGCN:
        super().fit(split)
        t0 = time.time()
        rng = np.random.default_rng(self.seed)
        nu, ni = split.X.shape
        Apos = (split.X >= LIKE_THRESHOLD).astype(np.float32).tocsr()  # positive pre-cutoff interactions only
        Apos.eliminate_zeros()
        A_norm = normalized_adjacency(Apos)
        coo = Apos.tocoo()
        eu_all, ei_all = coo.row.astype(np.int64), coo.col.astype(np.int64)
        n_edges = len(eu_all)
        E0 = rng.normal(0, 0.1, (nu + ni, self.dim)).astype(np.float32)
        m, v = np.zeros_like(E0), np.zeros_like(E0)
        step = 0
        self.loss_history, self.margin_history, self.norm_history = [], [], []
        for epoch in range(self.epochs):
            order = rng.permutation(n_edges)
            losses, margins = [], []
            for s in range(0, n_edges, self.batch_size):
                b = order[s:s + self.batch_size]
                u, pos = eu_all[b], ei_all[b]
                neg = rng.integers(0, ni, len(b))
                clash = np.asarray(Apos[u, neg]).ravel() > 0  # one resampling pass for sampled positives
                neg[clash] = rng.integers(0, ni, int(clash.sum()))
                E = propagate(A_norm, E0, self.layers)
                loss, margin, dE, dE0_reg = bpr_loss_grad(E, nu, u, pos, neg, E0, self.reg)
                g = propagate(A_norm, dE, self.layers) + dE0_reg
                step += 1  # Adam on the whole embedding table
                m = 0.9 * m + 0.1 * g
                v = 0.999 * v + 0.001 * g * g
                E0 -= (self.lr * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)).astype(np.float32)
                losses.append(loss)
                margins.append(margin)
            self.loss_history.append(float(np.mean(losses)))
            self.margin_history.append(float(np.mean(margins)))
            self.norm_history.append(float(np.linalg.norm(E0, axis=1).mean()))
            if self.verbose:
                print(f"  LightGCN epoch {epoch + 1}/{self.epochs}: loss={self.loss_history[-1]:.4f} "
                      f"margin={self.margin_history[-1]:.3f} |E0|={self.norm_history[-1]:.3f} "
                      f"[{time.time() - t0:.0f}s]", flush=True)
        self.item_embeddings = propagate(A_norm, E0, self.layers)[nu:].astype(np.float32)
        self.xy = to_km_plane(split.item_lat, split.item_lon).astype(np.float32)
        return self

    def compact(self) -> SpatioTemporalLightGCN:
        """Drop the split before pickling; only ``item_embeddings`` and ``xy`` remain (no training state)."""
        self.split = None
        return self

    @property
    def item_vectors(self) -> np.ndarray:
        """Item vectors of the preference model (the graph embeddings): the web app explains with their cosine."""
        return self.item_embeddings

    # ------------------------------------------------------------------ fold-in
    def fold_in(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None, t_ref: float | None = None) -> np.ndarray:
        """``e_u = normalize(sum_i w_ui e_i)`` over the positive interactions of every row of ``H`` (all of them
        when there is no positive one); ``w_ui = r_ui * w_time`` (``r_ui`` = 1 if not ``use_stars``, ``w_time`` = 1 if
        not ``use_time``). Empty rows give zeros."""
        H = H.tocsr()
        E = self.item_embeddings.astype(np.float64)
        days = row_days(H, T)
        out = np.zeros((H.shape[0], E.shape[1]))
        for r in range(H.shape[0]):
            s, e = H.indptr[r], H.indptr[r + 1]
            if e == s:
                continue
            idx, stars = H.indices[s:e], H.data[s:e].astype(np.float64)
            keep = liked(stars)
            w = (stars[keep] if self.use_stars else 1.0) * self.time_weight(ages_since(days[s:e], t_ref))[keep]
            vec = w @ E[idx[keep]]
            out[r] = vec / (np.linalg.norm(vec) + 1e-12)
        return out

    def _preference(self, H: sp.csr_matrix, T: sp.csr_matrix | None, t_ref: float | None) -> np.ndarray:
        return self.fold_in(H, T, t_ref) @ self.item_embeddings.T.astype(np.float64)
