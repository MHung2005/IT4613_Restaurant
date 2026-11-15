"""Spatio-Temporal HFT (ST-HFT): HFT item-topics + time-decay + personalised 2D kernel density.

Three parts in one recommender:

* **HFT, item-topics version** (McAuley & Leskovec, RecSys 2013; note: the rating score uses ``U_u . theta_i``,
  not ``U_u . gamma_i`` with free item factors as in the original HFT). Rating model
  ``r_hat(u, i) = mu + b_u + b_i + U_u . theta_i`` where the item factor is a topic distribution
  ``theta_i = softmax(kappa * V_i)`` that is *tied* to the review text of the restaurant: every word token
  ``w`` of the item document gets a topic ``z ~ theta_i * phi_z`` with ``phi_k = softmax(Psi_k)``, and
  ``-lambda_text * sum log(theta_{i,z} phi_{z,w})`` is added to the rating loss. The item factor is therefore
  learned from the stars and from the review/tip text together, and every topic has top words (explanations).
* **Time-decay**. ``w_time = exp(-ln2/H * dt)``; training confidence ``c = 1 + alpha |r - pivot| w_time``.
* **Personalised 2D KDE** of the restaurants a user liked (km plane around the city centre); the final score is
  ``(1 - beta) z(r_hat) + beta z(log p_KDE)``.

Training alternates (stochastic EM): sample topic assignments ``z`` for the tokens (vectorised), then optimise
``U, V, b_u, b_i, kappa`` with L-BFGS for fixed ``z``. ``Psi`` has the closed-form maximum-likelihood solution for
fixed ``z`` (smoothed log topic-word frequencies), so it is not part of the numerical optimisation.

A new user (web guest) is folded in without retraining: ``V`` and ``b_i`` stay fixed and ``(u_x, b_u)`` is the
closed-form weighted ridge solution (:meth:`SpatioTemporalHFT.fold_in`).
"""

from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize

from recsys.config import CITY_CENTER, LIKE_THRESHOLD, SEED, ST_HFT
from recsys.data.dataset import Split, load_item_context
from recsys.models.base import EARTH_KM, Recommender

EPOCH = pd.Timestamp("1970-01-01")


def day_of(ts) -> float:
    """Days since 1970-01-01 of a timestamp (used as the reference time ``t_ref`` of the time-decay)."""
    return (pd.Timestamp(ts) - EPOCH).total_seconds() / 86400.0


def to_km_plane(lat, lon, center=CITY_CENTER) -> np.ndarray:
    """Local equirectangular projection around ``center``: (n, 2) array of (x, y) in km."""
    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    lat0, lon0 = np.radians(center[0]), np.radians(center[1])
    x = EARTH_KM * (np.radians(lon) - lon0) * np.cos(lat0)
    y = EARTH_KM * (np.radians(lat) - lat0)
    return np.column_stack([x, y])


def softmax(a: np.ndarray, axis: int = -1) -> np.ndarray:
    a = a - a.max(axis=axis, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=axis, keepdims=True)


def zscore(S: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Row-wise z-score of ``S`` using only the entries where ``mask`` is True."""
    cnt = np.maximum(mask.sum(1, keepdims=True), 1)
    mean = (S * mask).sum(1, keepdims=True) / cnt
    var = (((S - mean) ** 2) * mask).sum(1, keepdims=True) / cnt
    return (S - mean) / np.sqrt(var + 1e-9)


class SpatioTemporalHFT(Recommender):
    name = "ST-HFT"

    def __init__(self, K: int = ST_HFT["K"], half_life_days: float = ST_HFT["half_life_days"],
                 lambda_text: float = ST_HFT["lambda_text"], kde_bandwidth_km: float = ST_HFT["kde_bandwidth_km"],
                 beta_geo: float = ST_HFT["beta_geo"], alpha: float = 15.0, pivot: float = 3.0, reg: float = 5.0,
                 vocab_size: int = 8000, min_df: int = 5, max_df: float = 0.8, max_tokens: int = 300,
                 n_rounds: int = 4, lbfgs_iter: int = 30, use_time: bool = True, use_geo: bool = True,
                 seed: int = SEED, docs=None, verbose: bool = False):
        self.K, self.half_life_days, self.lambda_text = K, half_life_days, lambda_text
        self.h, self.beta_geo, self.alpha, self.pivot, self.reg = kde_bandwidth_km, beta_geo, alpha, pivot, reg
        self.vocab_size, self.min_df, self.max_df, self.max_tokens = vocab_size, min_df, max_df, max_tokens
        self.n_rounds, self.lbfgs_iter = n_rounds, lbfgs_iter
        self.use_time, self.use_geo, self.seed, self.verbose = use_time, use_geo, seed, verbose
        self.docs = docs  # one text per CF item (split.items order); default: item_context review + tip text
        self._theta: np.ndarray | None = None

    # ------------------------------------------------------------------ time and space helpers
    def time_weight(self, age_days: np.ndarray) -> np.ndarray:
        if not self.use_time:
            return np.ones_like(np.asarray(age_days, dtype=np.float64))
        return np.exp(-np.log(2.0) / self.half_life_days * np.maximum(age_days, 0.0))

    def confidence(self, stars: np.ndarray, w_time: np.ndarray) -> np.ndarray:
        return 1.0 + self.alpha * np.abs(stars - self.pivot) * w_time

    @staticmethod
    def _row_days(H: sp.csr_matrix, T: sp.csr_matrix | None) -> np.ndarray:
        """Review day of every stored entry of ``H`` (NaN = unknown), aligned with ``H.data``."""
        if T is None:
            return np.full(H.nnz, np.nan)
        if T.shape == H.shape and np.array_equal(T.indptr, H.indptr) and np.array_equal(T.indices, H.indices):
            return T.data.astype(np.float64)
        out = np.full(H.nnz, np.nan)
        for r in range(H.shape[0]):
            s, e = H.indptr[r], H.indptr[r + 1]
            if e > s:
                out[s:e] = np.asarray(T[r, H.indices[s:e]].todense()).ravel()
        return out

    def _ages(self, days: np.ndarray, t_ref: float | None = None) -> np.ndarray:
        """Age in days relative to ``t_ref`` (days since 1970); unknown review times -> age 0.

        ``t_ref=None`` falls back to the newest review of the row. Callers that know the right reference pass it:
        training and offline scoring use the split's ``fit_end``; serving uses ``fit_end`` for accounts with a Yelp
        history, so that reviews given on the website today do not make the Yelp history look years old."""
        if t_ref is None:
            t_ref = np.nanmax(days) if np.isfinite(days).any() else 0.0
        return np.nan_to_num(t_ref - days, nan=0.0)

    # ------------------------------------------------------------------ text
    def _document_tokens(self, items: np.ndarray, rng: np.random.Generator):
        from sklearn.feature_extraction.text import CountVectorizer

        docs = self.docs
        if docs is None:
            ctx = load_item_context().set_index("business_id").reindex(items)
            docs = (ctx.review_doc.fillna("") + " " + ctx.tip_doc.fillna("")).to_numpy()
        cv = CountVectorizer(stop_words="english", max_features=self.vocab_size, min_df=self.min_df,
                             max_df=self.max_df, dtype=np.float32)
        C = cv.fit_transform(docs).tocsr()
        self.vocab = np.asarray(cv.get_feature_names_out())
        # bound the number of tokens per restaurant (sampling cost); keeps the word proportions
        n = np.asarray(C.sum(1)).ravel()
        scale = np.minimum(1.0, self.max_tokens / np.maximum(n, 1))
        C = sp.diags(scale) @ C
        C = C.tocoo()
        cnt = np.floor(C.data + rng.random(len(C.data))).astype(np.int64)  # stochastic rounding
        keep = cnt > 0
        tok_i = np.repeat(C.row[keep], cnt[keep]).astype(np.int32)
        tok_w = np.repeat(C.col[keep], cnt[keep]).astype(np.int32)
        return tok_i, tok_w

    def _sample_topics(self, theta: np.ndarray, phi: np.ndarray, tok_i, tok_w, rng, chunk: int = 400_000):
        """z ~ Categorical(theta_i * phi_{., w}) for every token, vectorised in chunks."""
        z = np.empty(len(tok_i), dtype=np.int16)
        th, ph = theta.astype(np.float32), phi.T.astype(np.float32)
        for s in range(0, len(tok_i), chunk):
            P = th[tok_i[s:s + chunk]] * ph[tok_w[s:s + chunk]]
            cum = np.cumsum(P, axis=1)
            u = rng.random(len(P), dtype=np.float32) * cum[:, -1]
            z[s:s + chunk] = np.minimum((cum < u[:, None]).sum(1), self.K - 1)
        return z

    # ------------------------------------------------------------------ fit
    def fit(self, split: Split) -> SpatioTemporalHFT:
        super().fit(split)
        t0 = time.time()
        rng = np.random.default_rng(self.seed)
        X = split.X.tocsr()
        nu, ni = X.shape
        K, lam, reg = self.K, self.lambda_text, self.reg
        rows = np.repeat(np.arange(nu), np.diff(X.indptr))
        cols, r = X.indices, X.data.astype(np.float64)
        ref_day = day_of(split.fit_end)
        days = self._row_days(X, split.T)
        c = self.confidence(r, self.time_weight(np.nan_to_num(ref_day - days, nan=0.0)))
        self.mu = float(r.mean())
        self.xy = to_km_plane(split.item_lat, split.item_lon).astype(np.float32)

        tok_i, tok_w = self._document_tokens(split.items, rng)
        W = len(self.vocab)
        sizes = [nu * K, ni * K, nu, ni, 1]

        def unpack(w):
            parts, o = [], 0
            for s in sizes:
                parts.append(w[o:o + s])
                o += s
            return (parts[0].reshape(nu, K), parts[1].reshape(ni, K), parts[2], parts[3], float(parts[4][0]))

        w0 = np.concatenate([rng.normal(0, 0.1, nu * K), rng.normal(0, 0.1, ni * K), np.zeros(nu), np.zeros(ni),
                             [0.0]])
        theta = softmax(np.exp(0.0) * w0[nu * K:nu * K + ni * K].reshape(ni, K))
        phi = np.full((K, W), 1.0 / W)

        for rnd in range(self.n_rounds):
            # --- topic assignment step (uniform random in the first round)
            if rnd == 0:
                z = rng.integers(0, K, len(tok_i)).astype(np.int16)
            else:
                z = self._sample_topics(theta, phi, tok_i, tok_w, rng)
            N = np.bincount(tok_i.astype(np.int64) * K + z, minlength=ni * K).reshape(ni, K).astype(np.float64)
            M = np.bincount(z.astype(np.int64) * W + tok_w, minlength=K * W).reshape(K, W).astype(np.float64)
            n_i = N.sum(1)
            Psi = np.log((M + 0.01) / (M.sum(1, keepdims=True) + 0.01 * W))  # closed-form optimum for fixed z

            def objective(w, N=N, n_i=n_i):
                U, V, bu, bi, lk = unpack(w)
                kappa = np.exp(lk)
                S = kappa * V
                S = S - S.max(1, keepdims=True)
                P = np.exp(S)
                Z = P.sum(1, keepdims=True)
                th, logth = P / Z, S - np.log(Z)
                e = self.mu + bu[rows] + bi[cols] + np.einsum("nk,nk->n", U[rows], th[cols]) - r
                loss = (c * e * e).sum() + reg * ((U * U).sum() + (bu * bu).sum() + (bi * bi).sum())
                E = sp.csr_matrix((2 * c * e, X.indices, X.indptr), shape=(nu, ni))
                gU = E @ th + 2 * reg * U
                gbu = np.asarray(E.sum(1)).ravel() + 2 * reg * bu
                gbi = np.asarray(E.sum(0)).ravel() + 2 * reg * bi
                gth = E.T @ U
                g_s = th * (gth - (gth * th).sum(1, keepdims=True))
                loss -= lam * (N * logth).sum()
                g_s -= lam * (N - n_i[:, None] * th)
                grad = np.concatenate([gU.ravel(), (kappa * g_s).ravel(), gbu, gbi, [kappa * (g_s * V).sum()]])
                return loss, grad

            res = minimize(objective, w0, jac=True, method="L-BFGS-B", options={"maxiter": self.lbfgs_iter})
            w0 = res.x
            U, V, bu, bi, lk = unpack(res.x)
            self.kappa = float(np.exp(lk))
            theta = softmax(self.kappa * V)
            phi = softmax(Psi)
            if self.verbose:
                print(f"  ST-HFT round {rnd + 1}/{self.n_rounds}: loss={res.fun:.4g} [{time.time() - t0:.0f}s]",
                      flush=True)

        self.V, self.b_i, self.Psi = V.astype(np.float32), bi.astype(np.float32), Psi.astype(np.float32)
        self._theta = theta.astype(np.float32)
        top = np.argsort(-(Psi - Psi.mean(0, keepdims=True)), axis=1)[:, :10]
        self.topic_words = [list(self.vocab[t]) for t in top]
        self.docs = None  # training-only state
        return self

    def compact(self) -> SpatioTemporalHFT:
        """Drop training-only state before pickling (the vocabulary and Psi stay: they name the topics)."""
        self.docs, self.split = None, None
        return self

    # ------------------------------------------------------------------ parameters
    @property
    def theta(self) -> np.ndarray:
        """Item-topic distributions (n_items x K); every row sums to 1."""
        if self._theta is None:
            self._theta = softmax(self.kappa * self.V).astype(np.float32)
        return self._theta

    @property
    def phi(self) -> np.ndarray:
        """Topic-word distributions (K x W); every row sums to 1."""
        return softmax(self.Psi.astype(np.float64))

    def get_item_topics(self, item: int | None = None, top: int = 5):
        """Topic of an item (CF column) with its keywords, or the topic of every item as an array."""
        topics = self.theta.argmax(1)
        if item is None:
            return topics
        k = int(topics[item])
        return {"topic": k, "weight": float(self.theta[item, k]), "words": self.topic_words[k][:top]}

    # ------------------------------------------------------------------ fold-in and scoring
    def fold_in(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None, t_ref: float | None = None):
        """(u_x, b_u) of every row of ``H`` with V and b_i fixed: weighted ridge, closed form.

        Solves ``min sum c (mu + b_u + b_i + u . theta_i - r)^2 + reg (|u|^2 + b_u^2)`` per user."""
        H = H.tocsr()
        theta = self.theta.astype(np.float64)
        K = theta.shape[1]
        Ux, bu = np.zeros((H.shape[0], K)), np.zeros(H.shape[0])
        days = self._row_days(H, T)
        for r in range(H.shape[0]):
            s, e = H.indptr[r], H.indptr[r + 1]
            if e == s:
                continue
            idx, stars = H.indices[s:e], H.data[s:e].astype(np.float64)
            c = self.confidence(stars, self.time_weight(self._ages(days[s:e], t_ref)))
            F = np.hstack([theta[idx], np.ones((len(idx), 1))])
            y = stars - self.mu - self.b_i[idx]
            A = F.T @ (c[:, None] * F) + self.reg * np.eye(K + 1)
            sol = np.linalg.solve(A, F.T @ (c * y))
            Ux[r], bu[r] = sol[:K], sol[K]
        return Ux, bu

    def predict_ratings(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None,
                        t_ref: float | None = None) -> np.ndarray:
        """Predicted stars (rows x n_items) from the HFT part only."""
        Ux, bu = self.fold_in(H, T, t_ref)
        return (self.mu + bu[:, None] + self.b_i[None, :] + Ux @ self.theta.T.astype(np.float64)).astype(np.float32)

    def kde(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None, max_points: int = 200,
            t_ref: float | None = None):
        """Personalised 2D Gaussian KDE at every item: (density (rows x n_items), has_geo (rows,))."""
        H = H.tocsr()
        out = np.zeros((H.shape[0], len(self.xy)), dtype=np.float32)
        has_geo = np.zeros(H.shape[0], dtype=bool)
        days = self._row_days(H, T)
        for r in range(H.shape[0]):
            s, e = H.indptr[r], H.indptr[r + 1]
            if e == s:
                continue
            idx, stars = H.indices[s:e], H.data[s:e].astype(np.float64)
            pos = stars >= LIKE_THRESHOLD
            if not pos.any():
                pos[:] = True  # fallback: every rated restaurant
            idx, stars = idx[pos], stars[pos]
            d = days[s:e][pos]
            ok = np.isfinite(self.xy[idx]).all(1)
            if not ok.any():
                continue
            idx, stars, d = idx[ok], stars[ok], d[ok]
            w = np.maximum(stars - 2.5, 0.2) * self.time_weight(self._ages(d, t_ref))
            if len(idx) > max_points:
                keep = np.argsort(-w)[:max_points]
                idx, w = idx[keep], w[keep]
            P = self.xy[idx].astype(np.float32)
            d2 = ((self.xy[None, :, :] - P[:, None, :]) ** 2).sum(-1)
            out[r] = (w[:, None].astype(np.float32) * np.exp(-d2 / (2 * self.h**2))).sum(0) / w.sum()
            has_geo[r] = True
        return out, has_geo

    def score_parts(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None, t_ref: float | None = None):
        """(final score, predicted stars, KDE density, beta used per row); unseen items define the z-scores."""
        H = H.tocsr()
        stars = self.predict_ratings(H, T, t_ref)
        unseen = np.ones(stars.shape, dtype=bool)
        unseen[np.repeat(np.arange(H.shape[0]), np.diff(H.indptr)), H.indices] = False
        beta = np.zeros(H.shape[0], dtype=np.float32)
        dens = np.zeros_like(stars)
        if self.use_geo and self.beta_geo > 0:
            dens, has_geo = self.kde(H, T, t_ref=t_ref)
            beta = np.where(has_geo, self.beta_geo, 0.0).astype(np.float32)
        score = zscore(stars, unseen)
        if beta.any():
            geo = zscore(np.log(dens + 1e-8), unseen)
            score = (1 - beta[:, None]) * score + beta[:, None] * geo
        return score.astype(np.float32), stars, dens, beta

    def score_history(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None,
                      t_ref: float | None = None) -> np.ndarray:
        return self.score_parts(H, T, t_ref)[0]

    def score(self, uidx: np.ndarray) -> np.ndarray:
        T = self.split.T[uidx] if self.split.T is not None else None
        return self.score_history(self.split.X[uidx], T, day_of(self.split.fit_end))  # same t_ref as in fit()

    def predict_for_user(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None, k: int = 20,
                         t_ref: float | None = None):
        """Top-``k`` unseen items (CF columns) and their scores for the single history row ``H``."""
        s = self.score_history(H, T, t_ref)[0].astype(np.float64)
        s[H.indices] = -np.inf
        top = np.argsort(-s)[:k]
        return top, s[top]

    def variant(self, **changes) -> SpatioTemporalHFT:
        """Shallow copy sharing the fitted arrays with some scoring options changed (e.g. ``beta_geo``)."""
        m = copy.copy(self)
        for k, v in changes.items():
            setattr(m, k, v)
        return m
