"""Spatio-Temporal HFT (ST-HFT): HFT item-topics + time-decay + personalised 2D kernel density.

Three parts in one recommender:

* **HFT** (McAuley & Leskovec, RecSys 2013). Rating model ``r_hat(u, i) = mu + b_u + b_i + U_u . V_i`` with a free
  item factor ``V_i``. The factor is *tied* to the review text of the restaurant through the topic distribution
  ``theta_i = softmax(kappa * V_i)`` (used only in the text likelihood): every word token ``w`` of the item document
  gets a topic ``z ~ theta_i * phi_z`` with ``phi_k = softmax(Psi_k)``, and ``-lambda_text * sum log(theta_{i,z}
  phi_{z,w})`` is added to the rating loss. ``V_i`` is therefore learned from the stars and from the review/tip
  text together, and every topic has top words (explanations).
* **Time-decay**. ``w_time = exp(-ln2/H * dt)``; training confidence ``c = 1 + alpha |r - pivot| w_time``.
* **Personalised 2D KDE** of the restaurants a user liked (km plane around the city centre); the final score is
  ``(1 - beta) z(r_hat) + beta z(log p_KDE)``.

Training alternates (stochastic EM): sample topic assignments ``z`` for the tokens (vectorised), then optimise
``U, V, b_u, b_i, kappa`` with L-BFGS-B for fixed ``z`` (``log kappa`` is bounded so it cannot collapse to 0, which
would make every ``theta_i`` uniform). ``Psi`` has the closed-form maximum-likelihood solution for fixed ``z``
(smoothed log topic-word frequencies). The first assignment comes from an LDA fit on the same word counts, not from
uniform random topics, which would be a fixed point of the sampler.

A new user (web guest) is folded in without retraining: ``V`` and ``b_i`` stay fixed and ``(u_x, b_u)`` is the
closed-form weighted ridge solution (:meth:`SpatioTemporalHFT.fold_in`).
"""

from __future__ import annotations

import copy
import time
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize

from recsys.config import CITY_CENTER, LIKE_THRESHOLD, SEED, ST_HFT
from recsys.data.dataset import Split, load_item_context
from recsys.models.base import EARTH_KM, Recommender

EPOCH = pd.Timestamp("1970-01-01")
KAPPA_RANGE = (0.1, 100.0)  # bounds of kappa in L-BFGS-B: keeps theta from collapsing to uniform
KAPPA_INIT = 10.0  # starting kappa; V0 = log(theta0) / KAPPA_INIT keeps |V| at the scale the optimiser works in
assert KAPPA_RANGE[0] < KAPPA_INIT < KAPPA_RANGE[1]


def day_of(ts) -> float:
    """Days since 1970-01-01 of a timestamp (used as the reference time ``t_ref`` of the time-decay)."""
    return (pd.Timestamp(ts) - EPOCH).total_seconds() / 86400.0


def decay_weight(age_days, half_life_days: float) -> np.ndarray:
    """Time-decay ``exp(-ln2/H * dt)`` (dt in days, clipped at 0): 1 today, 0.5 after one half-life."""
    return np.exp(-np.log(2.0) / half_life_days * np.maximum(np.asarray(age_days, dtype=np.float64), 0.0))


def row_days(H: sp.csr_matrix, T: sp.csr_matrix | None) -> np.ndarray:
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


def ages_since(days: np.ndarray, t_ref: float | None = None) -> np.ndarray:
    """Age in days relative to ``t_ref`` (days since 1970); unknown review times -> age 0.

    ``t_ref=None`` falls back to the newest review of the row. Callers that know the right reference pass it:
    training and offline scoring use the split's ``fit_end``; serving uses ``fit_end`` for accounts with a Yelp
    history, so that reviews given on the website today do not make the Yelp history look years old."""
    if t_ref is None:
        t_ref = np.nanmax(days) if np.isfinite(days).any() else 0.0
    return np.nan_to_num(t_ref - days, nan=0.0)


KDE_EPS = 1e-8  # log-density floor: log(p_KDE + KDE_EPS)


def kde_density(xy: np.ndarray, bandwidth_km: float, H: sp.csr_matrix, T: sp.csr_matrix | None,
                time_weight, t_ref: float | None = None, max_points: int = 200):
    """Personalised 2D Gaussian KDE of the liked restaurants of every row of ``H`` at every item.

    Returns ``(density (rows x n_items), has_geo (rows,))``. Liked = ``LIKE_THRESHOLD`` stars or more (every
    rated restaurant when there is none); a point weighs ``max(stars - 2.5, 0.2) * time_weight(age)``.
    ``xy`` is the (n_items, 2) km plane from :func:`to_km_plane`."""
    H = H.tocsr()
    out = np.zeros((H.shape[0], len(xy)), dtype=np.float32)
    has_geo = np.zeros(H.shape[0], dtype=bool)
    days = row_days(H, T)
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
        ok = np.isfinite(xy[idx]).all(1)
        if not ok.any():
            continue
        idx, stars, d = idx[ok], stars[ok], d[ok]
        w = np.maximum(stars - 2.5, 0.2) * time_weight(ages_since(d, t_ref))
        if len(idx) > max_points:
            keep = np.argsort(-w, kind="stable")[:max_points]
            idx, w = idx[keep], w[keep]
        P = xy[idx].astype(np.float32)
        d2 = ((xy[None, :, :] - P[:, None, :]) ** 2).sum(-1)
        out[r] = (w[:, None].astype(np.float32) * np.exp(-d2 / (2 * bandwidth_km**2))).sum(0) / w.sum()
        has_geo[r] = True
    return out, has_geo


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


def unpack_hft(w: np.ndarray, nu: int, ni: int, K: int):
    """Split the L-BFGS vector into ``U (nu, K), V (ni, K), b_u, b_i, log kappa``."""
    sizes = [nu * K, ni * K, nu, ni, 1]
    parts, o = [], 0
    for size in sizes:
        parts.append(w[o:o + size])
        o += size
    return parts[0].reshape(nu, K), parts[1].reshape(ni, K), parts[2], parts[3], float(parts[4][0])


def hft_loss_grad(w: np.ndarray, d: SimpleNamespace):
    """Loss and gradient of HFT for fixed topic assignments (``d`` holds the data, see ``SpatioTemporalHFT.fit``).

    ``loss = sum c (mu + b_u + b_i + U.V - r)^2 + reg (|U|^2 + |V|^2 + |b_u|^2 + |b_i|^2)
             - lambda_text sum_ik N_ik log theta_ik`` with ``theta_i = softmax(kappa V_i)``. ``V`` gets its gradient
    from the ratings, the L2 term and the text; ``log kappa`` only from the text."""
    U, V, bu, bi, lk = unpack_hft(w, d.nu, d.ni, d.K)
    kappa = np.exp(lk)
    e = d.mu + bu[d.rows] + bi[d.cols] + np.einsum("nk,nk->n", U[d.rows], V[d.cols]) - d.r
    loss = (d.c * e * e).sum() + d.reg * ((U * U).sum() + (V * V).sum() + (bu * bu).sum() + (bi * bi).sum())
    E = sp.csr_matrix((2 * d.c * e, d.indices, d.indptr), shape=(d.nu, d.ni))
    gU = E @ V + 2 * d.reg * U
    gV = E.T @ U + 2 * d.reg * V
    gbu = np.asarray(E.sum(1)).ravel() + 2 * d.reg * bu
    gbi = np.asarray(E.sum(0)).ravel() + 2 * d.reg * bi
    S = kappa * V
    S = S - S.max(1, keepdims=True)
    P = np.exp(S)
    Z = P.sum(1, keepdims=True)
    theta, logtheta = P / Z, S - np.log(Z)
    loss -= d.lam * (d.N * logtheta).sum()
    g_s = -d.lam * (d.N - d.n_i[:, None] * theta)  # d loss / d (kappa V) from the text
    gV = gV + kappa * g_s
    g_lk = kappa * (g_s * V).sum()
    return loss, np.concatenate([gU.ravel(), gV.ravel(), gbu, gbi, [g_lk]])


class SpatioTemporalHFT(Recommender):
    name = "ST-HFT"

    def __init__(self, K: int = ST_HFT["K"], half_life_days: float = ST_HFT["half_life_days"],
                 lambda_text: float = ST_HFT["lambda_text"], kde_bandwidth_km: float = ST_HFT["kde_bandwidth_km"],
                 beta_geo: float = ST_HFT["beta_geo"], alpha: float = 15.0, pivot: float = 3.0, reg: float = 5.0,
                 vocab_size: int = 8000, min_df: int = 5, max_df: float = 0.8, max_tokens: int = 300,
                 n_rounds: int = 4, lbfgs_iter: int = 150, use_time: bool = True, use_geo: bool = True,
                 seed: int = SEED, docs=None, verbose: bool = False):
        self.K, self.half_life_days, self.lambda_text = K, half_life_days, lambda_text
        self.h, self.beta_geo, self.alpha, self.pivot, self.reg = kde_bandwidth_km, beta_geo, alpha, pivot, reg
        self.vocab_size, self.min_df, self.max_df, self.max_tokens = vocab_size, min_df, max_df, max_tokens
        self.n_rounds, self.lbfgs_iter = n_rounds, lbfgs_iter
        self.use_time, self.use_geo, self.seed, self.verbose = use_time, use_geo, seed, verbose
        self.docs = docs  # one text per CF item (split.items order); default: item_context review + tip text
        self._theta: np.ndarray | None = None
        self.fit_log: list[dict] = []  # per-round convergence diagnostics of the last fit
        self.lda_seconds: float | None = None  # time of the LDA initialisation of the last fit

    # ------------------------------------------------------------------ time and space helpers
    def time_weight(self, age_days: np.ndarray) -> np.ndarray:
        if not self.use_time:
            return np.ones_like(np.asarray(age_days, dtype=np.float64))
        return decay_weight(age_days, self.half_life_days)

    def confidence(self, stars: np.ndarray, w_time: np.ndarray) -> np.ndarray:
        return 1.0 + self.alpha * np.abs(stars - self.pivot) * w_time

    _row_days = staticmethod(row_days)
    _ages = staticmethod(ages_since)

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

    def _lda_init(self, tok_i: np.ndarray, tok_w: np.ndarray, ni: int, W: int):
        """LDA on the very tokens the sampler uses: (theta0 (n_items, K), phi0 (K, W)) to start the topic sampler
        away from uniform."""
        from sklearn.decomposition import LatentDirichletAllocation

        C = sp.csr_matrix((np.ones(len(tok_i), np.float32), (tok_i, tok_w)), shape=(ni, W))
        C.sum_duplicates()
        lda = LatentDirichletAllocation(n_components=self.K, random_state=self.seed)
        theta0 = lda.fit_transform(C)
        phi0 = lda.components_ / lda.components_.sum(1, keepdims=True)
        return theta0, phi0

    def fit(self, split: Split) -> SpatioTemporalHFT:
        super().fit(split)
        t0 = time.time()
        rng = np.random.default_rng(self.seed)
        X = split.X.tocsr()
        nu, ni = X.shape
        K = self.K
        rows = np.repeat(np.arange(nu), np.diff(X.indptr))
        r = X.data.astype(np.float64)
        days = self._row_days(X, split.T)
        c = self.confidence(r, self.time_weight(np.nan_to_num(day_of(split.fit_end) - days, nan=0.0)))
        self.mu = float(r.mean())
        self.xy = to_km_plane(split.item_lat, split.item_lon).astype(np.float32)

        tok_i, tok_w = self._document_tokens(split.items, rng)
        W = len(self.vocab)
        d = SimpleNamespace(nu=nu, ni=ni, K=K, rows=rows, cols=X.indices, r=r, c=c, indices=X.indices,
                            indptr=X.indptr, mu=self.mu, reg=self.reg, lam=self.lambda_text)

        # initial topics from LDA: theta0 = doc-topic, phi0 = topic-word; V0 = centred log(theta0) / kappa0 so that
        # softmax(kappa0 * V0) = softmax(log theta0) = theta0 (softmax is shift invariant) with a small |V0|
        t_lda = time.time()
        theta, phi = self._lda_init(tok_i, tok_w, ni, W)
        self.lda_seconds = time.time() - t_lda
        L = np.log(theta + 1e-3)
        L -= L.mean(1, keepdims=True)
        V0 = L / KAPPA_INIT
        w0 = np.concatenate([rng.normal(0, 0.01, nu * K), V0.ravel(), np.zeros(nu), np.zeros(ni),
                             [np.log(KAPPA_INIT)]])
        bounds = [(None, None)] * (len(w0) - 1) + [(np.log(KAPPA_RANGE[0]), np.log(KAPPA_RANGE[1]))]
        self.fit_log = []

        for rnd in range(self.n_rounds):
            z = self._sample_topics(theta, phi, tok_i, tok_w, rng)  # round 0 samples from the LDA theta0 * phi0
            d.N = np.bincount(tok_i.astype(np.int64) * K + z, minlength=ni * K).reshape(ni, K).astype(np.float64)
            d.n_i = d.N.sum(1)
            M = np.bincount(z.astype(np.int64) * W + tok_w, minlength=K * W).reshape(K, W).astype(np.float64)
            Psi = np.log((M + 0.01) / (M.sum(1, keepdims=True) + 0.01 * W))  # closed-form optimum for fixed z

            res = minimize(hft_loss_grad, w0, args=(d,), jac=True, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": self.lbfgs_iter})
            w0 = res.x
            U, V, bu, bi, lk = unpack_hft(res.x, nu, ni, K)
            self.kappa = float(np.exp(lk))
            theta = softmax(self.kappa * V)
            phi = softmax(Psi)
            info = {"round": rnd + 1, "nit": int(res.nit), "nfev": int(res.nfev),
                    "message": str(res.message), "loss": float(res.fun),
                    "grad_norm": float(np.linalg.norm(res.jac)), "kappa": self.kappa,
                    "mean_max_theta": float(theta.max(1).mean()), "seconds": time.time() - t0}
            if rnd == 0:
                info["lda_seconds"] = self.lda_seconds
            self.fit_log.append(info)
            if self.verbose:
                print(f"  ST-HFT round {rnd + 1}/{self.n_rounds}: nit={info['nit']} nfev={info['nfev']} "
                      f"({info['message']}) "
                      f"|grad|={info['grad_norm']:.3g} kappa={self.kappa:.3g} "
                      f"mean max theta={info['mean_max_theta']:.3f} loss={info['loss']:.4g} "
                      f"[{info['seconds']:.0f}s]", flush=True)
            if info["mean_max_theta"] < 1.5 / K:
                warnings.warn(f"ST-HFT round {rnd + 1}: mean max theta {info['mean_max_theta']:.3f} < 1.5/K "
                              f"({1.5 / K:.3f}); theta is almost uniform, the topic part has collapsed",
                              RuntimeWarning, stacklevel=2)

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

        Solves ``min sum c (mu + b_u + b_i + u . V_i - r)^2 + reg (|u|^2 + b_u^2)`` per user."""
        H = H.tocsr()
        V = self.V.astype(np.float64)
        K = V.shape[1]
        Ux, bu = np.zeros((H.shape[0], K)), np.zeros(H.shape[0])
        days = self._row_days(H, T)
        for r in range(H.shape[0]):
            s, e = H.indptr[r], H.indptr[r + 1]
            if e == s:
                continue
            idx, stars = H.indices[s:e], H.data[s:e].astype(np.float64)
            c = self.confidence(stars, self.time_weight(self._ages(days[s:e], t_ref)))
            F = np.hstack([V[idx], np.ones((len(idx), 1))])
            y = stars - self.mu - self.b_i[idx]
            A = F.T @ (c[:, None] * F) + self.reg * np.eye(K + 1)
            sol = np.linalg.solve(A, F.T @ (c * y))
            Ux[r], bu[r] = sol[:K], sol[K]
        return Ux, bu

    def predict_ratings(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None,
                        t_ref: float | None = None) -> np.ndarray:
        """Predicted stars (rows x n_items) from the HFT part only: ``mu + b_u + b_i + u_x . V_i``."""
        Ux, bu = self.fold_in(H, T, t_ref)
        return (self.mu + bu[:, None] + self.b_i[None, :] + Ux @ self.V.T.astype(np.float64)).astype(np.float32)

    def kde(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None, max_points: int = 200,
            t_ref: float | None = None):
        """Personalised 2D Gaussian KDE at every item: (density (rows x n_items), has_geo (rows,))."""
        return kde_density(self.xy, self.h, H, T, self.time_weight, t_ref, max_points)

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
            geo = zscore(np.log(dens + KDE_EPS), unseen)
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
