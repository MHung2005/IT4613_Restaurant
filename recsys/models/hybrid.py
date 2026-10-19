"""Hybrid recommenders.

* :class:`WeightedHybrid` - weighted sum of per-user z-normalised scores. With ``cold_weights`` it is
  a **switching** hybrid: users with <= COLD_USER_MAX interactions get a different mixture (D3).
* :class:`LTRHybrid` - **feature-combination / meta-level** hybrid: every source proposes its top-N
  candidates, a LightGBM LambdaMART ranker re-ranks the union using the source scores/ranks plus
  item, user and context features. Trained on the validation period with sources fitted on train
  (no leakage); at test time the sources are refitted on train+val and the ranker is reused.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from recsys.config import COLD_USER_MAX, LIKE_THRESHOLD, SEED
from recsys.data.dataset import Split, load_restaurants
from recsys.models.base import Recommender, haversine_km, history_centroid, to_binary


def zscore_rows(S: np.ndarray) -> np.ndarray:
    S = np.asarray(S, dtype=np.float32)
    mu = S.mean(axis=1, keepdims=True)
    sd = S.std(axis=1, keepdims=True) + 1e-6
    return (S - mu) / sd


class WeightedHybrid(Recommender):
    def __init__(self, models: dict[str, Recommender], weights: dict[str, float],
                 cold_weights: dict[str, float] | None = None, name: str | None = None, prefit: bool = False):
        self.models, self.weights, self.cold_weights, self.prefit = models, weights, cold_weights, prefit
        self.name = name or ("Switching" if cold_weights else "Weighted")

    def fit(self, split: Split) -> WeightedHybrid:
        super().fit(split)
        if not self.prefit:
            for m in self.models.values():
                m.fit(split)
        return self

    def _combine(self, parts: dict[str, np.ndarray], n_hist: np.ndarray) -> np.ndarray:
        out = None
        cold = n_hist <= COLD_USER_MAX
        for name, Z in parts.items():
            w = np.full(len(n_hist), self.weights.get(name, 0.0), dtype=np.float32)
            if self.cold_weights is not None:
                w[cold] = self.cold_weights.get(name, 0.0)
            term = Z * w[:, None]
            out = term if out is None else out + term
        return out

    def _needed(self) -> list[str]:
        keys = {k for k, v in self.weights.items() if v}
        if self.cold_weights:
            keys |= {k for k, v in self.cold_weights.items() if v}
        return sorted(keys)

    def score(self, uidx: np.ndarray, ctx: dict | None = None) -> np.ndarray:
        parts = {n: zscore_rows(self.models[n].score(uidx, ctx)) for n in self._needed()}
        return self._combine(parts, self.split.user_counts()[uidx])

    def score_history(self, H: sp.csr_matrix, ctx: dict | None = None) -> np.ndarray:
        parts = {n: zscore_rows(self.models[n].score_history(H, ctx)) for n in self._needed()}
        return self._combine(parts, np.diff(H.indptr))


def tune_weights(score_cache: dict[str, np.ndarray], eval_fn, init: dict[str, float],
                 grid=(0.0, 0.25, 0.5, 1.0, 2.0), rounds: int = 2) -> tuple[dict[str, float], float]:
    """Coordinate ascent over weights; ``score_cache`` holds z-scored matrices for a user sample,
    ``eval_fn(scores) -> metric``."""
    w = dict(init)

    def run(weights):
        tot = sum(weights[n] * Z for n, Z in score_cache.items() if weights.get(n))
        return eval_fn(tot) if not isinstance(tot, int) else 0.0

    best = run(w)
    for _ in range(rounds):
        for n in score_cache:
            for g in grid:
                trial = dict(w, **{n: g})
                if not any(trial.values()):
                    continue
                v = run(trial)
                if v > best + 1e-6:
                    best, w = v, trial
    return w, best


# --------------------------------------------------------------------------- learning to rank


class LTRHybrid(Recommender):
    name = "LTR-LambdaMART"

    def __init__(self, sources: dict[str, Recommender], n_candidates: int = 100, prefit: bool = False):
        self.sources, self.n_cand, self.prefit = sources, n_candidates, prefit
        self.ranker = None

    def fit(self, split: Split) -> LTRHybrid:
        """Fit (or adopt) the candidate sources and precompute item-side features for this split."""
        super().fit(split)
        if not self.prefit:
            for m in self.sources.values():
                m.fit(split)
        rest = load_restaurants().set_index("business_id").loc[split.items]
        X = split.X
        n = np.diff(X.tocsc().indptr).astype(np.float32)
        s = np.asarray(X.sum(axis=0)).ravel()
        m = s.sum() / max(n.sum(), 1)
        self.item_feats = pd.DataFrame({
            "item_logpop": np.log1p(n),
            "item_bayes": (20 * m + s) / (20 + n),
            "item_like_rate": (np.asarray((X >= LIKE_THRESHOLD).sum(axis=0)).ravel() + 1) / (n + 2),
            "item_price": rest.price.to_numpy(dtype=float),
            "item_ncat": rest.categories.apply(len).to_numpy(dtype=float),
        })
        return self

    def _features(self, H: sp.csr_matrix, ctx: dict | None, uidx: np.ndarray | None):
        """Candidate union + feature frame for a batch. Returns (rows, items, features)."""
        b = H.shape[0]
        raw = {}
        for name, m in self.sources.items():
            raw[name] = np.asarray(m.score(uidx, ctx) if uidx is not None else m.score_history(H, ctx),
                                   dtype=np.float32)
        hist_rows = np.repeat(np.arange(b), np.diff(H.indptr))
        cand = np.zeros((b, self.split.n_items), dtype=bool)
        ranks = {}
        for name, S in raw.items():
            S = S.copy()
            S[hist_rows, H.indices] = -np.inf
            order = np.argsort(-S, axis=1)
            rk = np.empty_like(order)
            rk[np.arange(b)[:, None], order] = np.arange(self.split.n_items)[None, :]
            ranks[name] = rk
            cand[np.arange(b)[:, None], order[:, : self.n_cand]] = True
        cand[hist_rows, H.indices] = False
        rows, items = np.nonzero(cand)
        f = {}
        for name, S in raw.items():
            Z = zscore_rows(np.where(np.isfinite(S), S, 0))
            f[f"{name}_z"] = Z[rows, items]
            f[f"{name}_rank"] = np.minimum(ranks[name][rows, items], 1000).astype(np.float32)
        it = self.item_feats.iloc[items].reset_index(drop=True)
        for c in it.columns:
            f[c] = it[c].to_numpy()
        n_hist = np.diff(H.indptr).astype(np.float32)
        mean_stars = np.asarray(H.sum(axis=1)).ravel() / np.maximum(n_hist, 1)
        B = to_binary(H)
        price = np.nan_to_num(self.item_feats.item_price.to_numpy(), nan=0.0)
        has_price = (~np.isnan(self.item_feats.item_price.to_numpy())).astype(np.float32)
        u_price = (B @ price) / np.maximum(B @ has_price, 1)
        if ctx and "lat" in ctx:
            lat, lon = np.asarray(ctx["lat"]), np.asarray(ctx["lon"])
        else:
            lat, lon = history_centroid(H, self.split.item_lat, self.split.item_lon)
        f["user_lognhist"] = np.log1p(n_hist)[rows]
        f["user_mean_stars"] = mean_stars[rows]
        f["dist_km"] = haversine_km(lat[rows], lon[rows], self.split.item_lat[items], self.split.item_lon[items])
        f["price_gap"] = np.abs(self.item_feats.item_price.to_numpy()[items] - u_price[rows])
        return rows, items, pd.DataFrame(f)

    def train_ranker(self, users: np.ndarray, gt: sp.csr_matrix, ctx_lat: np.ndarray, ctx_lon: np.ndarray,
                     batch: int = 1024, max_users: int = 8000) -> dict:
        """Fit LambdaMART on (users, gt) of the current split (sources must be fitted on an earlier period)."""
        import lightgbm as lgb

        rng = np.random.default_rng(SEED)
        sel = np.arange(len(users)) if len(users) <= max_users else np.sort(rng.choice(len(users), max_users,
                                                                                         replace=False))
        frames, labels, groups = [], [], []
        for s in range(0, len(sel), batch):
            part = sel[s:s + batch]
            u = users[part]
            rows, items, F = self._features(self.split.X[u], {"lat": ctx_lat[part], "lon": ctx_lon[part]}, u)
            y = np.asarray(gt[part][rows, items]).ravel()
            df = F.assign(_g=part[rows], _y=y)
            keep = df.groupby("_g")._y.transform("max") > 0  # users with >= 1 positive candidate
            df = df[keep]
            frames.append(df.drop(columns=["_g", "_y"]))
            labels.append(df._y.to_numpy())
            groups.append(df.groupby("_g", sort=True).size().to_numpy())
        Xf = pd.concat(frames, ignore_index=True)
        y = np.concatenate(labels)
        g = np.concatenate(groups)
        self.feature_names = list(Xf.columns)
        self.ranker = lgb.LGBMRanker(objective="lambdarank", n_estimators=400, learning_rate=0.05, num_leaves=63,
                                     min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                     random_state=SEED, verbose=-1)
        self.ranker.fit(Xf, y, group=g)
        return {"rows": len(Xf), "users": len(g), "positives": int(y.sum())}

    def feature_importance(self) -> pd.Series:
        imp = self.ranker.booster_.feature_importance(importance_type="gain")
        return pd.Series(imp, index=self.feature_names).sort_values(ascending=False)

    def _score(self, H, ctx, uidx):
        rows, items, F = self._features(H, ctx, uidx)
        out = np.full((H.shape[0], self.split.n_items), -1e9, dtype=np.float32)
        out[rows, items] = self.ranker.predict(F[self.feature_names])
        return out

    def score(self, uidx: np.ndarray, ctx: dict | None = None) -> np.ndarray:
        return self._score(self.split.X[uidx], ctx, uidx)

    def score_history(self, H: sp.csr_matrix, ctx: dict | None = None) -> np.ndarray:
        return self._score(H, ctx, None)
