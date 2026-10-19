"""Full-ranking offline evaluation (no negative sampling).

Eval users = users known in the fit period with >= 1 *relevant* target interaction
(stars >= LIKE_THRESHOLD) on a universe item they had not reviewed in the fit period.
Every model ranks all universe items; items already in the user's history are excluded.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from recsys.config import COLD_USER_MAX, LIKE_THRESHOLD, SEED
from recsys.data.dataset import Split
from recsys.eval import metrics as M
from recsys.models.base import Recommender, history_centroid


def user_group(n_hist: np.ndarray) -> np.ndarray:
    return np.where(n_hist <= COLD_USER_MAX, "cold", "warm")


class Evaluator:
    def __init__(self, split: Split, ks: tuple[int, ...] = (10, 20), max_users: int | None = None,
                 item_vecs: np.ndarray | None = None, relevant_only: bool = True, batch_size: int = 1024):
        self.split, self.ks, self.batch_size = split, ks, batch_size
        t = split.target
        t = t[(t.uidx >= 0) & (t.iidx >= 0)]
        if relevant_only:
            t = t[t.stars >= LIKE_THRESHOLD]
        seen = np.asarray(split.X[t.uidx.to_numpy(), t.iidx.to_numpy()]).ravel()
        t = t[seen == 0]
        users = np.sort(t.uidx.unique())
        if max_users and len(users) > max_users:
            users = np.sort(np.random.default_rng(SEED).choice(users, max_users, replace=False))
            t = t[t.uidx.isin(users)]
        self.users = users
        pos = pd.Index(users).get_indexer(t.uidx)
        self.gt = sp.csr_matrix((np.ones(len(t), np.float32), (pos, t.iidx.to_numpy())),
                                shape=(len(users), split.n_items))
        self.n_relevant = np.diff(self.gt.indptr)
        self.n_hist = split.user_counts()[users]
        self.group = user_group(self.n_hist)
        lat, lon = history_centroid(split.X[users], split.item_lat, split.item_lon)
        self.lat, self.lon = lat, lon
        self.item_pop = split.item_popularity()
        self.item_vecs = item_vecs

    def summary(self) -> dict:
        return {"users": len(self.users), "cold_users": int((self.group == "cold").sum()),
                "relevant_pairs": int(self.gt.nnz), "items": self.split.n_items}

    def rank(self, model: Recommender, kmax: int) -> np.ndarray:
        out = np.empty((len(self.users), kmax), dtype=np.int64)
        for s in range(0, len(self.users), self.batch_size):
            u = self.users[s:s + self.batch_size]
            ctx = {"lat": self.lat[s:s + self.batch_size], "lon": self.lon[s:s + self.batch_size]}
            scores = np.array(model.score(u, ctx), dtype=np.float32, copy=True)
            hist = self.split.X[u]
            rows = np.repeat(np.arange(len(u)), np.diff(hist.indptr))
            scores[rows, hist.indices] = -np.inf
            out[s:s + len(u)] = M.topk_from_scores(scores, kmax)
        return out

    def evaluate(self, model: Recommender, name: str | None = None) -> tuple[dict, pd.DataFrame]:
        """Returns (summary row, per-user metrics frame)."""
        t0 = time.time()
        kmax = max(self.ks)
        topk = self.rank(model, kmax)
        elapsed = time.time() - t0
        return self.metrics_from_topk(topk, name or model.name, elapsed)

    def metrics_from_topk(self, topk: np.ndarray, name: str, elapsed: float = 0.0) -> tuple[dict, pd.DataFrame]:
        rel = [self.gt.indices[self.gt.indptr[i]:self.gt.indptr[i + 1]] for i in range(len(self.users))]
        hits = M.hits_matrix(topk, rel)
        per_user = {"uidx": self.users, "group": self.group}
        for k in self.ks:
            per_user.update(M.ranking_metrics(hits, self.n_relevant, k))
        top10 = topk[:, :10]
        per_user["novelty@10"] = M.novelty(top10, self.item_pop, self.split.n_users)
        per_user["arp@10"] = M.avg_popularity(top10, self.item_pop)
        if self.item_vecs is not None:
            per_user["ild@10"] = M.intra_list_diversity(top10, self.item_vecs)
        df = pd.DataFrame(per_user)
        row = {"model": name}
        for col in df.columns[2:]:
            row[col] = df[col].mean()
        for g in ("cold", "warm"):
            row[f"ndcg@10_{g}"] = df.loc[df.group == g, "ndcg@10"].mean()
            row[f"recall@20_{g}"] = df.loc[df.group == g, "recall@20"].mean()
        row["coverage@10"] = len(np.unique(top10)) / self.split.n_items
        row["seconds"] = elapsed
        self.last_topk = topk
        return row, df
