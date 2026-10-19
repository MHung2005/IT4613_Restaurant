"""Session-based recommendation (D6).

Offline sessions = a user's reviews split where two consecutive reviews are more than
``SESSION_GAP_DAYS`` apart. Because ~25% of consecutive reviews are written minutes apart
(batch writing), the order *inside* a session is unreliable; SKNN therefore treats a session as a set.

* :class:`SessionPop`  most frequent items in recent training sessions (baseline)
* :class:`Markov`      first-order transition counts last item -> next item
* :class:`SKNN`        session-based kNN (Jannach & Ludewig, 2017): cosine between the current
                       session and past sessions, top-k neighbours vote for their items
* :class:`VSKNN`       SKNN where later items of the current session weigh more (linear decay)
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
import scipy.sparse as sp

from recsys.config import SESSION_GAP_DAYS


def build_sessions(df: pd.DataFrame, gap_days: float = SESSION_GAP_DAYS, min_len: int = 2) -> list[np.ndarray]:
    """``df`` has columns uidx-or-user_id, iidx (>=0), date. Returns item-index arrays in time order."""
    key = "user_id" if "user_id" in df.columns else "uidx"
    d = df[df.iidx >= 0].sort_values([key, "date"])
    gap = d.groupby(key).date.diff().dt.total_seconds().fillna(np.inf) / 86400 > gap_days
    sid = gap.cumsum().to_numpy()
    items = d.iidx.to_numpy()
    out, start = [], 0
    bounds = np.flatnonzero(np.diff(sid)) + 1
    for end in list(bounds) + [len(items)]:
        s = items[start:end]
        _, first = np.unique(s, return_index=True)
        s = s[np.sort(first)]  # drop repeats, keep first occurrence
        if len(s) >= min_len:
            out.append(s)
        start = end
    return out


class SessionModel:
    name = "session"

    def fit(self, sessions: list[np.ndarray], n_items: int) -> SessionModel:
        self.n_items = n_items
        return self

    def score_sessions(self, prefixes: list[np.ndarray]) -> np.ndarray:
        raise NotImplementedError


class SessionPop(SessionModel):
    name = "S-Pop"

    def fit(self, sessions, n_items):
        super().fit(sessions, n_items)
        self.pop = np.bincount(np.concatenate(sessions), minlength=n_items).astype(np.float32)
        return self

    def score_sessions(self, prefixes):
        return np.tile(self.pop, (len(prefixes), 1))


class Markov(SessionModel):
    name = "Markov-1"

    def fit(self, sessions, n_items):
        super().fit(sessions, n_items)
        rows, cols = [], []
        for s in sessions:
            rows.extend(s[:-1])
            cols.extend(s[1:])
        T = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n_items, n_items))
        self.T = T
        self.pop = np.bincount(np.concatenate(sessions), minlength=n_items).astype(np.float32)
        return self

    def score_sessions(self, prefixes):
        last = np.array([p[-1] for p in prefixes])
        out = self.T[last].toarray()
        return out + 1e-6 * self.pop[None, :] / max(self.pop.max(), 1)  # popularity tie-break


class SKNN(SessionModel):
    name = "SKNN"

    def __init__(self, k: int = 100, sample: int = 2000, decay: bool = False):
        self.k, self.sample, self.decay = k, sample, decay
        if decay:
            self.name = "V-SKNN"

    def fit(self, sessions, n_items):
        super().fit(sessions, n_items)
        self.sessions = sessions
        self.len = np.array([len(s) for s in sessions], dtype=np.float32)
        index: dict[int, list[int]] = defaultdict(list)
        for sid, s in enumerate(sessions):
            for i in s:
                index[int(i)].append(sid)
        self.index = {i: np.array(v) for i, v in index.items()}  # session ids are in time order
        self.pop = np.bincount(np.concatenate(sessions), minlength=n_items).astype(np.float32)
        return self

    def score_session(self, prefix: np.ndarray) -> np.ndarray:
        out = np.zeros(self.n_items, dtype=np.float32)
        if self.decay:
            w = {int(i): (pos + 1) / len(prefix) for pos, i in enumerate(prefix)}
        else:
            w = {int(i): 1.0 for i in prefix}
        cand: dict[int, float] = defaultdict(float)
        for i, wi in w.items():
            sids = self.index.get(i)
            if sids is None:
                continue
            for sid in sids[-self.sample:]:  # most recent sessions containing the item
                cand[int(sid)] += wi
        if not cand:
            return out + 1e-6 * self.pop / max(self.pop.max(), 1)
        sids = np.fromiter(cand.keys(), dtype=np.int64)
        overlap = np.fromiter(cand.values(), dtype=np.float32)
        sim = overlap / np.sqrt(len(prefix) * self.len[sids])
        if len(sids) > self.k:
            top = np.argpartition(-sim, self.k - 1)[: self.k]
            sids, sim = sids[top], sim[top]
        for sid, s in zip(sids, sim, strict=True):
            out[self.sessions[sid]] += s
        return out + 1e-6 * self.pop / max(self.pop.max(), 1)

    def score_sessions(self, prefixes):
        return np.vstack([self.score_session(p) for p in prefixes])


def evaluate_sessions(model: SessionModel, test_sessions: list[np.ndarray], k: int = 20,
                      max_events: int | None = 30000, seed: int = 42) -> dict:
    """Next-item prediction inside sessions: for every prefix s[:t] predict s[t]. HR@k and MRR@k."""
    events = [(si, t) for si, s in enumerate(test_sessions) for t in range(1, len(s))]
    if max_events and len(events) > max_events:
        rng = np.random.default_rng(seed)
        events = [events[i] for i in rng.choice(len(events), max_events, replace=False)]
    hr, mrr = [], []
    for start in range(0, len(events), 512):
        batch = events[start:start + 512]
        prefixes = [test_sessions[si][:t] for si, t in batch]
        targets = np.array([test_sessions[si][t] for si, t in batch])
        scores = model.score_sessions(prefixes).astype(np.float32)
        for r, p in enumerate(prefixes):
            scores[r, p] = -np.inf
        tgt = scores[np.arange(len(batch)), targets][:, None]
        rank = (scores > tgt).sum(axis=1) + 1
        hr.extend(rank <= k)
        mrr.extend(np.where(rank <= k, 1.0 / rank, 0.0))
    return {"model": model.name, f"hr@{k}": float(np.mean(hr)), f"mrr@{k}": float(np.mean(mrr)),
            "events": len(events)}
