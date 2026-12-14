"""Training histories and negative sampling for MVNR and ST-MVNR (numpy only, no torch).

**History rule (implementation decision, shared by both models).** A training example is one observed fit-period
interaction ``(u, c, s, t_c)``. Its history is made of the *other* interactions of ``u`` with ``T_m < t_c``
(strictly earlier). Interactions with the **same timestamp are never eligible**, so the target itself and
same-timestamp reviews are excluded; this is stricter than ``H_u \\ {c}`` and matches serving, where every history item
precedes the prediction time. If more than ``max_len`` items are eligible, the ``max_len`` most recent are kept,
ordering by ``(T, item index)`` ascending and keeping the tail: the item index only breaks ties among equal ``T``
(a higher index counts as "more recent"). A history is returned oldest first. An example with no eligible item has
an empty history (``u = 0`` in the models), the rate of which :meth:`HistoryIndex.stats` reports.

*Limitation:* ``Split.T`` is float32 days (resolution about 2.8 minutes), so reviews that are different in the raw data
but equal at float32 resolution are treated as ties and excluded from each other's history. Ties are decided on ``T``
as stored; ``dataset.py`` is not changed.

**Negatives (implementation decision).** ``K`` distinct items drawn uniformly from the CF universe minus *every*
item the user interacted with in the fit period (any star), so a later interaction can never become a negative.
The sampler uses the fit-period matrix only to *exclude* items; it feeds nothing to the encoders. Construction fails
fast when some user has fewer than ``K`` eligible items.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

import recsys  # noqa: F401  (before numpy-heavy imports in entry points: BLAS thread settings)
from recsys.config import SEED


@dataclass(frozen=True)
class PaddedHistory:
    """Histories as fixed-size arrays, oldest first, padded at the end (pad value 0: read it through ``mask``)."""

    item: np.ndarray  # (B, L) int64 CF column of each history item
    star: np.ndarray  # (B, L) float32
    t: np.ndarray  # (B, L) float32 review day (days since 1970-01-01)
    mask: np.ndarray  # (B, L) bool, True where the slot holds a real history item

    @property
    def length(self) -> np.ndarray:
        return self.mask.sum(axis=1)


def _pad(item: np.ndarray, star: np.ndarray, t: np.ndarray, lo: np.ndarray, hi: np.ndarray,
         max_len: int) -> PaddedHistory:
    """Gather the slices ``[lo, hi)`` of three parallel arrays into ``(B, max_len)`` arrays."""
    n = hi - lo
    slot = np.arange(max_len)
    mask = slot[None, :] < n[:, None]
    if len(item) == 0:
        return PaddedHistory(np.zeros(mask.shape, np.int64), np.zeros(mask.shape, np.float32),
                             np.zeros(mask.shape, np.float32), mask)
    pos = np.minimum(lo[:, None] + slot[None, :], len(item) - 1)
    return PaddedHistory(np.where(mask, item[pos], 0), np.where(mask, star[pos], 0).astype(np.float32),
                         np.where(mask, t[pos], 0).astype(np.float32), mask)


class HistoryIndex:
    """All observed fit-period interactions as training examples, each with its strictly-earlier history.

    Examples are stored sorted by ``(user, T, item)``; ``user[e]``, ``item[e]``, ``star[e]`` and ``t[e]`` describe
    example ``e``, and its history is the slice ``[lo[e], hi[e])`` of those same arrays.
    """

    def __init__(self, X: sp.csr_matrix, T: sp.csr_matrix | None, max_len: int):
        if max_len < 1:
            raise ValueError("max_len must be >= 1")
        if T is None:
            raise ValueError("review times T are required to build time-ordered histories")
        X = sp.csr_matrix(X)
        T = sp.csr_matrix(T)
        if X.shape != T.shape or not np.array_equal(X.indptr, T.indptr) or not np.array_equal(X.indices, T.indices):
            raise ValueError("X and T must have the same shape and sparsity pattern")
        if not np.isfinite(T.data).all():
            raise ValueError("review times T must be finite")
        self.max_len, self.n_users, self.n_items = max_len, X.shape[0], X.shape[1]
        rows = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
        order = np.lexsort((X.indices, T.data, rows))  # last key is the primary one: user, then T, then item
        self.user = rows[order]
        self.item = X.indices[order].astype(np.int64)
        self.star = X.data[order].astype(np.float32)
        self.t = T.data[order].astype(np.float32)
        e = len(self.user)
        new = np.ones(e, dtype=bool)  # first entry of each (user, T) group
        if e:
            new[1:] = (self.user[1:] != self.user[:-1]) | (self.t[1:] != self.t[:-1])
        first = np.maximum.accumulate(np.where(new, np.arange(e), 0))
        start = X.indptr[self.user] if e else np.zeros(0, np.int64)  # first entry of the example's own user
        self.hi = first.astype(np.int64)  # entries before ``hi`` of the same user have T strictly smaller
        self.lo = np.maximum(start, self.hi - max_len).astype(np.int64)
        self._eligible = self.hi - start  # eligible items before truncation to max_len
        self._group = np.diff(np.append(np.flatnonzero(new), e))[np.cumsum(new) - 1] if e else np.zeros(0, np.int64)

    @property
    def n_examples(self) -> int:
        return len(self.user)

    def batch(self, example_ids: np.ndarray) -> PaddedHistory:
        ids = np.asarray(example_ids, dtype=np.int64)
        return _pad(self.item, self.star, self.t, self.lo[ids], self.hi[ids], self.max_len)

    def stats(self) -> dict:
        """Diagnostics to log at the start of training (the empty-history rate in particular)."""
        n = max(self.n_examples, 1)
        return {"examples": self.n_examples, "max_len": self.max_len,
                "empty_rate": float((self._eligible == 0).sum() / n),
                "truncated_rate": float((self._eligible > self.max_len).sum() / n),
                "tied_rate": float((self._group > 1).sum() / n),  # examples sharing their timestamp with another one
                "mean_history_len": float((self.hi - self.lo).sum() / n)}


def latest_history(H: sp.csr_matrix, T: sp.csr_matrix | None, max_len: int) -> PaddedHistory:
    """Histories for evaluation and serving: every row of ``H`` is already strictly before the prediction time.

    Keeps the ``max_len`` most recent items of each row by ``(T, item index)`` (the training rule) and returns them
    oldest first. Without ``T`` (an undated history) all items count as simultaneous, so the choice and the order
    follow the item index.
    """
    if max_len < 1:
        raise ValueError("max_len must be >= 1")
    H = sp.csr_matrix(H)
    if T is None:
        tdata = np.zeros(H.nnz, dtype=np.float32)
    else:
        T = sp.csr_matrix(T)
        if H.shape != T.shape or not np.array_equal(H.indptr, T.indptr) or not np.array_equal(H.indices, T.indices):
            raise ValueError("H and T must have the same shape and sparsity pattern")
        tdata = T.data.astype(np.float32)
    rows = np.repeat(np.arange(H.shape[0]), np.diff(H.indptr))
    order = np.lexsort((H.indices, tdata, rows))  # rows keep their segment ``[indptr[r], indptr[r + 1])``
    hi = H.indptr[1:].astype(np.int64)
    lo = np.maximum(H.indptr[:-1], hi - max_len).astype(np.int64)
    return _pad(H.indices[order].astype(np.int64), H.data[order].astype(np.float32), tdata[order], lo, hi, max_len)


class NegativeSampler:
    """Uniform sampling of ``k`` distinct unseen items per example, exactly uniform over ordered distinct tuples.

    Columns are drawn one after the other; a draw is rejected while it is a fit-period item of the user or equals an
    earlier column. After ``max_rejection_rounds`` rounds the few rows still unresolved are sampled directly from their
    eligible items (same distribution, just not by rejection), so the loop cannot stall on a tiny pool.
    """

    def __init__(self, X: sp.csr_matrix, k: int, seed: int = SEED, max_rejection_rounds: int = 50):
        X = sp.csr_matrix(X)
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k, self.seed, self.n_users, self.n_items = k, seed, X.shape[0], X.shape[1]
        self.max_rejection_rounds = max_rejection_rounds
        self._indptr = X.indptr.copy()
        self._indices = X.indices.astype(np.int64)
        rows = np.repeat(np.arange(self.n_users, dtype=np.int64), np.diff(X.indptr))
        self._keys = np.sort(rows * self.n_items + self._indices)  # sorted (user, item) pairs seen in the fit period
        pool = self.n_items - np.diff(X.indptr)
        self.min_pool = int(pool.min()) if len(pool) else self.n_items
        bad = pool < k
        if bad.any():
            raise ValueError(f"negative pool smaller than K={k} for {int(bad.sum())} of {self.n_users} users "
                             f"(smallest eligible pool: {self.min_pool} items)")

    def epoch_rng(self, epoch: int) -> np.random.Generator:
        """Fresh, reproducible stream of draws for one epoch (seed, epoch)."""
        return np.random.default_rng([self.seed, epoch])

    def _seen(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        key = users * self.n_items + items
        if not len(self._keys):
            return np.zeros(len(key), dtype=bool)
        pos = np.searchsorted(self._keys, key)
        return (pos < len(self._keys)) & (self._keys[np.minimum(pos, len(self._keys) - 1)] == key)

    def sample(self, users: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """``(len(users), k)`` int64 array of distinct CF columns, none of them a fit-period item of the user."""
        users = np.asarray(users, dtype=np.int64)
        out = np.empty((len(users), self.k), dtype=np.int64)
        for j in range(self.k):
            cand = rng.integers(0, self.n_items, size=len(users))
            todo = np.arange(len(users))
            for _ in range(self.max_rejection_rounds):
                u, c = users[todo], cand[todo]
                bad = self._seen(u, c) | (out[todo, :j] == c[:, None]).any(axis=1)
                todo = todo[bad]
                if not len(todo):
                    break
                cand[todo] = rng.integers(0, self.n_items, size=len(todo))
            else:  # unresolved rows: draw directly from their eligible items
                for r in todo:
                    own = self._indices[self._indptr[users[r]]:self._indptr[users[r] + 1]]
                    allowed = np.setdiff1d(np.arange(self.n_items), np.concatenate([own, out[r, :j]]))
                    cand[r] = rng.choice(allowed)
            out[:, j] = cand
        return out
