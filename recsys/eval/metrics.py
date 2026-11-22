"""Top-K accuracy and beyond-accuracy metrics (all computed per user, then averaged)."""

from __future__ import annotations

import numpy as np


def topk_from_scores(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest scores per row, sorted by descending score."""
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def hits_matrix(topk: np.ndarray, relevant: list[set[int]] | list[np.ndarray]) -> np.ndarray:
    """Boolean (n_users x K): is the item at rank r relevant for the user."""
    out = np.zeros(topk.shape, dtype=bool)
    for r, rel in enumerate(relevant):
        out[r] = np.isin(topk[r], np.fromiter(rel, dtype=np.int64) if isinstance(rel, set) else rel)
    return out


def ranking_metrics(hits: np.ndarray, n_relevant: np.ndarray, k: int) -> dict[str, np.ndarray]:
    """Per-user Recall@k, Precision@k, HitRate@k, NDCG@k and MAP@k (AP truncated at k)."""
    h = hits[:, :k].astype(np.float64)
    n_rel = np.maximum(n_relevant.astype(np.float64), 1)
    n_hit = h.sum(axis=1)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (h * discounts).sum(axis=1)
    ideal = np.array([discounts[: int(min(n, k))].sum() for n in n_rel])
    prec_at = np.cumsum(h, axis=1) / np.arange(1, k + 1)
    ap = (prec_at * h).sum(axis=1) / np.minimum(n_rel, k)
    return {
        f"recall@{k}": n_hit / n_rel,
        f"precision@{k}": n_hit / k,
        f"hr@{k}": (n_hit > 0).astype(np.float64),
        f"ndcg@{k}": dcg / ideal,
        f"map@{k}": ap,
    }


def novelty(topk: np.ndarray, item_pop: np.ndarray, n_users: int) -> np.ndarray:
    """Mean self-information -log2(p(i)) of recommended items, per user."""
    p = np.clip(item_pop / max(n_users, 1), 1e-12, 1)
    return (-np.log2(p))[topk].mean(axis=1)


def avg_popularity(topk: np.ndarray, item_pop: np.ndarray) -> np.ndarray:
    """ARP: average number of fit-period users of the recommended items, per user."""
    return item_pop[topk].mean(axis=1)


def intra_list_diversity(topk: np.ndarray, item_vecs: np.ndarray) -> np.ndarray:
    """Mean pairwise cosine distance between recommended items (item_vecs L2-normalised)."""
    v = item_vecs[topk]  # (n, k, d)
    sim = np.einsum("nkd,njd->nkj", v, v)
    k = topk.shape[1]
    off = (sim.sum(axis=(1, 2)) - np.trace(sim, axis1=1, axis2=2)) / (k * (k - 1))
    return 1.0 - off


def rmse_mae(pred: np.ndarray, true: np.ndarray) -> tuple[float, float]:
    err = np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    return float(np.sqrt(np.mean(err**2))), float(np.mean(np.abs(err)))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 42, chunk: int = 100) -> dict:
    """Paired bootstrap of the mean difference ``a - b`` (per-user metric values of two models, same users).

    Resamples the users with replacement ``n_boot`` times. Returns the observed ``delta``, the percentile 95%
    interval (``ci_low``, ``ci_high``) and the two-sided ``p``: twice the smaller tail mass of the bootstrap
    distribution around 0, with a +1 correction so it is never exactly 0 (``p >= 2 / (n_boot + 1)``), capped at 1."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("a and b must be 1-D arrays of the same non-zero length (one value per user)")
    d = a - b
    rng = np.random.default_rng(seed)
    means = np.concatenate([d[rng.integers(0, len(d), (min(chunk, n_boot - s), len(d)))].mean(1)
                            for s in range(0, n_boot, chunk)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    tail = min((means <= 0).sum(), (means >= 0).sum())
    return {"delta": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "p": float(min(1.0, 2 * (tail + 1) / (n_boot + 1)))}
