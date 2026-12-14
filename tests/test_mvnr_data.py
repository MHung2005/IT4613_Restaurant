from collections import Counter
from itertools import permutations

import numpy as np
import pytest
import scipy.sparse as sp

from recsys.config import SEED
from recsys.models.mvnr_data import HistoryIndex, NegativeSampler, latest_history


def make_xt(entries, n_users, n_items):
    """entries: (user, item, star, day) -> (X, T) with the same sparsity pattern (T float32 like Split.T)."""
    u, i, s, t = (np.array(c) for c in zip(*entries, strict=True))
    X = sp.csr_matrix((s.astype(np.float32), (u, i)), shape=(n_users, n_items))
    T = sp.csr_matrix((t.astype(np.float32), (u, i)), shape=(n_users, n_items))
    return X, T


def example_of(idx: HistoryIndex, user: int, item: int) -> int:
    hit = np.flatnonzero((idx.user == user) & (idx.item == item))
    assert len(hit) == 1
    return int(hit[0])


def history_of(idx: HistoryIndex, user: int, item: int) -> list[int]:
    h = idx.batch(np.array([example_of(idx, user, item)]))
    return [int(i) for i in h.item[0][h.mask[0]]]


def ref_history(entries, user, t_target, max_len):
    """Plain-Python statement of the rule: strictly earlier, ordered by (T, item), keep the last ``max_len``."""
    elig = sorted((t, i) for (u, i, _, t) in entries if u == user and t < t_target)
    return [i for _, i in elig][-max_len:]


# ---- history -----------------------------------------------------------------------------------------------------

def test_only_strictly_earlier_items_and_ties_are_excluded():
    # user 0: item0@10, item1@20, item2@20, item3@30
    entries = [(0, 0, 5, 10), (0, 1, 4, 20), (0, 2, 3, 20), (0, 3, 2, 30)]
    idx = HistoryIndex(*make_xt(entries, 1, 4), max_len=10)
    assert history_of(idx, 0, 0) == []  # the earliest review has no history
    assert history_of(idx, 0, 1) == [0]  # item2 shares its timestamp: not eligible
    assert history_of(idx, 0, 2) == [0]  # and vice versa
    assert history_of(idx, 0, 3) == [0, 1, 2]  # oldest first, equal T ordered by item index
    for e in range(idx.n_examples):  # the target never appears in its own history
        assert idx.item[e] not in idx.batch(np.array([e])).item[0][idx.batch(np.array([e])).mask[0]]


def test_matches_a_plain_python_reference_on_random_data_with_many_ties():
    rng = np.random.default_rng(3)
    n_users, n_items = 30, 25
    entries = []
    for u in range(n_users):
        items = rng.choice(n_items, rng.integers(1, 15), replace=False)
        days = rng.integers(0, 6, len(items)) + 18000  # few distinct days -> many equal timestamps
        entries += [(u, int(i), int(rng.integers(1, 6)), int(d)) for i, d in zip(items, days, strict=True)]
    X, T = make_xt(entries, n_users, n_items)
    for max_len in (1, 3, 20):
        idx = HistoryIndex(X, T, max_len)
        assert idx.n_examples == X.nnz
        batch = idx.batch(np.arange(idx.n_examples))
        for e in range(idx.n_examples):
            expected = ref_history(entries, int(idx.user[e]), float(idx.t[e]), max_len)
            got = [int(i) for i in batch.item[e][batch.mask[e]]]
            assert got == expected, (max_len, e)
            assert (batch.t[e][batch.mask[e]] < idx.t[e]).all()  # strictly earlier, always
        # padding slots are zero and never reach past max_len
        assert (batch.item[~batch.mask] == 0).all() and (batch.star[~batch.mask] == 0).all()
        assert batch.mask.sum(axis=1).max() <= max_len


def test_keeps_the_most_recent_l_and_item_index_breaks_ties_at_the_cut():
    # eligible items by (T, item): 1@10, 4@11, 2@12, 7@12, 5@13 ; target 9@20
    entries = [(0, 1, 5, 10), (0, 4, 5, 11), (0, 2, 5, 12), (0, 7, 5, 12), (0, 5, 5, 13), (0, 9, 5, 20)]
    X, T = make_xt(entries, 1, 10)
    assert history_of(HistoryIndex(X, T, 5), 0, 9) == [1, 4, 2, 7, 5]
    assert history_of(HistoryIndex(X, T, 3), 0, 9) == [2, 7, 5]  # the three most recent
    assert history_of(HistoryIndex(X, T, 2), 0, 9) == [7, 5]  # the cut falls inside the 12-tie: higher index kept
    assert history_of(HistoryIndex(X, T, 1), 0, 9) == [5]


def test_stats_report_the_empty_history_rate():
    # user 0: a@10 b@10 (tied) c@20 ; user 1: single review ; user 2: x@5 y@6
    entries = [(0, 0, 5, 10), (0, 1, 5, 10), (0, 2, 5, 20), (1, 3, 4, 7), (2, 4, 3, 5), (2, 5, 3, 6)]
    idx = HistoryIndex(*make_xt(entries, 3, 6), max_len=1)
    s = idx.stats()
    # empty: a, b (nothing strictly earlier), user 1's only review, x -> 4 of 6
    assert s["examples"] == 6 and s["empty_rate"] == pytest.approx(4 / 6)
    assert s["tied_rate"] == pytest.approx(2 / 6)  # a and b share their timestamp
    assert s["truncated_rate"] == pytest.approx(1 / 6)  # only c has more eligible items (2) than max_len=1
    assert s["mean_history_len"] == pytest.approx(2 / 6)  # c keeps one of {a, b}; y sees x
    assert s["max_len"] == 1


def test_truncated_rate_counts_examples_with_more_eligible_items_than_max_len():
    entries = [(0, i, 5, 10 + i) for i in range(5)]
    s = HistoryIndex(*make_xt(entries, 1, 5), max_len=2).stats()
    assert s["truncated_rate"] == pytest.approx(2 / 5)  # items 3 and 4 have 3 and 4 eligible predecessors


def test_history_index_validates_its_inputs():
    X, T = make_xt([(0, 0, 5, 10), (0, 1, 4, 11)], 1, 3)
    with pytest.raises(ValueError, match="required"):
        HistoryIndex(X, None, 5)
    with pytest.raises(ValueError, match="max_len"):
        HistoryIndex(X, T, 0)
    other = make_xt([(0, 0, 5, 10), (0, 2, 4, 11)], 1, 3)[1]
    with pytest.raises(ValueError, match="sparsity"):
        HistoryIndex(X, other, 5)
    bad = T.copy()
    bad.data[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        HistoryIndex(X, bad, 5)


# ---- evaluation / serving histories ----------------------------------------------------------------------------------

def test_latest_history_keeps_the_most_recent_items_oldest_first():
    entries = [(0, 1, 5, 10), (0, 4, 4, 11), (0, 2, 3, 12), (0, 7, 2, 12), (1, 3, 5, 9)]
    X, T = make_xt(entries, 3, 10)
    h = latest_history(X, T, max_len=3)
    assert [int(i) for i in h.item[0][h.mask[0]]] == [4, 2, 7]  # tie at 12: higher index later, both kept
    assert h.star[0][h.mask[0]].tolist() == [4.0, 3.0, 2.0] and h.t[0][h.mask[0]].tolist() == [11.0, 12.0, 12.0]
    assert h.length.tolist() == [3, 1, 0]  # user 2 has no history: all slots masked
    assert [int(i) for i in latest_history(X, T, max_len=2).item[0][:2]] == [2, 7]  # the tie is not cut apart here
    assert latest_history(X, T, max_len=1).item[0][0] == 7  # cut inside the tie keeps the higher index


def test_latest_history_without_times_follows_item_index():
    X = sp.csr_matrix(np.array([[0, 5, 0, 4, 3, 0, 2]], dtype=np.float32))
    h = latest_history(X, None, max_len=3)
    assert [int(i) for i in h.item[0]] == [3, 4, 6] and h.t.sum() == 0


def test_latest_history_equals_training_history_of_a_later_target():
    rng = np.random.default_rng(5)
    n_users, n_items = 12, 20
    past = []
    for u in range(n_users):
        items = rng.choice(n_items - 1, rng.integers(0, 12), replace=False)
        past += [(u, int(i), int(rng.integers(1, 6)), 18000 + int(rng.integers(0, 5))) for i in items]
    target = [(u, n_items - 1, 5, 19000) for u in range(n_users)]  # a later target for everybody
    Xp, Tp = make_xt(past, n_users, n_items)
    idx = HistoryIndex(*make_xt(past + target, n_users, n_items), max_len=4)
    h = latest_history(Xp, Tp, max_len=4)  # the serving rule on the history before the target
    for u in range(n_users):
        assert [int(i) for i in h.item[u][h.mask[u]]] == history_of(idx, u, n_items - 1)


def test_latest_history_validation_and_empty_batch():
    X, T = make_xt([(0, 0, 5, 10), (0, 1, 4, 11)], 1, 3)
    other = make_xt([(0, 0, 5, 10), (0, 2, 4, 11)], 1, 3)[1]
    with pytest.raises(ValueError, match="sparsity"):
        latest_history(X, other, 3)
    with pytest.raises(ValueError, match="max_len"):
        latest_history(X, T, 0)
    assert latest_history(sp.csr_matrix((0, 3), dtype=np.float32), None, 4).item.shape == (0, 4)


# ---- negative sampling -----------------------------------------------------------------------------------------------

def seen_matrix(n_users=5, n_items=12, seed=0, per_user=4):
    rng = np.random.default_rng(seed)
    rows, cols = [], []
    for u in range(n_users):
        c = rng.choice(n_items, per_user, replace=False)
        rows += [u] * per_user
        cols += c.tolist()
    return sp.csr_matrix((rng.integers(1, 6, len(rows)).astype(np.float32), (rows, cols)), shape=(n_users, n_items))


def test_negatives_are_distinct_unseen_and_in_range():
    X = seen_matrix()
    sampler = NegativeSampler(X, k=4)
    users = np.repeat(np.arange(5), 400)
    neg = sampler.sample(users, sampler.epoch_rng(0))
    assert neg.shape == (len(users), 4) and neg.min() >= 0 and neg.max() < X.shape[1]
    assert all(len(set(row)) == 4 for row in neg.tolist())
    for u, row in zip(users.tolist(), neg.tolist(), strict=True):
        assert not set(row) & set(X[u].indices.tolist())


def test_every_fit_period_item_is_excluded_whatever_its_star():
    X = sp.csr_matrix(np.array([[1, 5, 0, 0, 0, 0, 0, 0]], dtype=np.float32))  # a 1-star item still counts as seen
    sampler = NegativeSampler(X, k=3)
    neg = sampler.sample(np.zeros(2000, dtype=np.int64), sampler.epoch_rng(0))
    assert not (neg < 2).any()


def test_sampler_is_deterministic_and_epochs_differ():
    X = seen_matrix()
    s = NegativeSampler(X, k=3)
    users = np.arange(5).repeat(50)
    a = s.sample(users, s.epoch_rng(0))
    assert np.array_equal(a, s.sample(users, NegativeSampler(X, k=3).epoch_rng(0)))  # same seed + epoch: same draws
    assert not np.array_equal(a, s.sample(users, s.epoch_rng(1)))  # fresh negatives every epoch
    assert s.seed == SEED == 42
    assert not np.array_equal(a, s.sample(users, NegativeSampler(X, k=3, seed=7).epoch_rng(0)))


@pytest.mark.parametrize("rounds", [50, 0])  # 0: every row goes through the direct (non-rejection) path
def test_negatives_are_uniform_over_ordered_distinct_tuples(rounds):
    X = sp.csr_matrix(np.array([[1, 1, 0, 0, 0, 0, 0, 0]], dtype=np.float32))  # pool = items 2..7 (6 items)
    s = NegativeSampler(X, k=2, max_rejection_rounds=rounds)
    neg = s.sample(np.zeros(30000, dtype=np.int64), s.epoch_rng(0))
    counts = Counter(map(tuple, neg.tolist()))
    assert set(counts) == set(permutations(range(2, 8), 2))  # 30 ordered pairs, nothing else
    assert min(counts.values()) > 0.8 * 1000 and max(counts.values()) < 1.2 * 1000


def test_pool_equal_to_k_returns_exactly_the_pool():
    X = sp.csr_matrix(np.array([[1, 0, 1, 0, 1, 0]], dtype=np.float32))  # pool = {1, 3, 5}
    s = NegativeSampler(X, k=3)
    assert s.min_pool == 3
    neg = s.sample(np.zeros(50, dtype=np.int64), s.epoch_rng(0))
    assert all(sorted(row) == [1, 3, 5] for row in neg.tolist())


def test_fails_fast_when_a_pool_is_smaller_than_k():
    dense = np.zeros((4, 8), dtype=np.float32)
    dense[1, :7] = 3  # user 1: pool of 1
    dense[3, :6] = 4  # user 3: pool of 2
    with pytest.raises(ValueError, match=r"K=3 for 2 of 4 users \(smallest eligible pool: 1 items\)"):
        NegativeSampler(sp.csr_matrix(dense), k=3)
    NegativeSampler(sp.csr_matrix(dense), k=1)  # the same data is fine for K=1: pool sizes 8, 1, 8, 2
    with pytest.raises(ValueError, match="smallest eligible pool"):
        NegativeSampler(sp.csr_matrix(np.ones((2, 3), dtype=np.float32)), k=1)  # nothing left for anybody
    with pytest.raises(ValueError, match="k must be"):
        NegativeSampler(sp.csr_matrix(dense), k=0)
