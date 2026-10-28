import numpy as np
import scipy.sparse as sp

from recsys.models.base import mask_seen, mmr_select


def test_mask_seen_only_touches_history():
    H = sp.csr_matrix(np.array([[0, 5, 0], [3, 0, 4]], dtype=np.float32))
    s = mask_seen(np.ones((2, 3), np.float32), H)
    assert np.isinf(s[0, 1]) and np.isinf(s[1, 0]) and np.isinf(s[1, 2])
    assert s[0, 0] == 1 and s[0, 2] == 1 and s[1, 1] == 1


def test_mmr_pure_relevance_keeps_order_and_diversity_skips_duplicates():
    rel = np.array([1.0, 0.9, 0.5])
    v = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])  # item 1 duplicates item 0
    assert mmr_select(rel, v, 2, lam=1.0).tolist() == [0, 1]
    assert mmr_select(rel, v, 2, lam=0.3).tolist() == [0, 2]


def test_mmr_short_or_empty_pool():
    assert mmr_select(np.array([0.2, 0.1]), np.eye(2), 5, lam=0.5).tolist() == [0, 1]
    assert mmr_select(np.array([]), np.zeros((0, 2)), 5, lam=0.5).tolist() == []
