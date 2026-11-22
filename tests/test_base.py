import numpy as np
import pandas as pd
import scipy.sparse as sp

from recsys.data.dataset import Split
from recsys.models.base import mask_seen
from recsys.models.knn import ItemKNN


def test_mask_seen_only_touches_history():
    H = sp.csr_matrix(np.array([[0, 5, 0], [3, 0, 4]], dtype=np.float32))
    s = mask_seen(np.ones((2, 3), np.float32), H)
    assert np.isinf(s[0, 1]) and np.isinf(s[1, 0]) and np.isinf(s[1, 2])
    assert s[0, 0] == 1 and s[0, 2] == 1 and s[1, 1] == 1


def _split(X: np.ndarray) -> Split:
    n_u, n_i = X.shape
    return Split(fit_end=pd.Timestamp("2019-07-01"), target_end=pd.Timestamp("2020-01-01"), target=pd.DataFrame(),
                 users=np.arange(n_u).astype(str), items=np.arange(n_i).astype(str), X=sp.csr_matrix(X),
                 item_lat=np.zeros(n_i), item_lon=np.zeros(n_i))


def test_itemknn_recommends_co_reviewed_item():
    # items 0 and 1 are always reviewed together; item 2 never with them
    X = np.array([[5, 4, 0], [4, 5, 0], [5, 5, 0], [0, 0, 3]], dtype=np.float32)
    m = ItemKNN(k=2, shrink=0).fit(_split(X))
    s = m.score_history(sp.csr_matrix(np.array([[5, 0, 0]], dtype=np.float32)))[0]
    assert s[1] > s[2]
    assert m.neighbours(0, 2)[0][0] == 1


def test_popularity_is_user_independent_and_counts_users():
    from recsys.models.base import Popularity

    X = np.array([[5, 0, 3], [4, 0, 0], [0, 0, 2]], dtype=np.float32)
    m = Popularity().fit(_split(X))
    s = m.score_history(sp.csr_matrix(np.array([[0, 0, 0], [5, 5, 5]], dtype=np.float32)))
    np.testing.assert_array_equal(s[0], [2, 0, 2])
    np.testing.assert_array_equal(s[0], s[1])
    assert m.score(np.array([0, 1])).shape == (2, 3)
