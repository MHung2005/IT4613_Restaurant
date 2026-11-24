import numpy as np
import pandas as pd
import scipy.sparse as sp

from recsys.data.dataset import Split
from recsys.models.base import mask_seen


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


def test_popularity_is_user_independent_and_counts_users():
    from recsys.models.base import Popularity

    X = np.array([[5, 0, 3], [4, 0, 0], [0, 0, 2]], dtype=np.float32)
    m = Popularity().fit(_split(X))
    s = m.score_history(sp.csr_matrix(np.array([[0, 0, 0], [5, 5, 5]], dtype=np.float32)))
    np.testing.assert_array_equal(s[0], [2, 0, 2])
    np.testing.assert_array_equal(s[0], s[1])
    assert m.score(np.array([0, 1])).shape == (2, 3)


def _split_with_target() -> Split:
    X = np.array([[5, 0, 3], [4, 0, 0]], dtype=np.float32)
    target = pd.DataFrame({"user_id": ["0", "0", "0", "1", "9"], "business_id": ["1", "2", "0", "1", "1"],
                           "stars": [5, 4, 2, 3, 5], "date": pd.Timestamp("2019-08-01"),
                           "uidx": [0, 0, 0, 1, -1], "iidx": [1, -1, 0, 1, 1]})
    s = _split(X)
    s.target = target
    return s


def test_heldout_keeps_unseen_pairs_of_known_users_on_universe_items():
    s = _split_with_target()
    # row 1: unknown item; row 2: already rated before the cutoff; row 4: unknown user
    assert s.heldout(liked_only=False).index.tolist() == [0, 3]
    assert s.heldout().index.tolist() == [0]  # row 3 has 3 stars: not liked


def test_split_artifact_round_trip():
    s = _split_with_target()
    back = Split.from_artifact(s.to_artifact())
    assert (back.X != s.X).nnz == 0 and back.fit_end == s.fit_end
    assert list(back.target.columns) == Split.ARTIFACT_TARGET_COLUMNS


def test_registry_builds_every_model_with_its_params():
    from recsys.models.registry import MODELS, PARAMS, SERVED, build

    assert set(SERVED) <= set(PARAMS) == set(MODELS)
    assert SERVED == ("ItemKNN", "HFT", "STHFT")
    m = build("ItemKNN", k=8)
    assert m.k == 8 and m.shrink == PARAMS["ItemKNN"]["shrink"]
    hft, st = build("HFT"), build("STHFT")
    # HFT and ST-HFT share the rating + topic model; ST-HFT adds confidence weights, time-decay and KDE
    assert hft.K == st.K and hft.lambda_text == st.lambda_text and hft.reg == st.reg
    assert hft.alpha == 0 and not hft.use_time and not hft.use_geo
    assert st.alpha > 0 and st.use_time and st.use_geo and st.beta_geo > 0
