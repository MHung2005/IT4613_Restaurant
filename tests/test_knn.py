"""Item-kNN (method 2): the model, the default score_parts / fuse path and the Hybrid Item-kNN endpoint."""

import pickle

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from recsys.data.dataset import Split
from recsys.models.knn import ItemKNN
from recsys.models.spatiotemporal import unseen_mask, zscore

N_USERS, N_ITEMS = 80, 30
CUTOFF = pd.Timestamp("2019-07-01")
CUTOFF_DAY = (CUTOFF - pd.Timestamp("1970-01-01")).days


def synthetic():
    """Two item groups (0-14 west, 15-29 east); every user reviews 8 restaurants of one group."""
    rng = np.random.default_rng(0)
    lat = np.full(N_ITEMS, 39.95) + rng.normal(0, 0.002, N_ITEMS)
    lon = np.where(np.arange(N_ITEMS) < 15, -75.25, -75.10) + rng.normal(0, 0.002, N_ITEMS)
    X = np.zeros((N_USERS, N_ITEMS), dtype=np.float32)
    for u in range(N_USERS):
        base = (u % 2) * 15
        X[u, base + rng.choice(15, 8, replace=False)] = 5
    X = sp.csr_matrix(X)
    T = X.copy()
    T.data[:] = CUTOFF_DAY - 10
    return Split(fit_end=CUTOFF, target_end=pd.Timestamp("2020-01-01"), target=pd.DataFrame(),
                 users=np.arange(N_USERS).astype(str), items=np.arange(N_ITEMS).astype(str), X=X, T=T,
                 item_lat=lat, item_lon=lon)


def row(items, stars=5.0):
    r = np.zeros((1, N_ITEMS), dtype=np.float32)
    r[0, items] = stars
    return sp.csr_matrix(r)


def timed(H, days):
    T = H.copy()
    T.data = np.asarray(days, dtype=np.float32)
    return T


@pytest.fixture(scope="module")
def model():
    return ItemKNN(k=20, shrink=10.0).fit(synthetic())


def test_itemknn_recommends_co_reviewed_item():
    # items 0 and 1 are always reviewed together; item 2 never with them
    X = np.array([[5, 4, 0], [4, 5, 0], [5, 5, 0], [0, 0, 3]], dtype=np.float32)
    split = Split(fit_end=CUTOFF, target_end=pd.Timestamp("2020-01-01"), target=pd.DataFrame(),
                  users=np.arange(4).astype(str), items=np.arange(3).astype(str), X=sp.csr_matrix(X),
                  item_lat=np.zeros(3), item_lon=np.zeros(3))
    m = ItemKNN(k=2, shrink=0).fit(split)
    s = m.score_history(sp.csr_matrix(np.array([[5, 0, 0]], dtype=np.float32)))[0]
    assert s[1] > s[2]
    assert m.neighbours(0, 2)[0][0] == 1


def test_uses_the_stars_not_a_binary_matrix():
    # same co-rating pattern for items 1 and 2, but users rate item 1 like item 0 and item 2 the opposite way
    X = np.array([[5, 5, 1, 0], [1, 1, 5, 0], [5, 5, 1, 0], [0, 0, 0, 3]], dtype=np.float32)
    split = Split(fit_end=CUTOFF, target_end=pd.Timestamp("2020-01-01"), target=pd.DataFrame(),
                  users=np.arange(4).astype(str), items=np.arange(4).astype(str), X=sp.csr_matrix(X),
                  item_lat=np.zeros(4), item_lon=np.zeros(4))
    m = ItemKNN(k=3, shrink=0).fit(split)
    sims = dict(m.neighbours(0, 3))
    assert sims[1] > sims[2]  # a binary matrix would make items 1 and 2 equally similar to item 0
    five = m.score_history(sp.csr_matrix(np.array([[5, 0, 0, 0]], dtype=np.float32)))[0]
    one = m.score_history(sp.csr_matrix(np.array([[1, 0, 0, 0]], dtype=np.float32)))[0]
    np.testing.assert_allclose(five, 5 * one, rtol=1e-5)  # a 5-star review weighs five times a 1-star one


def test_recommends_the_group_of_the_history(model):
    s = model.score_history(row([15, 16, 17]))[0]
    assert s[18:].mean() > s[:15].mean()
    assert all(j >= 15 for j, _ in model.neighbours(20, 5))


def test_default_fusion_is_the_z_score_and_ignores_review_times(model):
    H = row([15, 16, 17])
    parts = model.score_parts(H, timed(H, [CUTOFF_DAY - 2000, CUTOFF_DAY, CUTOFF_DAY]), CUTOFF_DAY)
    assert not parts.has_geo.any() and not parts.log_kde.any() and not parts.density.any()
    np.testing.assert_allclose(parts.pref, model.score_history(H), atol=1e-6)
    np.testing.assert_allclose(model.fuse(parts, H), zscore(model.score_history(H), unseen_mask(H)), atol=1e-5)
    np.testing.assert_allclose(model.fuse(model.score_parts(H), H), model.fuse(parts, H), atol=1e-6)


def test_compact_pickle_round_trip(model):
    H = row([15, 16, 17])
    before = model.score_history(H)
    import copy

    lean = pickle.loads(pickle.dumps(copy.copy(model).compact()))
    assert lean.split is None and lean.S.nnz == model.S.nnz
    np.testing.assert_allclose(lean.score_history(H), before, atol=1e-6)


def _service(model):
    from recsys.serving.service import RecService

    split = model.split
    rest = pd.DataFrame({
        "business_id": split.items, "name": [f"R{i}" for i in range(N_ITEMS)],
        "categories": [["Pizza"] if i < 15 else ["Sushi"] for i in range(N_ITEMS)],
        "yelp_stars": 4.0, "yelp_review_count": 10, "price": 2.0, "address": "x", "city": "Philadelphia",
        "latitude": split.item_lat, "longitude": split.item_lon, "hours": None, "hours_json": None, "is_open": True})
    return RecService(split, {"ItemKNN": model}, rest)


def test_also_liked_uses_item_knn_neighbours(model):
    from recsys.serving.service import Request

    items = _service(model).also_liked("20", Request(), k=5)
    assert len(items) == 5 and all(int(c["business_id"]) >= 15 for c in items)
    assert all(c["reasons"][0].startswith("Item-kNN") for c in items)


def test_recommend_endpoint_end_to_end(model, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import db as appdb
    from backend.app import main
    from backend.app.auth import make_token

    monkeypatch.setattr(appdb, "DB_PATH", tmp_path / "app.db")
    appdb.init_db()
    with appdb.sqlite3.connect(appdb.DB_PATH) as con:
        con.row_factory = appdb.sqlite3.Row
        aid = appdb.create_account(con, "a@b.c", "A", "x", {})
        for i in (15, 16, 17):
            appdb.set_rating(con, aid, str(i), 5.0)
    monkeypatch.setitem(main.STATE, "svc", _service(model))
    client = TestClient(main.app)
    headers = {"Authorization": f"Bearer {make_token(aid)}"}

    r = client.post("/api/recommend/item_knn", json={"k": 8}, headers=headers)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["algorithm"] == "item_knn" and body["title"] == "Hybrid Item-kNN"
    assert body["n_history"] == 3 and len(body["items"]) == 8
    first = body["items"][0]
    assert "topics" not in first and "area_fit" not in first  # no review text, no spatial part
    assert first["reasons"][0].startswith("Giống R1")  # the most similar liked restaurant, in Vietnamese
    assert {c["business_id"] for c in body["items"]}.isdisjoint({"15", "16", "17"})
    assert all(int(c["business_id"]) >= 15 for c in body["items"])
    assert set(main.ALGORITHMS) == {"item_knn", "hft", "st_hft"}
