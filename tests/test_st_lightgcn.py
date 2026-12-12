import pickle
import pickletools

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from recsys.data.dataset import Split
from recsys.models.spatiotemporal import KDE_EPS, zscore
from recsys.models.st_lightgcn import (
    SpatioTemporalLightGCN,
    bpr_loss_grad,
    normalized_adjacency,
    propagate,
)

N_USERS, N_ITEMS = 80, 30
CUTOFF = pd.Timestamp("2019-07-01")
CUTOFF_DAY = (CUTOFF - pd.Timestamp("1970-01-01")).days


def synthetic() -> Split:
    """Two item groups (0-14 west, 15-29 east); users like 8 items of one group. Items 28 and 29 share coordinates."""
    rng = np.random.default_rng(0)
    lat = np.full(N_ITEMS, 39.95) + rng.normal(0, 0.002, N_ITEMS)
    lon = np.where(np.arange(N_ITEMS) < 15, -75.25, -75.10) + rng.normal(0, 0.002, N_ITEMS)
    lat[29], lon[29] = lat[28], lon[28]
    X = np.zeros((N_USERS, N_ITEMS), dtype=np.float32)
    for u in range(N_USERS):
        X[u, (u % 2) * 15 + rng.choice(15, 8, replace=False)] = 5
    X[:, 1] = np.where(X[:, 1] > 0, 5, 2)  # a few low ratings: they must not become graph edges
    X = sp.csr_matrix(X)
    T = X.copy()
    T.data[:] = CUTOFF_DAY - 10
    return Split(fit_end=CUTOFF, target_end=pd.Timestamp("2020-01-01"), target=pd.DataFrame(),
                 users=np.arange(N_USERS).astype(str), items=np.arange(N_ITEMS).astype(str), X=X, T=T,
                 item_lat=lat, item_lon=lon)


@pytest.fixture(scope="module")
def model():
    m = SpatioTemporalLightGCN(dim=8, layers=2, epochs=60, batch_size=64, lr=0.05, reg=1e-4)
    m.fit(synthetic())
    m.item_embeddings[29] = m.item_embeddings[28]  # exact duplicate -> tied scores
    return m


def row(items, stars=5.0):
    r = np.zeros((1, N_ITEMS), dtype=np.float32)
    r[0, items] = stars
    return sp.csr_matrix(r)


def timed(H, days):
    T = H.copy()
    T.data = np.asarray(days, dtype=np.float32)
    return T


def test_propagation_matches_manual_matrix_products():
    B = sp.csr_matrix(np.array([[1, 1, 0], [0, 1, 0]], dtype=np.float32))
    A = normalized_adjacency(B).toarray()
    dense = np.zeros((5, 5))
    dense[:2, 2:] = B.toarray()
    dense[2:, :2] = B.toarray().T
    deg = dense.sum(1)
    inv = np.divide(1.0, np.sqrt(deg), out=np.zeros_like(deg), where=deg > 0)  # item 2 has degree 0
    expected = inv[:, None] * dense * inv[None, :]  # D^-1/2 A D^-1/2
    np.testing.assert_allclose(A, expected, atol=1e-6)
    np.testing.assert_allclose(A, A.T, atol=1e-7)
    E0 = np.random.default_rng(1).normal(size=(5, 3)).astype(np.float32)
    manual = (E0 + A @ E0 + A @ (A @ E0) + A @ (A @ (A @ E0))) / 4
    np.testing.assert_allclose(propagate(normalized_adjacency(B), E0, 3), manual, atol=1e-5)


def test_graph_uses_only_positive_interactions():
    split = synthetic()
    B = (split.X >= 4).astype(np.float32)
    assert B.nnz < split.X.nnz  # the 2-star ratings of item 1 are dropped
    A = normalized_adjacency(B)
    assert A.shape == (N_USERS + N_ITEMS, N_USERS + N_ITEMS) and A.nnz == 2 * B.nnz


def test_bpr_gradient_matches_finite_differences():
    rng = np.random.default_rng(2)
    B = sp.csr_matrix((rng.random((6, 5)) < 0.5).astype(np.float32))
    A = normalized_adjacency(B)
    E0 = rng.normal(0, 0.3, (11, 4)).astype(np.float64)
    u, pos, neg = np.array([0, 1, 2, 1]), np.array([0, 1, 2, 3]), np.array([4, 3, 0, 0])

    def loss(e0):
        return bpr_loss_grad(propagate(A, e0, 2), 6, u, pos, neg, e0, 0.1)[0]

    _, _, dE, dReg = bpr_loss_grad(propagate(A, E0, 2), 6, u, pos, neg, E0, 0.1)
    grad = propagate(A, dE, 2) + dReg
    for i, j in [(0, 0), (2, 1), (6, 3), (7, 2), (10, 0)]:
        e = np.zeros_like(E0)
        e[i, j] = 1e-6
        np.testing.assert_allclose((loss(E0 + e) - loss(E0 - e)) / 2e-6, grad[i, j], atol=1e-5)


def test_bpr_training_reduces_loss_and_widens_margin(model):
    assert model.loss_history[-1] < 0.6 * model.loss_history[0]
    assert model.margin_history[-1] > model.margin_history[0] + 1.0
    assert model.item_embeddings.shape == (N_ITEMS, 8) and model.item_embeddings.dtype == np.float32
    H = row([15, 16, 17])  # east user: east items outrank west items
    s = model.variant(use_time=False, use_geo=False).score_history(H)[0]
    assert s[18:28].mean() > s[1:14].mean()


def test_recent_interactions_outweigh_old_ones(model):
    H = row([0, 15])
    east_recent = timed(H, [CUTOFF_DAY - 1500, CUTOFF_DAY])
    x = model.fold_in(H, east_recent, CUTOFF_DAY)[0]
    E = model.item_embeddings
    assert x @ E[15] > x @ E[0]
    flipped = model.fold_in(H, timed(H, [CUTOFF_DAY, CUTOFF_DAY - 1500]), CUTOFF_DAY)[0]
    assert flipped @ E[0] > flipped @ E[15]
    # the plain LightGCN mode weighs both items equally, whatever the dates
    plain = model.variant(use_time=False, use_stars=False)
    np.testing.assert_allclose(plain.fold_in(H, east_recent, CUTOFF_DAY), plain.fold_in(H, None), atol=1e-9)
    assert np.linalg.norm(x) == pytest.approx(1.0)


def test_use_stars_false_weighs_liked_restaurants_equally(model):
    H = sp.csr_matrix(np.array([[0] * 15 + [5, 4] + [0] * 13], dtype=np.float32))  # items 15 (5 stars) and 16 (4)
    E = model.item_embeddings.astype(np.float64)
    both = E[15] + E[16]
    flat = model.variant(use_time=False, use_stars=False).fold_in(H)[0]
    np.testing.assert_allclose(flat, both / np.linalg.norm(both), atol=1e-9)
    weighted = model.variant(use_time=False, use_stars=True).fold_in(H)[0]
    w = 5 * E[15] + 4 * E[16]
    np.testing.assert_allclose(weighted, w / np.linalg.norm(w), atol=1e-9)
    assert not np.allclose(flat, weighted)


def test_kde_fusion_and_deterministic_ties(model):
    H = row([15, 16, 17])
    pref, log_kde = model.score_parts(H)
    unseen = np.ones(pref.shape, dtype=bool)
    unseen[0, H.indices] = False
    expected = (1 - model.beta_geo) * zscore(pref, unseen) + model.beta_geo * zscore(log_kde, unseen)
    np.testing.assert_allclose(model.score_history(H), expected, atol=1e-5)
    np.testing.assert_allclose(log_kde, np.log(model.area_fit(H) + KDE_EPS), atol=1e-5)
    dens = model.area_fit(H)[0]
    assert dens[18:28].mean() > 100 * dens[1:14].mean()
    boosted = model.variant(beta_geo=0.9).score_history(H)[0]
    plain = model.variant(use_geo=False).score_history(H)[0]
    assert boosted[18:28].mean() - boosted[1:14].mean() > plain[18:28].mean() - plain[1:14].mean()
    top1, s1 = model.predict_for_user(H, k=N_ITEMS - 3)
    top2, _ = model.predict_for_user(H, k=N_ITEMS - 3)
    np.testing.assert_array_equal(top1, top2)
    pos = {int(j): n for n, j in enumerate(top1)}
    assert s1[pos[28]] == pytest.approx(s1[pos[29]]) and pos[28] < pos[29]
    assert np.isfinite(model.score_history(sp.csr_matrix((1, N_ITEMS), dtype=np.float32))).all()


def pickle_torch_references(blob: bytes) -> list[str]:
    """Unicode strings in a pickle's opcodes (module/class names it would import on load) that start with 'torch'.

    Inspecting the pickle itself, not ``sys.modules``, keeps the check independent of whatever else the test process
    has imported (e.g. the MVNR tests, which need torch). Raw array bytes are bytes opcodes, so they cannot match.
    """
    return [str(arg) for _, arg, _ in pickletools.genops(blob) if isinstance(arg, str) and arg.startswith("torch")]


def test_pickle_round_trip_without_torch(model):
    H = row([15, 16, 17])
    before = model.score_history(H)
    blob = pickle.dumps(model.variant().compact())
    lean = pickle.loads(blob)
    assert lean.split is None and pickle_torch_references(blob) == []
    np.testing.assert_allclose(lean.score_history(H), before, atol=1e-6)
    assert len(pickle.dumps(lean)) < 40_000  # embeddings of the items + km plane only, no user table
    s = model.score(np.arange(4))
    assert s.shape == (4, N_ITEMS) and np.isfinite(s).all()


def test_recommend_endpoint_end_to_end(model, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import db as appdb
    from backend.app import main
    from backend.app.auth import make_token
    from recsys.serving.service import AREA_FIT_LEVELS, RecService

    split = synthetic()
    svc = RecService.__new__(RecService)
    svc.split, svc.models = split, {"STLightGCN": model.variant()}
    svc.rest = pd.DataFrame({
        "business_id": split.items, "name": [f"R{i}" for i in range(N_ITEMS)],
        "categories": [["Pizza"] if i < 15 else ["Sushi"] for i in range(N_ITEMS)],
        "yelp_stars": 4.0, "yelp_review_count": 10, "price": 2.0, "address": "x", "city": "Philadelphia",
        "latitude": split.item_lat, "longitude": split.item_lon, "hours": None, "is_open": 1})
    svc.rpos, svc.upos, svc.user_pos = pd.Index(split.items), pd.Index(split.items), pd.Index(split.users)
    svc.item_rest_row = np.arange(N_ITEMS)
    E = model.item_embeddings
    svc.lgcn_unit = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)

    monkeypatch.setattr(appdb, "DB_PATH", tmp_path / "app.db")
    appdb.init_db()
    with appdb.sqlite3.connect(appdb.DB_PATH) as con:
        con.row_factory = appdb.sqlite3.Row
        aid = appdb.create_account(con, "a@b.c", "A", "x", {})
        for i in (15, 16, 17):
            appdb.set_rating(con, aid, str(i), 5.0)
    monkeypatch.setitem(main.STATE, "svc", svc)
    client = TestClient(main.app)
    headers = {"Authorization": f"Bearer {make_token(aid)}"}
    r = client.post("/api/recommend/st_lightgcn", json={"k": 8}, headers=headers)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["algorithm"] == "st_lightgcn" and body["n_history"] == 3 and len(body["items"]) == 8
    first = body["items"][0]
    area = first["area_fit"]
    level, label = next((lv, lb) for factor, lv, lb in AREA_FIT_LEVELS if area["km_to_usual"] <= factor * model.h)
    assert (area["level"], area["label"]) == (level, label)  # badge follows the km figure printed on the card
    assert area["km_to_usual"] >= 0.0 and 0.0 <= area["percentile"] <= 1.0
    assert any("LightGCN" in x for x in first["reasons"])
    assert {c["business_id"] for c in body["items"]}.isdisjoint({"15", "16", "17"})
    assert sum(int(c["business_id"]) >= 15 for c in body["items"]) >= 6
