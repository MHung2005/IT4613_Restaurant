import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from recsys.data.dataset import Split
from recsys.models.st_hft import SpatioTemporalHFT, softmax

N_USERS, N_ITEMS = 120, 40
CUTOFF = pd.Timestamp("2019-07-01")
CUTOFF_DAY = (CUTOFF - pd.Timestamp("1970-01-01")).days
FOOD = [["pizza", "cheese", "crust", "slice"], ["sushi", "rice", "fish", "roll"]]


def synthetic():
    """Two cuisines x two neighbourhoods: items 0-19 = pizza, west; items 20-39 = sushi, east."""
    rng = np.random.default_rng(0)
    lat = np.where(np.arange(N_ITEMS) < 20, 39.95, 39.96) + rng.normal(0, 0.002, N_ITEMS)
    lon = np.where(np.arange(N_ITEMS) < 20, -75.25, -75.10) + rng.normal(0, 0.002, N_ITEMS)
    docs = [" ".join(rng.choice(FOOD[int(i >= 20)] + ["good", "place"], 60)) for i in range(N_ITEMS)]
    X = np.zeros((N_USERS, N_ITEMS), dtype=np.float32)
    T = np.zeros_like(X)
    for u in range(N_USERS):
        fav = (u % 2) * 20
        for i in rng.choice(20, 8, replace=False):
            X[u, fav + i] = rng.integers(4, 6)
            T[u, fav + i] = CUTOFF_DAY - rng.integers(0, 700)
        for i in rng.choice(20, 2, replace=False):
            X[u, 20 - fav + i] = rng.integers(1, 3)
            T[u, 20 - fav + i] = CUTOFF_DAY - rng.integers(0, 700)
    X, T = sp.csr_matrix(X), sp.csr_matrix(T)
    split = Split(fit_end=CUTOFF, target_end=pd.Timestamp("2020-01-01"), target=pd.DataFrame(),
                  users=np.arange(N_USERS).astype(str), items=np.arange(N_ITEMS).astype(str), X=X, T=T,
                  item_lat=lat, item_lon=lon)
    return split, docs


@pytest.fixture(scope="module")
def model():
    split, docs = synthetic()
    return SpatioTemporalHFT(K=4, docs=docs, min_df=2, n_rounds=3, lbfgs_iter=40, reg=1.0).fit(split)


def test_theta_and_phi_are_distributions(model):
    assert model.theta.shape == (N_ITEMS, 4) and model.phi.shape[0] == 4
    np.testing.assert_allclose(model.theta.sum(1), 1.0, atol=1e-5)
    np.testing.assert_allclose(model.phi.sum(1), 1.0, atol=1e-6)
    np.testing.assert_allclose(softmax(np.random.randn(5, 7)).sum(1), 1.0)


def test_topics_follow_text(model):
    words = {w for k in range(4) for w in model.topic_words[k][:5]}
    assert words & set(FOOD[0]) and words & set(FOOD[1])
    t = model.get_item_topics()
    assert len(set(t[:20]) & set(t[20:])) < 4  # the two cuisines do not share all topics
    info = model.get_item_topics(0)
    assert len(info["words"]) == 5


def test_fold_in_new_user_with_three_ratings(model):
    H = sp.csr_matrix(np.array([[5 if i in (0, 1, 2) else 0 for i in range(N_ITEMS)]], dtype=np.float32))
    T = sp.csr_matrix(H.multiply(CUTOFF_DAY))
    Ux, bu = model.fold_in(H, T)
    assert Ux.shape == (1, 4) and bu.shape == (1,) and np.isfinite(Ux).all()
    assert model.score_history(H, T).shape == (1, N_ITEMS)
    top, _ = model.predict_for_user(H, T, k=5)
    assert len(top) == 5 and not set(top) & {0, 1, 2}
    assert model.score_history(H).shape == (1, N_ITEMS)  # no timestamps: all weights 1


def test_time_decay_weight(model):
    w = model.time_weight(np.array([0.0, 365.0, 730.0]))
    np.testing.assert_allclose(w, [1.0, 0.5, 0.25])


def test_kde_prefers_items_near_liked_cluster(model):
    H = sp.csr_matrix(np.array([[5 if i in (20, 21, 22) else 0 for i in range(N_ITEMS)]], dtype=np.float32))
    dens, has_geo = model.kde(H)
    assert has_geo[0]
    assert dens[0, 23:40].mean() > 100 * dens[0, :20].mean()
    score = model.variant(beta_geo=0.8).score_history(H)[0]
    assert score[23:40].mean() > score[:20].mean()
    empty = sp.csr_matrix((1, N_ITEMS), dtype=np.float32)
    assert not model.kde(empty)[1][0]


def test_beta_zero_without_history(model):
    empty = sp.csr_matrix((1, N_ITEMS), dtype=np.float32)
    parts = model.score_parts(empty)
    assert not parts.has_geo[0] and np.isfinite(model.fuse(parts, empty)).all()


def test_offline_score_uses_split_history(model):
    s = model.score(np.arange(5))
    assert s.shape == (5, N_ITEMS) and np.isfinite(s).all()


def _fake_service(model):
    """RecService built from the synthetic split instead of the artifacts (which are not part of the tests)."""
    from recsys.serving.service import RecService

    split = model.split
    rest = pd.DataFrame({
        "business_id": split.items, "name": [f"R{i}" for i in range(N_ITEMS)],
        "categories": [["Pizza"] if i < 20 else ["Sushi"] for i in range(N_ITEMS)],
        "yelp_stars": 4.0, "yelp_review_count": 10, "price": 2.0, "address": "x", "city": "Philadelphia",
        "latitude": split.item_lat, "longitude": split.item_lon, "hours": None, "hours_json": None, "is_open": True})
    return RecService(split, {"STHFT": model}, rest)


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
        for i in (20, 21, 22):  # sushi, east
            appdb.set_rating(con, aid, str(i), 5.0)
    # a copy of the model: this test must not change the module-scoped fixture
    monkeypatch.setitem(main.STATE, "svc", _fake_service(model.variant()))
    client = TestClient(main.app)  # no `with`: the lifespan (which loads real artifacts) is not started
    headers = {"Authorization": f"Bearer {make_token(aid)}"}

    assert client.post("/api/recommend/st_hft", json={}).status_code == 401
    r = client.post("/api/recommend/st_hft", json={"k": 10}, headers=headers)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["algorithm"] == "st_hft" and body["n_history"] == 3 and len(body["items"]) == 10
    first = body["items"][0]
    assert first["topics"] and first["area_fit"]["label"] and first["reasons"][0].startswith("Chủ đề")
    assert {c["business_id"] for c in body["items"]}.isdisjoint({"20", "21", "22"})
    assert sum(int(c["business_id"]) >= 20 for c in body["items"]) >= 7  # follows the user's neighbourhood
    assert "st_hft" in {k for k in main.ALGORITHMS}


def test_alpha_zero_gives_unit_confidence(model):
    m = model.variant(alpha=0.0)
    c = m.confidence(np.array([1.0, 3.0, 5.0]), m.time_weight(np.array([0.0, 100.0, 900.0])))
    np.testing.assert_array_equal(c, np.ones(3))


def test_web_rating_does_not_age_yelp_history(model):
    """Demo user: old Yelp history + one web rating given 'today' must not drown the Yelp reviews."""
    svc = _fake_service(model)
    web = [("39", 5.0, "2026-11-15T10:00:00+00:00")]
    H0, T0, ref0 = svc.history_timed([], "0")
    H1, T1, ref1 = svc.history_timed(web, "0")
    assert H1.nnz == H0.nnz + 1 and ref0 == ref1 == CUTOFF_DAY
    assert T1.data.max() <= CUTOFF_DAY  # the web rating is capped at the cutoff day
    yelp = np.isin(H1.indices, H0.indices)
    w_without = model.time_weight(ref0 - T0.data)
    np.testing.assert_allclose(model.time_weight(ref1 - T1.data[yelp]), w_without)
    # the old behaviour (reference = newest rating = 2026) would make the Yelp weights vanish
    today = web[0][2]
    from recsys.serving.service import _iso_to_days

    assert model.time_weight(_iso_to_days(today) - T0.data).max() < 0.02
    # KDE and fold-in see the same Yelp weights, so the result with the web rating stays close to the one without
    d0, _ = model.kde(H0, T0, t_ref=ref0)
    d1, _ = model.kde(H1, T1, t_ref=ref1)
    assert np.corrcoef(d0[0], d1[0])[0, 1] > 0.9
    # a guest without Yelp history keeps real times and no fixed reference
    _, _, ref_guest = svc.history_timed(web, None)
    assert ref_guest is None


def test_hft_gradient_matches_finite_differences():
    from types import SimpleNamespace

    from recsys.models.st_hft import hft_loss_grad

    rng = np.random.default_rng(5)
    nu, ni, K = 6, 5, 3
    X = sp.csr_matrix((rng.random((nu, ni)) < 0.6) * rng.integers(1, 6, (nu, ni)).astype(np.float64))
    rows = np.repeat(np.arange(nu), np.diff(X.indptr))
    N = rng.integers(0, 6, (ni, K)).astype(np.float64)
    d = SimpleNamespace(nu=nu, ni=ni, K=K, rows=rows, cols=X.indices, r=X.data, c=1 + rng.random(X.nnz) * 5,
                        indices=X.indices, indptr=X.indptr, mu=X.data.mean(), reg=0.7, lam=0.3, N=N, n_i=N.sum(1))
    w = np.concatenate([rng.normal(0, 0.3, nu * K), rng.normal(0, 0.8, ni * K), rng.normal(0, 0.2, nu),
                        rng.normal(0, 0.2, ni), [np.log(1.7)]])
    _, grad = hft_loss_grad(w, d)
    for i in [0, 4, nu * K + 1, nu * K + 7, nu * K + ni * K + 2, nu * K + ni * K + nu + 1, len(w) - 1]:
        e = np.zeros_like(w)
        e[i] = 1e-6
        num = (hft_loss_grad(w + e, d)[0] - hft_loss_grad(w - e, d)[0]) / 2e-6
        np.testing.assert_allclose(num, grad[i], rtol=1e-5, atol=1e-5)


def test_hft_is_not_degenerate(model):
    """theta is peaked, kappa stays away from its lower bound and the factors change the predictions."""
    from recsys.models.st_hft import KAPPA_RANGE

    K = model.theta.shape[1]
    assert model.theta.max(1).mean() > 1.5 / K
    assert model.kappa > 1.5 * KAPPA_RANGE[0]
    assert len(model.fit_log) == 3 and all(r["mean_max_theta"] > 1.5 / K for r in model.fit_log)
    assert all("nfev" in r for r in model.fit_log)
    assert model.lda_seconds is not None and "lda_seconds" in model.fit_log[0]
    H = sp.csr_matrix(np.array([[5 if i in (0, 1, 2) else 0 for i in range(N_ITEMS)]], dtype=np.float32))
    T = sp.csr_matrix(H.multiply(CUTOFF_DAY))
    Ux, bu = model.fold_in(H, T)
    pred = model.predict_ratings(H, T)[0]
    bias_only = model.mu + bu[0] + model.b_i
    assert np.std(pred - bias_only) > 0.05  # U . V_i varies over the items: not a bias-only model
    assert np.std(model.V @ Ux[0]) > 0.05


# ---------------------------------------------------------------------------------------------- plain HFT (method 3)
@pytest.fixture(scope="module")
def plain():
    from recsys.models.st_hft import HFT

    split, docs = synthetic()
    return HFT(K=4, docs=docs, min_df=2, n_rounds=3, lbfgs_iter=40, reg=1.0).fit(split)


def test_plain_hft_is_unweighted_static_and_without_kde(plain):
    from recsys.models.spatiotemporal import unseen_mask, zscore

    assert plain.alpha == 0 and not plain.use_time and not plain.use_geo
    c = plain.confidence(np.array([1.0, 3.0, 5.0]), plain.time_weight(np.array([0.0, 100.0, 900.0])))
    np.testing.assert_array_equal(c, np.ones(3))
    H = sp.csr_matrix(np.array([[5 if i in (20, 21, 22) else 0 for i in range(N_ITEMS)]], dtype=np.float32))
    old = sp.csr_matrix(H.multiply(CUTOFF_DAY - 1500))
    new = sp.csr_matrix(H.multiply(CUTOFF_DAY))
    # the review times change nothing and there is no spatial part: score = z(predicted stars)
    np.testing.assert_allclose(plain.score_history(H, old, CUTOFF_DAY), plain.score_history(H, new, CUTOFF_DAY))
    parts = plain.score_parts(H, new, CUTOFF_DAY)
    assert not parts.has_geo.any()
    expected = zscore(plain.predict_ratings(H, new, CUTOFF_DAY), unseen_mask(H))
    np.testing.assert_allclose(plain.score_history(H, new, CUTOFF_DAY), expected, atol=1e-5)
    assert plain.theta.max(1).mean() > 1.5 / plain.K  # the topics did not collapse


def test_fuse_matches_the_st_hft_formula(model):
    """Same pref / log_kde -> the convex combination of ST-HFT; a row without coordinates is just z(pref)."""
    from recsys.models.spatiotemporal import KDE_EPS, ScoreParts, zscore

    rng = np.random.default_rng(3)
    pref = rng.normal(size=(2, N_ITEMS)).astype(np.float32)
    log_kde = np.stack([rng.normal(-5, 3, N_ITEMS), np.full(N_ITEMS, np.log(KDE_EPS))]).astype(np.float32)
    H = sp.csr_matrix(np.array([[0, 5] + [0] * (N_ITEMS - 2), [5] + [0] * (N_ITEMS - 1)], dtype=np.float32))
    unseen = np.ones((2, N_ITEMS), dtype=bool)
    unseen[0, 1] = unseen[1, 0] = False
    parts = ScoreParts(pref, log_kde, np.exp(log_kde), np.array([True, False]))
    beta = np.array([model.beta_geo, 0.0])[:, None]
    expected = (1 - beta) * zscore(pref, unseen) + beta * zscore(log_kde, unseen)
    np.testing.assert_allclose(model.fuse(parts, H), expected, atol=1e-5)
    np.testing.assert_allclose(model.fuse(parts, H)[1], zscore(pref, unseen)[1], atol=1e-5)


def test_area_fit_level_follows_distance_in_bandwidth_units(model):
    from recsys.serving.service import RecService

    H = sp.csr_matrix(np.array([[5 if i in (0, 3, 25) else 0 for i in range(N_ITEMS)]], dtype=np.float32))
    dens = model.kde(H)[0][0]
    h = 0.15  # small bandwidth so that all three levels occur among the synthetic items
    levels = set()
    for j in range(N_ITEMS):
        area = RecService._area_fit(model.xy, j, dens, H, h)
        assert 0.0 <= area["percentile"] <= 1.0
        levels.add(area["level"])
        if area["level"] == "high":
            assert area["km_to_usual"] <= h + 0.005  # km is rounded to 2 decimals
        if area["level"] == "low":
            assert area["km_to_usual"] > 2 * h - 0.005
    assert RecService._area_fit(model.xy, 25, dens, H, 1e-9) == RecService._area_fit(model.xy, 25, dens, H, 1e-9)
    assert RecService._area_fit(model.xy, 25, dens, H, 1e-9)["km_to_usual"] == 0.0  # a liked place: 0 km
    assert RecService._area_fit(model.xy, 25, dens, H, 1e-9)["level"] == "high"  # 0 km is "high" whatever h is
    assert {"high", "low"} <= levels


def test_hft_endpoint_explains_with_topics_without_area(plain, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import db as appdb
    from backend.app import main
    from backend.app.auth import make_token
    from recsys.serving.service import RecService

    svc = _fake_service(plain.variant())
    svc = RecService(svc.split, {"HFT": plain.variant()}, svc.rest)
    monkeypatch.setattr(appdb, "DB_PATH", tmp_path / "app.db")
    appdb.init_db()
    with appdb.sqlite3.connect(appdb.DB_PATH) as con:
        con.row_factory = appdb.sqlite3.Row
        aid = appdb.create_account(con, "a@b.c", "A", "x", {})
        for i in (20, 21, 22):
            appdb.set_rating(con, aid, str(i), 5.0)
    monkeypatch.setitem(main.STATE, "svc", svc)
    client = TestClient(main.app)
    headers = {"Authorization": f"Bearer {make_token(aid)}"}

    r = client.post("/api/recommend/hft", json={"k": 6}, headers=headers)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["algorithm"] == "hft" and body["title"] == "Hybrid HFT" and len(body["items"]) == 6
    first = body["items"][0]
    assert first["topics"] and first["reasons"][0].startswith("Chủ đề") and "area_fit" not in first
    assert first["reasons"][1].startswith("Dự đoán")
