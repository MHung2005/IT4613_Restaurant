import pickle

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from recsys.data.dataset import Split
from recsys.models.mf import ALS
from recsys.models.spatiotemporal import KDE_EPS, zscore
from recsys.models.st_als import SpatioTemporalALS

N_USERS, N_ITEMS, F = 80, 30, 4
CUTOFF = pd.Timestamp("2019-07-01")
CUTOFF_DAY = (CUTOFF - pd.Timestamp("1970-01-01")).days


def synthetic():
    """Two item groups (0-14 west, 15-29 east); users like one group. Items 28 and 29 are exact duplicates."""
    rng = np.random.default_rng(0)
    lat = np.full(N_ITEMS, 39.95) + rng.normal(0, 0.002, N_ITEMS)
    lon = np.where(np.arange(N_ITEMS) < 15, -75.25, -75.10) + rng.normal(0, 0.002, N_ITEMS)
    lat[29], lon[29] = lat[28], lon[28]
    X = np.zeros((N_USERS, N_ITEMS), dtype=np.float32)
    for u in range(N_USERS):
        base = (u % 2) * 15
        X[u, base + rng.choice(15, 8, replace=False)] = 5
    X = sp.csr_matrix(X)
    T = X.copy()
    T.data[:] = CUTOFF_DAY - 10
    split = Split(fit_end=CUTOFF, target_end=pd.Timestamp("2020-01-01"), target=pd.DataFrame(),
                  users=np.arange(N_USERS).astype(str), items=np.arange(N_ITEMS).astype(str), X=X, T=T,
                  item_lat=lat, item_lon=lon)
    return split


def fitted_als(split):
    """An ALS whose item factors come from an SVD of the binary matrix (the ``implicit`` library is not needed)."""
    B = (split.X > 0).astype(np.float64).toarray()
    _, s, vt = np.linalg.svd(B, full_matrices=False)
    als = ALS(factors=F, alpha=20.0, reg=0.05)
    als.V = (vt[:F].T * np.sqrt(s[:F])).astype(np.float32)
    als.V[29] = als.V[28]  # exact duplicate -> tied scores
    return als


@pytest.fixture(scope="module")
def parts():
    split = synthetic()
    als = fitted_als(split)
    return split, als, SpatioTemporalALS(als=als, half_life_days=365.0).fit(split)


def row(items, stars=5.0):
    r = np.zeros((1, N_ITEMS), dtype=np.float32)
    r[0, items] = stars
    return sp.csr_matrix(r)


def timed(H, days):
    T = H.copy()
    T.data = np.asarray(days, dtype=np.float32)
    return T


def test_recent_interactions_outweigh_old_ones(parts):
    _, _, m = parts
    H = row([0, 15])  # one item of each group; indices are sorted: 0 then 15
    old_west = timed(H, [CUTOFF_DAY - 1500, CUTOFF_DAY])  # east is recent
    recent_east_diff = m.score_history(H, old_west, CUTOFF_DAY)[0]
    east_minus_west = recent_east_diff[16:28].mean() - recent_east_diff[1:15].mean()
    flat = m.variant(use_time=False).score_history(H, old_west, CUTOFF_DAY)[0]
    flat_diff = flat[16:28].mean() - flat[1:15].mean()
    assert east_minus_west > flat_diff + 0.5
    # the fold-in puts the recent item first: x_u is closer to y_east than to y_west
    x = m.fold_in(H, old_west, CUTOFF_DAY)[0]
    assert x @ m.V[15] > x @ m.V[0]
    # same data with the ages swapped flips the preference
    flipped = m.score_history(H, timed(H, [CUTOFF_DAY, CUTOFF_DAY - 1500]), CUTOFF_DAY)[0]
    assert flipped[1:15].mean() > flipped[16:28].mean()


def test_without_time_decay_it_is_plain_als_fold_in(parts):
    _, als, m = parts
    H = row([0, 3, 15])
    np.testing.assert_allclose(m.variant(use_time=False).fold_in(H), als.fold_in(H), atol=1e-8)


def test_kde_boosts_nearby_venues(parts):
    split, _, m = parts
    H = row([15, 16, 17])  # east
    dens = m.area_fit(H)[0]
    assert dens[18:28].mean() > 100 * dens[1:14].mean()
    assert dens.max() <= 1.0 + 1e-6
    geo = m.variant(beta_geo=0.9).score_history(H, None)[0]
    nogeo = m.variant(use_geo=False).score_history(H, None)[0]
    assert geo[18:28].mean() - geo[1:14].mean() > nogeo[18:28].mean() - nogeo[1:14].mean()


def test_z_score_fusion(parts):
    _, _, m = parts
    H = row([15, 16, 17])
    pref, log_kde = m.score_parts(H)
    assert pref.shape == log_kde.shape == (1, N_ITEMS)
    unseen = np.ones(pref.shape, dtype=bool)
    unseen[0, H.indices] = False
    expected = (1 - m.beta_geo) * zscore(pref, unseen) + m.beta_geo * zscore(log_kde, unseen)
    np.testing.assert_allclose(m.score_history(H), expected, atol=1e-5)
    np.testing.assert_allclose(log_kde, np.log(m.area_fit(H) + KDE_EPS), atol=1e-5)
    # unseen items are standardised
    z = m.variant(use_geo=False).score_history(H)[0][unseen[0]]
    assert abs(z.mean()) < 1e-5 and abs(z.std() - 1) < 1e-3
    # no history -> geo term vanishes, nothing breaks
    empty = sp.csr_matrix((1, N_ITEMS), dtype=np.float32)
    assert np.isfinite(m.score_history(empty)).all()


def test_fuse_is_convex_combination_of_z_scores(parts):
    """Same pref / log_kde -> the convex combination of the two z-scores; a row without coordinates is just z(pref)."""
    _, _, m = parts
    rng = np.random.default_rng(3)
    pref = rng.normal(size=(2, N_ITEMS)).astype(np.float32)
    log_kde = np.stack([rng.normal(-5, 3, N_ITEMS), np.full(N_ITEMS, np.log(KDE_EPS))]).astype(np.float32)
    H = sp.csr_matrix(np.array([[0, 5] + [0] * (N_ITEMS - 2), [5] + [0] * (N_ITEMS - 1)], dtype=np.float32))
    unseen = np.ones((2, N_ITEMS), dtype=bool)
    unseen[0, 1] = unseen[1, 0] = False
    beta = np.array([m.beta_geo, 0.0], dtype=np.float32)[:, None]  # row 1 has constant log-density: no coordinates
    expected = (1 - beta) * zscore(pref, unseen) + beta * zscore(log_kde, unseen)
    np.testing.assert_allclose(m.fuse(pref, log_kde, H), expected, atol=1e-5)
    np.testing.assert_allclose(m.fuse(pref, log_kde, H)[1], zscore(pref, unseen)[1], atol=1e-5)


def test_deterministic_tie_breaking(parts):
    _, _, m = parts
    H = row([15, 16, 17])
    top1, s1 = m.predict_for_user(H, k=N_ITEMS - 3)
    top2, s2 = m.predict_for_user(H, k=N_ITEMS - 3)
    np.testing.assert_array_equal(top1, top2)
    pos = {int(j): n for n, j in enumerate(top1)}
    assert s1[pos[28]] == pytest.approx(s1[pos[29]])  # duplicates tie ...
    assert pos[28] < pos[29]  # ... and the lower index wins


def test_compact_and_attach_round_trip(parts):
    split, als, m = parts
    H, T = row([15, 16, 17]), None
    before = m.score_history(H, T)
    full_size = len(pickle.dumps(m.variant()))
    lean = pickle.loads(pickle.dumps(m.variant().compact()))
    assert lean.V is None and lean.split is None
    assert len(pickle.dumps(lean)) < full_size  # the item factors are not stored twice
    lean.attach(als)
    np.testing.assert_allclose(lean.score_history(H, T), before, atol=1e-6)
    with pytest.raises(ValueError):
        lean.attach(ALS(factors=F))  # an unfitted ALS cannot be shared


def test_offline_score_uses_split_history(parts):
    split, _, m = parts
    s = m.score(np.arange(4))
    assert s.shape == (4, N_ITEMS) and np.isfinite(s).all()


def test_recommend_endpoint_end_to_end(parts, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import db as appdb
    from backend.app import main
    from backend.app.auth import make_token
    from recsys.serving.service import RecService

    split, als, m = parts
    svc = RecService.__new__(RecService)
    svc.split, svc.models = split, {"ALS": als, "STALS": m.variant()}
    svc.rest = pd.DataFrame({
        "business_id": split.items, "name": [f"R{i}" for i in range(N_ITEMS)],
        "categories": [["Pizza"] if i < 15 else ["Sushi"] for i in range(N_ITEMS)],
        "yelp_stars": 4.0, "yelp_review_count": 10, "price": 2.0, "address": "x", "city": "Philadelphia",
        "latitude": split.item_lat, "longitude": split.item_lon, "hours": None, "is_open": 1})
    svc.rpos, svc.upos, svc.user_pos = pd.Index(split.items), pd.Index(split.items), pd.Index(split.users)
    svc.item_rest_row = np.arange(N_ITEMS)
    svc.als_unit = als.V / (np.linalg.norm(als.V, axis=1, keepdims=True) + 1e-9)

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

    r = client.post("/api/recommend/st_als", json={"k": 8}, headers=headers)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["algorithm"] == "st_als" and body["n_history"] == 3 and len(body["items"]) == 8
    first = body["items"][0]
    assert first["area_fit"]["level"] in ("high", "mid", "low")
    assert any("nhân tố ẩn" in x for x in first["reasons"])  # ALS latent-space cue, in Vietnamese
    assert {c["business_id"] for c in body["items"]}.isdisjoint({"15", "16", "17"})
    assert sum(int(c["business_id"]) >= 15 for c in body["items"]) >= 6  # follows the user's neighbourhood


def test_area_fit_level_follows_distance_in_bandwidth_units(parts):
    from recsys.serving.service import RecService

    _, _, m = parts
    H = row([0, 3, 15, 28])  # liked places scattered over both areas
    dens = m.area_fit(H)[0]
    h = 0.05  # small bandwidth so that all three levels occur among the synthetic items
    levels = set()
    for j in range(N_ITEMS):
        area = RecService._area_fit(m.xy, j, dens, H, h)
        assert 0.0 <= area["percentile"] <= 1.0
        levels.add(area["level"])
        if area["level"] == "high":
            assert area["km_to_usual"] <= h + 0.005  # km is rounded to 2 decimals
        if area["level"] == "low":
            assert area["km_to_usual"] > 2 * h - 0.005
    assert RecService._area_fit(m.xy, 29, dens, H, h)["level"] == "high"  # duplicate of liked item 28: 0 km
    assert RecService._area_fit(m.xy, 29, dens, H, h)["km_to_usual"] == 0.0
    assert {"high", "low"} <= levels
    far = RecService._area_fit(m.xy, 29, dens, H, 1e-9)  # still 0 km => "high" whatever h is
    assert far["level"] == "high"


def test_web_rating_does_not_age_yelp_history(parts):
    """Demo user: old Yelp history + one web rating given 'today' must not drown the Yelp reviews."""
    from recsys.serving.service import RecService, _iso_to_days

    split, _, m = parts
    svc = RecService.__new__(RecService)
    svc.split, svc.upos, svc.user_pos = split, pd.Index(split.items), pd.Index(split.users)
    web = [("20", 5.0, "2026-11-15T10:00:00+00:00")]  # user "0" liked items 0-14 only
    H0, T0, ref0 = svc.history_timed([], "0")
    H1, T1, ref1 = svc.history_timed(web, "0")
    assert H1.nnz == H0.nnz + 1 and ref0 == ref1 == CUTOFF_DAY
    assert T1.data.max() <= CUTOFF_DAY  # the web rating is capped at the cutoff day
    yelp = np.isin(H1.indices, H0.indices)
    w_without = m.time_weight(ref0 - T0.data)
    np.testing.assert_allclose(m.time_weight(ref1 - T1.data[yelp]), w_without)
    # the old behaviour (reference = newest rating = 2026) would make the Yelp weights vanish
    assert m.time_weight(_iso_to_days(web[0][2]) - T0.data).max() < 0.02
    # the KDE sees the same Yelp weights, so the result with the web rating stays close to the one without
    d0, d1 = m.area_fit(H0, T0, ref0)[0], m.area_fit(H1, T1, ref1)[0]
    assert np.corrcoef(d0, d1)[0, 1] > 0.9
    # a guest without Yelp history keeps real times and no fixed reference
    assert svc.history_timed(web, None)[2] is None
