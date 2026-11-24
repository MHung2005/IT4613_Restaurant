"""Hybrid serving: knowledge-based constraints filter / boost, the history-based model ranks."""

import json

import numpy as np
import pandas as pd
import pytest

from recsys.models.kb import Constraint
from recsys.models.st_als import SpatioTemporalALS
from recsys.serving.service import MIN_RESULTS, RecService, Request
from tests.test_st_als import CUTOFF_DAY, N_ITEMS, F, item_factors, row, synthetic, timed

OPEN_ALL = json.dumps([[0, 1440]] * 7)
HISTORY = [15, 16, 17]  # east / sushi


def _rest(split) -> pd.DataFrame:
    """CF items 0-14 pizza (west), 15-29 sushi (east); price 1-3 by item; delivery True / False / unknown.

    Row 0 is a cheap sushi place outside the CF universe, so restaurants-table rows and CF columns differ by one: a
    mix-up of the two index spaces shifts every attribute."""
    ids = ["outside", *split.items]
    i = np.arange(N_ITEMS)
    return pd.DataFrame({
        "business_id": ids, "name": [f"R{x}" for x in ids],
        "categories": [["Sushi"]] + [["Pizza"] if k < 15 else ["Sushi"] for k in i],
        "yelp_stars": 4.0, "yelp_review_count": 10,
        "price": [1.0] + [float(k % 3 + 1) for k in i],
        "delivery": [True] + [True if k % 2 == 0 else None if k % 3 == 0 else False for k in i],
        "address": "x", "city": "Philadelphia",
        "latitude": np.r_[split.item_lat[20], split.item_lat], "longitude": np.r_[split.item_lon[20], split.item_lon],
        "hours": None, "hours_json": [OPEN_ALL] + [OPEN_ALL if k < 25 else None for k in i], "is_open": True})


@pytest.fixture(scope="module")
def svc():
    split = synthetic()
    m = SpatioTemporalALS(factors=F, alpha=20.0, reg=0.05, half_life_days=365.0,
                          item_factors=item_factors(split)).fit(split)
    return RecService(split, {"STALS": m}, _rest(split))


@pytest.fixture(scope="module")
def H():
    return row(HISTORY)


def _rec(svc, H, constraints=None, k=30, **kw):
    T = timed(H, [CUTOFF_DAY] * H.nnz)
    return svc.recommend("st_als", H, Request(), k=k, T=T, t_ref=CUTOFF_DAY, constraints=constraints, **kw)


def _ids(out):
    return [c["business_id"] for c in out["items"]]


def test_without_constraints_it_is_the_plain_model(svc, H):
    out = _rec(svc, H)
    assert out["n_candidates"] == N_ITEMS - len(HISTORY) and out["relaxations"] == []
    assert "outside" not in _ids(out)  # outside the CF universe: the model cannot score it
    assert set(_ids(out)).isdisjoint(map(str, HISTORY))


def test_required_constraints_filter_without_reordering(svc, H):
    plain = _ids(_rec(svc, H))
    out = _rec(svc, H, [Constraint("categories", ["Pizza"]), Constraint("price_max", 2)])
    ids = _ids(out)
    want = [str(j) for j in range(15) if j % 3 + 1 <= 2]
    assert sorted(ids, key=int) == want and out["n_candidates"] == len(want)
    # fuse() z-scores the whole universe before filtering: the filter keeps the model's order
    assert ids == [x for x in plain if x in set(want)]
    assert out["constraints"][0] == {"key": "categories", "label": "loại món: Pizza", "required": True}


def test_unknown_attribute_fails_required_but_not_optional(svc, H):
    must = _ids(_rec(svc, H, [Constraint("delivery", True)]))
    assert must and all(int(x) % 2 == 0 for x in must)  # False and unknown (None) are both filtered out
    want = _rec(svc, H, [Constraint("delivery", True, required=False)])
    assert want["n_candidates"] == N_ITEMS - len(HISTORY)  # optional: nothing is filtered


def test_optional_constraint_boosts_and_explains(svc, H):
    plain = _rec(svc, H, k=N_ITEMS)
    boosted = _rec(svc, H, [Constraint("delivery", True, required=False)], k=N_ITEMS)
    p = {c["business_id"]: c["score"] for c in plain["items"]}
    for c in boosted["items"]:
        j = int(c["business_id"])
        share = 1.0 if j % 2 == 0 else 0.5 if j % 3 == 0 else 0.0  # unknown = half credit
        assert c["score"] == pytest.approx(p[c["business_id"]] + 0.5 * share, abs=1e-5)
        assert any(r.startswith("Hợp ưu tiên 1/1") for r in c["reasons"]) == (share == 1.0)


def test_open_now_uses_the_request_time(svc, H):
    ids = _ids(_rec(svc, H, [Constraint("open_now", True)]))
    assert ids and all(int(x) < 25 for x in ids)  # 25-29 have unknown hours


def test_max_km_is_a_required_radius_and_relaxations_count_cf_candidates_only(svc, H):
    east = svc.split.item_lat[20], svc.split.item_lon[20]
    req = Request(*east)
    T = timed(H, [CUTOFF_DAY] * H.nnz)
    out = svc.recommend("st_als", H, req, k=30, max_km=0.5, T=T, t_ref=CUTOFF_DAY,
                        constraints=[Constraint("categories", ["Sushi"]), Constraint("price_max", 1)])
    assert out["constraints"][-1] == {"key": "radius_km", "label": "trong bán kính 0.5 km", "required": True}
    # cheap ($) sushi of the CF universe: 18, 21, 24, 27 (15 is in the history); "outside" is never a candidate
    assert set(_ids(out)) <= {"18", "21", "24", "27"} and out["n_candidates"] == len(out["items"]) < MIN_RESULTS
    assert out["relaxations"]
    for r in out["relaxations"]:
        # counted over the CF universe minus the history: dropping price leaves at most the 12 unrated sushi places
        assert r["n_results"] <= 12 if r["remove"] == ["price_max"] else r["n_results"] <= N_ITEMS - len(HISTORY)


def test_relaxation_when_nothing_matches(svc, H):
    out = _rec(svc, H, [Constraint("categories", ["Pizza"]), Constraint("open_now", True),
                        Constraint("price_max", 1), Constraint("delivery", True)])
    assert out["n_candidates"] < MIN_RESULTS and out["relaxations"]
    assert all(r["text"] for r in out["relaxations"])


def test_endpoint_passes_constraints_and_rejects_bad_ones(svc, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import db as appdb
    from backend.app import main
    from backend.app.auth import make_token

    monkeypatch.setattr(appdb, "DB_PATH", tmp_path / "app.db")
    appdb.init_db()
    with appdb.sqlite3.connect(appdb.DB_PATH) as con:
        con.row_factory = appdb.sqlite3.Row
        aid = appdb.create_account(con, "a@b.c", "A", "x", {})
        for i in HISTORY:
            appdb.set_rating(con, aid, str(i), 5.0)
    monkeypatch.setitem(main.STATE, "svc", svc)
    client = TestClient(main.app)
    headers = {"Authorization": f"Bearer {make_token(aid)}"}

    body = {"k": 10, "when": "2019-06-03T12:00",
            "constraints": [{"key": "categories", "value": ["Pizza"]},
                            {"key": "delivery", "value": True, "required": False}]}
    r = client.post("/api/recommend/st_als", json=body, headers=headers)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["items"] and all(int(c["business_id"]) < 15 for c in out["items"])
    assert out["n_candidates"] == 15 and [c["required"] for c in out["constraints"]] == [True, False]

    bad = {"constraints": [{"key": "no_such_key"}]}
    assert client.post("/api/recommend/st_als", json=bad, headers=headers).status_code == 400
