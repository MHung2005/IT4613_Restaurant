import json

import numpy as np
import pandas as pd

from recsys.models.kb import Constraint, Context, KnowledgeBase
from recsys.models.session import SKNN, Markov, build_sessions


def _restaurants():
    open_all = json.dumps([[600, 1320]] * 7)
    rows = [
        # id, lat, lon, price, stars, categories, outdoor, hours
        ("a", 39.950, -75.160, 1, 4.5, ["Thai"], True, open_all),
        ("b", 39.951, -75.161, 2, 4.0, ["Thai", "Noodles"], None, open_all),
        ("c", 39.990, -75.100, 1, 3.5, ["Pizza"], False, None),
        ("d", 39.952, -75.159, 3, 5.0, ["Italian"], True, open_all),
    ]
    df = pd.DataFrame(rows, columns=["business_id", "latitude", "longitude", "price", "yelp_stars", "categories",
                                     "outdoor_seating", "hours_json"])
    df["yelp_review_count"] = [100, 50, 10, 200]
    df["is_open"] = True
    return df


CTX = Context(lat=39.950, lon=-75.160, weekday=0, minute=19 * 60)


def test_required_unknown_fails_but_optional_does_not():
    kb = KnowledgeBase(_restaurants())
    req = kb.filter_mask([Constraint("outdoor_seating", True, required=True)], CTX)
    assert req.tolist() == [True, False, False, True]  # b is unknown -> fails a required constraint
    opt = kb.filter_mask([Constraint("outdoor_seating", True, required=False)], CTX)
    assert opt.all()


def test_relaxation_finds_minimal_sets():
    kb = KnowledgeBase(_restaurants())
    cons = [Constraint("categories", ["Thai"]), Constraint("price_max", 1), Constraint("radius_km", 0.5)]
    assert kb.filter_mask(cons, CTX).sum() == 1  # only "a"
    rel = kb.relaxations(cons, CTX, min_results=2)
    removed = [set(r.remove) for r in rel if r.remove]
    assert {"price_max"} in removed  # dropping the price cap alone yields a and b
    assert not any(s > {"price_max"} for s in removed)  # no superset of a found diagnosis is reported


def test_open_now_and_critique_cheaper():
    kb = KnowledgeBase(_restaurants())
    s = kb.evaluate(Constraint("open_now", True), CTX)
    assert s[0] == 1.0 and np.isnan(s[2])
    res = kb.critique("d", "cheaper", [], CTX)
    assert {it["business_id"] for it in res["items"]} == {"a", "b", "c"}


def test_sessions_and_session_models():
    df = pd.DataFrame({"user_id": ["u"] * 4 + ["v"] * 3, "iidx": [0, 1, 2, 3, 0, 1, 4],
                       "date": pd.to_datetime(["2019-01-01 10:00", "2019-01-01 10:05", "2019-01-01 11:00",
                                               "2019-03-01 00:00", "2019-02-01 00:00", "2019-02-01 00:01",
                                               "2019-02-01 00:02"])})
    sessions = build_sessions(df, gap_days=1.0)
    assert [s.tolist() for s in sessions] == [[0, 1, 2], [0, 1, 4]]
    sknn = SKNN(k=10).fit(sessions, 5)
    scores = sknn.score_session(np.array([0, 1]))
    assert scores[2] > 0 and scores[4] > 0 and scores[3] < 1e-3
    mk = Markov().fit(sessions, 5)
    assert np.argmax(mk.score_sessions([np.array([0])])[0]) == 1
