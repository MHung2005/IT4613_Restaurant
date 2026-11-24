import json

import numpy as np
import pandas as pd
import pytest

from recsys.models.kb import Constraint, Context, KnowledgeBase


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



def test_category_vectors_cosine_of_category_sets():
    from recsys.models.kb import category_vectors

    V = category_vectors([["Pizza", "Italian"], ["Pizza"], ["Sushi"], []])
    sim = (V @ V[0].T).toarray().ravel()
    assert sim[0] == pytest.approx(1.0)
    assert sim[1] == pytest.approx(1 / np.sqrt(2))  # one shared category out of 2 and 1
    assert sim[2] == 0 and sim[3] == 0  # nothing shared; an empty list gives a zero row, not NaN


def test_category_vectors_do_not_depend_on_the_hash_seed():
    """Set iteration order of strings changes with PYTHONHASHSEED; the vectors (and the ILD metric) must not."""
    import os
    import subprocess
    import sys

    code = ("import hashlib, numpy as np; from recsys.models.kb import category_vectors; "
            "cats = [['Pizza', 'Bars', 'Italian', 'Wine'], ['Thai', 'Bars', 'Noodles'], ['Italian', 'Pizza'], "
            "['Wine', 'Noodles', 'Thai', 'Sushi', 'Bars']]; "
            "V = category_vectors(cats).toarray(); print(hashlib.md5((V @ V.T).tobytes() + V.tobytes()).hexdigest())")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = {subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True,
                          env={**os.environ, "PYTHONHASHSEED": str(seed)}).stdout for seed in (1, 2, 3, 4)}
    assert len(out) == 1
