"""Serving of MVNR / ST-MVNR in ``RecService`` (Step 6.3): synthetic split, synthetic artifacts, no real data.

The service is built bare (``RecService.__new__``) over a synthetic restaurants table whose row order differs from the
CF item order and which holds restaurants outside the CF universe, so that index-space mix-ups would show.
"""

import dataclasses
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_mvnr_serving import N_ITEMS, NAN_COORDS, fit_mvnr, fit_st, make_features, make_split

from recsys.models.base import haversine_km
from recsys.models.knn import ItemKNN
from recsys.models.spatiotemporal import day_of
from recsys.serving.service import ALGORITHMS, MVNR_ARTIFACT, RecService, Request

ROOT = Path(__file__).resolve().parents[1]
FIT_END = pd.Timestamp("2019-07-01")  # after every synthetic review day (18000-18059)
REQ = Request(39.95, -75.16, None)
EPOCH = pd.Timestamp("1970-01-01")


def day(ts: str) -> float:
    return (pd.Timestamp(ts) - EPOCH).total_seconds() / 86400.0


def build_service(split, models: dict, closed: tuple[str, ...] = ()) -> RecService:
    """A RecService with just what ``recommend`` / ``history_timed`` / ``card`` use."""
    rng = np.random.default_rng(0)
    ids = np.array(list(split.items) + ["x0", "x1", "x2"])
    ids = ids[rng.permutation(len(ids))]  # other row order than the CF columns, plus non-CF restaurants
    lat, lon = dict(zip(split.items, split.item_lat, strict=True)), dict(zip(split.items, split.item_lon, strict=True))
    rest = pd.DataFrame({
        "business_id": ids, "name": [f"Quán {b}" for b in ids], "categories": [["Pizza", "Cafe"]] * len(ids),
        "yelp_stars": 4.0, "yelp_review_count": 10, "price": np.nan, "address": "1 Main St", "city": "Philadelphia",
        "latitude": [lat.get(b, 39.95) for b in ids], "longitude": [lon.get(b, -75.16) for b in ids],
        "hours": [None] * len(ids), "is_open": [b not in closed for b in ids]})
    svc = RecService.__new__(RecService)
    svc.split, svc.models, svc.rest = split, models, rest
    svc.rpos, svc.upos, svc.user_pos = pd.Index(rest.business_id), pd.Index(split.items), pd.Index(split.users)
    svc.item_rest_row = svc.rpos.get_indexer(split.items)
    return svc


@pytest.fixture(scope="module")
def artifact_dir(tmp_path_factory):
    """A synthetic ``mvnr.pkl`` written the way the (later) build step will: a dict of compacted models."""
    split = make_split()
    feats = make_features(split)
    path = tmp_path_factory.mktemp("serving")
    models = {"MVNR": fit_mvnr(split, feats).compact(), "STMVNR": fit_st(split, feats).compact()}
    (path / MVNR_ARTIFACT).write_bytes(pickle.dumps(models, protocol=pickle.HIGHEST_PROTOCOL))
    return path


@pytest.fixture(scope="module")
def split():
    s = make_split()
    s.fit_end = FIT_END
    return s


@pytest.fixture(scope="module")
def svc(split, artifact_dir) -> RecService:
    service = build_service(split, {"ItemKNN": ItemKNN(k=10, shrink=1.0).fit(split)})
    service._load_mvnr(artifact_dir)
    return service


class RankSpy:
    """Records what the service hands to ``model.rank`` and forwards the call."""

    def __init__(self, model, monkeypatch):
        self.calls, self.original = [], model.rank
        monkeypatch.setattr(model, "rank", self)

    def __call__(self, H, T=None, **kw):
        self.calls.append({"H": H.copy(), "T": None if T is None else T.copy(), **kw})
        return self.original(H, T, **kw)


def eligible(svc: RecService, H, max_km=None, closed=()) -> np.ndarray:
    """Independent eligibility mask over the CF columns, built by business_id (not through ``item_rest_row``)."""
    is_open = svc.rest.set_index("business_id").is_open.reindex(svc.split.items).to_numpy(dtype=bool)
    ok = is_open & ~np.isin(svc.split.items, list(closed))
    ok[H.indices] = False
    if max_km:
        ok &= haversine_km(REQ.lat, REQ.lon, svc.split.item_lat, svc.split.item_lon) <= max_km
    return ok


def ids_of(result) -> list[str]:
    return [c["business_id"] for c in result["items"]]


def web_only(svc, n=5):
    """Web ratings of an account without Yelp history: (ratings, H, T, t_ref) from the real ``history_timed``."""
    ratings = [(svc.split.items[i], float(1 + (i * 3) % 5), f"2019-0{2 + i % 4}-1{i}T12:00:00") for i in range(n)]
    H, T, t_ref = svc.history_timed(ratings)
    return ratings, H, T, t_ref


# ---- registration and optional loading ------------------------------------------------------------------------

def test_algorithm_registration_keeps_the_existing_entries_and_adds_the_neural_ones():
    assert {k: (v["model"], v.get("timed", False)) for k, v in ALGORITHMS.items() if k not in ("mvnr", "st_mvnr")} \
        == {"cf_basic": ("ItemKNN", False), "cf_advanced": ("ALS", False), "content": ("Content", False),
            "st_als": ("STALS", True), "st_lightgcn": ("STLightGCN", True)}
    for key, model in (("mvnr", "MVNR"), ("st_mvnr", "STMVNR")):
        info = ALGORITHMS[key]
        assert (info["model"], info["timed"], info["neural"]) == (model, True, True)  # timed: main.py sends T and t_ref
        assert isinstance(info["title"], str) and len(info["title"]) > 5
        assert all(isinstance(info[f], str) and len(info[f]) > 40 for f in ("method", "description"))
    assert not any(v.get("neural") for k, v in ALGORITHMS.items() if k not in ("mvnr", "st_mvnr"))


def test_without_the_artifact_existing_algorithms_work_and_the_neural_models_are_absent(split, tmp_path):
    service = build_service(split, {"ItemKNN": ItemKNN(k=10, shrink=1.0).fit(split)})
    service._load_mvnr(tmp_path)  # no mvnr.pkl
    assert set(service.models) == {"ItemKNN"}  # main.py turns this into the existing 503 for mvnr / st_mvnr
    H = service.history([(split.items[0], 5.0), (split.items[1], 4.0)])
    out = service.recommend("cf_basic", H, REQ, k=5)
    scores = service.models["ItemKNN"].score_history(H)[0]
    mask = eligible(service, H)
    expected = np.flatnonzero(mask)[np.argsort(-scores[mask], kind="stable")[:5]]  # the pre-existing rule
    assert ids_of(out) == list(split.items[expected]) and out["n_history"] == 2
    assert all(c["reasons"] for c in out["items"]) and "skipped" not in out


def test_the_artifact_is_attached_to_the_service_split_and_scores(svc, split):
    assert {"ItemKNN", "MVNR", "STMVNR"} == set(svc.models)
    for name in ("MVNR", "STMVNR"):
        model = svc.models[name]
        assert model.split is svc.split and model.net is not None and not model.net.training
        assert model.score(np.arange(3)).shape == (3, split.n_items)


def test_a_malformed_artifact_or_a_mismatched_one_is_rejected(split, tmp_path, artifact_dir):
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / MVNR_ARTIFACT).write_bytes(pickle.dumps({"MVNR": object()}))
    with pytest.raises(ValueError, match="dict"):
        build_service(split, {})._load_mvnr(bad)
    other = make_split()
    other.items = np.array([f"j{k:02d}" for k in range(N_ITEMS)])
    with pytest.raises(ValueError, match="items differ"):
        build_service(other, {})._load_mvnr(artifact_dir)  # artifact fitted on other CF items


def run_python(code: str, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-c", code, *args], cwd=ROOT, env=env, capture_output=True, text=True,
                          timeout=300)


def test_importing_the_service_does_not_import_torch():
    r = run_python("import sys; import recsys.serving.service; assert 'torch' not in sys.modules, 'torch imported'")
    assert r.returncode == 0, r.stderr


def test_without_pytorch_the_service_still_loads_and_skips_the_artifact(artifact_dir, tmp_path):
    code = ("import sys, pathlib, importlib.abc\n"
            "class NoTorch(importlib.abc.MetaPathFinder):  # behaves like a missing package\n"
            "    def find_spec(self, name, path, target=None):\n"
            "        if name == 'torch' or name.startswith('torch.'):\n"
            "            raise ModuleNotFoundError(\"No module named 'torch'\", name='torch')\n"
            "sys.meta_path.insert(0, NoTorch())\n"
            "import recsys.serving.service as s\n"
            "svc = s.RecService.__new__(s.RecService); svc.models = {'ItemKNN': object()}\n"
            "svc._load_mvnr(pathlib.Path(sys.argv[1]))\n"
            "assert set(svc.models) == {'ItemKNN'}, svc.models\n"
            "print('ok')\n")
    absent = run_python(code, str(tmp_path))  # no artifact: silently nothing
    assert absent.returncode == 0 and "ok" in absent.stdout and "PyTorch" not in absent.stderr, absent.stderr
    present = run_python(code, str(artifact_dir))  # artifact but no torch: skipped with a warning, no crash
    assert present.returncode == 0 and "ok" in present.stdout, present.stderr
    assert "PyTorch" in present.stderr and MVNR_ARTIFACT in present.stderr


# ---- the neural branch -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("algo", ["mvnr", "st_mvnr"])
def test_cards_carry_the_actual_predictions_and_match_pair_predictions(svc, split, algo):
    model = svc.models[ALGORITHMS[algo]["model"]]
    yelp = split.users[3]
    H, T, t_ref = svc.history_timed([], yelp)
    out = svc.recommend(algo, H, REQ, k=5, yelp_user_id=yelp, T=T, t_ref=t_ref)
    assert out["algorithm"] == algo and len(out["items"]) == 5 and out["n_history"] == H.nnz == out["n_history_used"]
    assert out["skipped"] == {"undated": 0, "non_integer_stars": 0, "after_reference": 0}
    scores = np.array([c["score"] for c in out["items"]])
    assert ((scores > 0) & (scores < 1)).all()  # y_hat: never the "+1" ranking value
    assert (np.diff(scores) <= 0).all()
    cols = svc.upos.get_indexer(ids_of(out))
    assert (cols >= 0).all() and eligible(svc, H)[cols].all()
    np.testing.assert_allclose([c["predicted_rating"] for c in out["items"]], np.clip(5 * scores, 1, 5))
    exact = model.predict_ratings(np.full(5, 3), cols)  # the exact (user, item) prediction on the same history
    np.testing.assert_allclose([c["predicted_rating"] for c in out["items"]], exact, atol=1e-4)
    for c in out["items"]:
        assert c["reasons"] == [f"Điểm dự đoán {c['predicted_rating']:.1f}★ (ŷ = {c['score']:.2f})"]
        assert {"business_id", "name", "categories", "score", "reasons", "hit", "distance_km"} <= set(c)


def test_st_mvnr_filters_before_tier_1(svc, split, monkeypatch):
    model = svc.models["STMVNR"]
    yelp = split.users[3]
    H, T, t_ref = svc.history_timed([], yelp)
    first = svc.recommend("st_mvnr", H, REQ, k=5, yelp_user_id=yelp, T=T, t_ref=t_ref)  # m = 5, k = 5
    assert len(first["items"]) == 5
    closed = tuple(ids_of(first))  # close exactly the restaurants the unfiltered tier 2 returned
    svc2 = build_service(split, svc.models, closed=closed)
    spy = RankSpy(model, monkeypatch)
    second = svc2.recommend("st_mvnr", H, REQ, k=5, yelp_user_id=yelp, T=T, t_ref=t_ref)
    assert len(second["items"]) == 5  # filtering after tier 1 would leave nothing: M=5 were all closed
    assert not set(ids_of(second)) & set(closed)
    assert eligible(svc2, H, closed=closed)[svc2.upos.get_indexer(ids_of(second))].all()
    exclude = spy.calls[0]["exclude"]
    assert exclude[svc2.upos.get_indexer(closed)].all() and exclude[H.indices].all()  # closed and seen, before tier 1
    assert spy.calls[0]["k"] == 5 and spy.calls[0]["m"] == 5

    near = haversine_km(REQ.lat, REQ.lon, split.item_lat, split.item_lon)
    radius = float(np.nanmedian(near))  # about half of the restaurants are farther away
    far = svc.recommend("st_mvnr", H, REQ, k=5, max_km=radius, yelp_user_id=yelp, T=T, t_ref=t_ref)
    cols = svc.upos.get_indexer(ids_of(far))
    assert len(cols) == 5 and (near[cols] <= radius).all()
    assert np.isnan(near[list(NAN_COORDS)]).all() and not set(NAN_COORDS) & set(cols)  # unknown location: excluded
    assert spy.calls[-1]["exclude"][~(near <= radius)].all()


def test_tier_1_widens_to_k_when_k_exceeds_m(svc, split, monkeypatch):
    spy = RankSpy(svc.models["STMVNR"], monkeypatch)
    H, T, t_ref = svc.history_timed([], split.users[3])
    out = svc.recommend("st_mvnr", H, REQ, k=8, yelp_user_id=split.users[3], T=T, t_ref=t_ref)
    assert len(out["items"]) == 8 and spy.calls[0]["m"] == 8  # max(model m = 5, k)
    with pytest.raises(ValueError, match="review time"):
        svc.recommend("st_mvnr", H, REQ, k=5, yelp_user_id=split.users[3], T=None)


@pytest.mark.parametrize("algo", ["mvnr", "st_mvnr"])
def test_history_and_timestamps_reach_the_model_unchanged_for_a_yelp_account(svc, split, monkeypatch, algo):
    model = svc.models[ALGORITHMS[algo]["model"]]
    spy = RankSpy(model, monkeypatch)
    yelp, u = split.users[3], 3
    extra = [i for i in range(split.n_items) if split.X[u, i] == 0][0]
    ratings = [(split.items[extra], 4.0, "2026-05-01T10:00:00")]  # a rating given today by a Yelp-history account
    H, T, t_ref = svc.history_timed(ratings, yelp)
    assert t_ref == day_of(FIT_END)
    svc.recommend(algo, H, REQ, k=3, yelp_user_id=yelp, T=T, t_ref=t_ref)
    call = spy.calls[0]
    assert np.isfinite(call["T"].data).all() and call["t_ref"] == t_ref
    assert call["H"].nnz == split.X[u].nnz + 1 and call["T"].nnz == call["H"].nnz
    np.testing.assert_array_equal(call["H"].indices, H.indices)  # CF columns in the model's index space
    assert call["T"].data.max() == np.float32(t_ref)  # the web rating is capped at the reference day, not later
    Y = call["T"][0, np.setdiff1d(split.X[u].indices, [extra])].toarray().ravel()
    np.testing.assert_array_equal(np.sort(Y), np.sort(split.T[u].data))  # the Yelp review days are the split's own


@pytest.mark.parametrize("algo", ["mvnr", "st_mvnr"])
def test_web_only_accounts_use_the_newest_valid_rating_day_as_reference(svc, monkeypatch, algo):
    spy = RankSpy(svc.models[ALGORITHMS[algo]["model"]], monkeypatch)
    ratings, H, T, t_ref = web_only(svc)
    assert t_ref is None  # history_timed leaves it to the model layer
    out = svc.recommend(algo, H, REQ, k=4, T=T, t_ref=None)
    newest = max(day(r[2]) for r in ratings)
    assert spy.calls[0]["t_ref"] == pytest.approx(newest, abs=5e-3) and len(out["items"]) == 4  # float32 days
    expected = [day(r[2]) for r in ratings]
    np.testing.assert_allclose(np.sort(spy.calls[0]["T"].data), np.sort(expected), atol=2e-3)  # float32 day numbers
    assert out["n_history_used"] == len(ratings) and not any(out["skipped"].values())


@pytest.mark.parametrize("algo", ["mvnr", "st_mvnr"])
def test_missing_malformed_dates_and_fractional_stars_never_reach_the_model(svc, monkeypatch, algo):
    spy = RankSpy(svc.models[ALGORITHMS[algo]["model"]], monkeypatch)
    items = svc.split.items
    ratings = [(items[0], 5.0, "2019-02-10T12:00:00"), (items[1], 2.0, "2019-03-01T08:00:00"),
               (items[4], 4.0, "not a date"), (items[5], 3.0, None), (items[6], 3.5, "2019-04-01T08:00:00")]
    H, T, _ = svc.history_timed(ratings)
    assert np.isnan(T.data).sum() == 2  # the real history_timed does produce NaN days for the bad ones
    out = svc.recommend(algo, H, REQ, k=4, T=T)
    call = spy.calls[0]
    assert np.isfinite(call["T"].data).all() and call["H"].nnz == 2 and call["T"].nnz == 2
    assert set(call["H"].indices) == set(svc.upos.get_indexer(items[[0, 1]]))
    assert np.isin(call["H"].data, [1, 2, 3, 4, 5]).all()
    assert out["skipped"] == {"undated": 2, "non_integer_stars": 1, "after_reference": 0}
    assert out["n_history"] == 5 and out["n_history_used"] == 2
    assert not set(ids_of(out)) & set(items[[0, 1, 4, 5, 6]])  # unusable ratings still count as seen
    H2, T2, _ = svc.history_timed([(items[0], 5.0, "x"), (items[1], 2.5, "2019-03-01T00:00:00")])
    empty = svc.recommend(algo, H2, REQ, k=4, T=T2)
    assert empty["items"] == [] and empty["n_history_used"] == 0 and len(spy.calls) == 1  # no model call at all


@pytest.mark.parametrize("algo", ["mvnr", "st_mvnr"])
def test_ratings_after_an_explicit_reference_day_are_dropped_not_clamped(svc, monkeypatch, algo):
    spy = RankSpy(svc.models[ALGORITHMS[algo]["model"]], monkeypatch)
    ratings, H, T, _ = web_only(svc, n=5)
    cut = day("2019-04-01")
    days = sorted(day(r[2]) for r in ratings)
    n_late = sum(d > cut for d in days)
    assert 0 < n_late < len(days)
    out = svc.recommend(algo, H, REQ, k=3, T=T, t_ref=cut)
    call = spy.calls[0]
    assert call["t_ref"] == cut and (call["T"].data <= np.float32(cut)).all()
    assert out["skipped"]["after_reference"] == n_late and out["n_history_used"] == len(days) - n_late
    assert out["n_history"] == len(days)
    late_items = {r[0] for r in ratings if day(r[2]) > cut}
    assert not late_items & set(ids_of(out))  # dropped as evidence, still seen


def test_mvnr_picks_the_most_recent_history_by_time_through_the_service(svc, monkeypatch):
    model = svc.models["MVNR"]
    assert model.params["max_len"] == 6
    items = svc.split.items
    ratings = [(items[i], float(1 + i % 5), f"2019-0{1 + i // 2}-{10 + i}T00:00:00") for i in range(8)]  # i=7 newest
    H, T, _ = svc.history_timed(ratings)
    spy = RankSpy(model, monkeypatch)
    out = svc.recommend("mvnr", H, REQ, k=4, T=T)
    assert spy.calls[0]["H"].nnz == 8  # the service passes everything; the model cuts to the latest 6 by time
    newest = ratings[2:]  # the six most recent
    H6, T6, _ = svc.history_timed(newest)
    exclude = spy.calls[0]["exclude"]
    direct = model.rank(H6, T6, k=4, exclude=exclude)
    assert ids_of(out) == list(items[direct.items[0]])
    np.testing.assert_allclose([c["score"] for c in out["items"]], direct.scores[0])


@pytest.mark.parametrize("algo", ["mvnr", "st_mvnr"])
def test_hit_flags_and_empty_history_follow_the_existing_conventions(svc, split, algo):
    liked = [i for i in range(split.n_items) if split.X[3, i] == 0][:2]
    t = pd.DataFrame({"uidx": [3, 3], "iidx": liked, "stars": [5.0, 2.0]})
    svc_hit = build_service(dataclasses.replace(split, target=t), svc.models)
    H, T, t_ref = svc_hit.history_timed([], split.users[3])
    out = svc_hit.recommend(algo, H, REQ, k=split.n_items - H.nnz, yelp_user_id=split.users[3], T=T, t_ref=t_ref)
    flags = {c["business_id"]: c["hit"] for c in out["items"]}
    assert flags[split.items[liked[0]]] == "liked" and flags[split.items[liked[1]]] == "visited"
    assert out["hits"] == 1 and out["n_future_likes"] == 1
    H0, T0, _ = svc.history_timed([])
    none = svc.recommend(algo, H0, REQ, k=5, T=T0)
    assert none["items"] == [] and none["n_history"] == 0 and "skipped" not in none  # the shared early return
