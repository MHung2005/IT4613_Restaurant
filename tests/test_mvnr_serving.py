"""Serialization of MVNR / ST-MVNR (Step 6.1): compact() -> pickle -> attach() gives identical predictions.

Synthetic data only. The compacted payload must hold plain NumPy arrays and ordinary data: no torch module, tensor,
optimiser, feature object or split.
"""

import io
import pickle

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

from recsys.data.dataset import Split
from recsys.data.mvnr_features import ItemFeatures, TextManifest
from recsys.models.mvnr import MVNR, STMVNR
from recsys.models.mvnr_net import MVNRNet, STMVNRConfig, STMVNRNet

N_USERS, N_ITEMS, HALF = 30, 24, 12
FIT_END = pd.Timestamp("2019-01-01")
SMALL = dict(d=16, heads=4, dropout=0.0, batch_size=64, max_len=6, k=3, lr=1e-2, l2=0.0, epochs=3)
NAN_COORDS = (2, 17)


def make_split(seed: int = 0) -> Split:
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(N_USERS):
        g = u % 2
        own, other = np.arange(HALF) + g * HALF, np.arange(HALF) + (1 - g) * HALF
        items = np.concatenate([rng.choice(own, 8, replace=False), rng.choice(other, 2, replace=False)])
        stars = np.concatenate([rng.integers(4, 6, 8), rng.integers(1, 3, 2)])
        days = 18000 + rng.integers(0, 60, 10)
        rows += [(u, int(i), int(s), int(d)) for i, s, d in zip(items, stars, days, strict=True)]
    u, i, s, t = (np.array(c) for c in zip(*rows, strict=True))
    X = sp.csr_matrix((s.astype(np.float32), (u, i)), shape=(N_USERS, N_ITEMS))
    T = sp.csr_matrix((t.astype(np.float32), (u, i)), shape=(N_USERS, N_ITEMS))
    lat = 39.95 + 0.002 * rng.random(N_ITEMS) + 0.05 * (np.arange(N_ITEMS) >= HALF)
    lon = -75.16 + 0.002 * rng.random(N_ITEMS)
    lat[list(NAN_COORDS)] = np.nan  # unknown locations must survive the round trip
    return Split(fit_end=FIT_END, target_end=pd.Timestamp("2019-07-01"),
                 target=pd.DataFrame(columns=["uidx", "iidx", "stars"]), users=np.arange(N_USERS).astype(str),
                 items=np.array([f"i{k:02d}" for k in range(N_ITEMS)]), X=X, T=T, item_lat=lat, item_lon=lon)


def make_features(split: Split, seed: int = 0) -> ItemFeatures:
    rng = np.random.default_rng(seed)
    n, g = split.n_items, (np.arange(split.n_items) >= HALF).astype(np.float32)
    cat = np.stack([1 - g, g, rng.random(n)], axis=1).astype(np.float32)
    attr = rng.random((n, 4)).astype(np.float32)
    txt = (rng.normal(size=(n, 16)) + 1.5 * g[:, None]).astype(np.float32)
    return ItemFeatures(items=split.items.copy(), cat=cat, cat_vocab=("a", "b", "c"), attr=attr,
                        attr_names=("w", "x", "y", "z"), txt=txt, manifest=TextManifest(cutoff=FIT_END, dim=16))


@pytest.fixture(scope="module")
def split() -> Split:
    return make_split()


@pytest.fixture(scope="module")
def feats(split) -> ItemFeatures:
    return make_features(split)


def fit_mvnr(split, feats) -> MVNR:
    return MVNR(feats, **SMALL).fit(split)


def fit_st(split, feats) -> STMVNR:
    return STMVNR(feats, half_life=120.0, gamma_init=0.7, m=5, **SMALL).fit(split)


MODELS = pytest.mark.parametrize("fit", [fit_mvnr, fit_st], ids=["MVNR", "STMVNR"])


def predictions(model, split) -> dict[str, np.ndarray]:
    """Every public prediction path, on the fit users and on a custom (guest-like) history."""
    u = np.arange(N_USERS)
    pair_u, pair_i = np.repeat(u[:8], N_ITEMS), np.tile(np.arange(N_ITEMS), 8)
    out = {"score": model.score(u), "ratings": model.predict_ratings(pair_u, pair_i),
           "history": model.score_history(split.X[:6], split.T[:6], t_ref=18100.0)}
    if model.name == "MVNR":  # the plain model also scores an undated history that fits in max_len
        out["untimed"] = model.score_history(sp.csr_matrix(([4.0, 5.0], ([0, 1], [3, 7])), shape=(2, N_ITEMS),
                                                           dtype=np.float32))
    return out


def roundtrip(model, split):
    """compact -> pickle bytes -> unpickle -> attach; returns (restored model, the bytes)."""
    blob = pickle.dumps(model.compact(), protocol=pickle.HIGHEST_PROTOCOL)
    restored = pickle.loads(blob)
    return restored.attach(split), blob


# ---- prediction equivalence ----------------------------------------------------------------------------------------

@MODELS
def test_predictions_are_identical_after_the_round_trip(fit, split, feats):
    model = fit(split, feats)
    before = predictions(model, split)
    restored, _ = roundtrip(model, split)
    after = predictions(restored, split)
    assert before.keys() == after.keys() and {"score", "ratings", "history"} <= set(before)
    for key in before:
        np.testing.assert_array_equal(after[key], before[key], err_msg=key)  # bitwise identical, not just close
        assert np.isfinite(after[key]).all()


def test_st_mvnr_configuration_geometry_and_geo_parameters_survive(split, feats):
    model = fit_st(split, feats)
    cfg, xy = model.net.cfg, model.net.xy.clone()
    gamma, params = model.net.geo_enc.gamma.item(), {n: p.detach().clone() for n, p in model.net.named_parameters()}
    restored, _ = roundtrip(model, split)
    net = restored.net
    assert isinstance(net, STMVNRNet) and net.cfg == cfg and isinstance(net.cfg, STMVNRConfig)
    assert (net.cfg.half_life, net.cfg.use_time, net.cfg.use_geo) == (120.0, True, True)
    assert restored.params == model.params and restored.params["m"] == 5  # includes the inference M
    assert torch.equal(torch.isnan(net.xy), torch.isnan(xy)) and torch.isnan(net.xy[list(NAN_COORDS)]).all()
    assert torch.equal(torch.nan_to_num(net.xy), torch.nan_to_num(xy))  # coordinates, unknown ones included
    assert net.geo_enc.gamma.item() == gamma and gamma != pytest.approx(1.0, abs=1e-3)  # a learned gamma
    assert [n for n, _ in net.named_parameters()] == list(params) and all(torch.equal(p, params[n]) for n, p in
                                                                          net.named_parameters())
    assert list(net.named_theta()) == list(restored.net.named_theta()) and "geo_enc.gamma_raw" in net.named_theta()
    assert net.training is False and restored.optimizer is None


def test_mvnr_round_trip_keeps_the_plain_network_type(split, feats):
    restored, _ = roundtrip(fit_mvnr(split, feats), split)
    assert type(restored.net) is MVNRNet and not hasattr(restored.net, "geo_enc")
    assert restored.net.cfg.use_time is False and restored.net.cfg.use_geo is False


@MODELS
def test_training_metadata_survives_and_a_second_round_trip_is_still_identical(fit, split, feats):
    model = fit(split, feats)
    log, info, stop = list(model.fit_log), dict(model.fit_info), model.stop_reason
    before = predictions(model, split)
    once, _ = roundtrip(model, split)
    for r in (once, None):
        if r is None:  # compact() again after attach(): the second restored model must match as well
            r, _ = roundtrip(once, split)
        assert r.fit_log == log and r.fit_info == info and r.stop_reason == stop and r.name == model.name
        after = predictions(r, split)
        for key, value in before.items():
            np.testing.assert_array_equal(after[key], value, err_msg=key)


# ---- the payload is plain data ---------------------------------------------------------------------------------------

class SpyUnpickler(pickle.Unpickler):
    seen: list[str] = []

    def find_class(self, module, name):
        SpyUnpickler.seen.append(f"{module}.{name}")
        return super().find_class(module, name)


@MODELS
def test_the_pickled_payload_has_no_torch_objects(fit, split, feats):
    model = fit(split, feats)
    model.compact()
    for attr in ("net", "optimizer", "features", "split"):
        assert getattr(model, attr) is None, attr
    state = model._state
    assert state and all(type(v) is np.ndarray for v in state.values())  # plain NumPy arrays only
    assert all(v.dtype == np.float32 for v in state.values())
    assert isinstance(model._net_config, dict) and all(not isinstance(v, torch.nn.Module)
                                                       for v in vars(model).values())
    blob = pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)
    SpyUnpickler.seen = []
    loaded = SpyUnpickler(io.BytesIO(blob)).load()
    assert not [g for g in SpyUnpickler.seen if g.split(".")[0] == "torch"], SpyUnpickler.seen
    assert b"torch" not in blob and b"ItemFeatures" not in blob and b"Split" not in blob
    assert {g for g in SpyUnpickler.seen if g.startswith("recsys")} == {f"recsys.models.mvnr.{type(model).__name__}"}
    assert loaded.net is None and loaded.optimizer is None and loaded.features is None and loaded.split is None
    assert not any(torch.is_tensor(v) or isinstance(v, torch.nn.Module | torch.optim.Optimizer)
                   for v in vars(loaded).values())


def test_state_holds_the_buffers_and_only_the_st_model_has_geo_state(split, feats):
    a, b = fit_mvnr(split, feats).compact(), fit_st(split, feats).compact()
    assert {"item_enc.cat", "item_enc.attr", "item_enc.txt", "item_bias.weight", "b0"} <= set(a._state)
    assert "xy" not in a._state and not any(k.startswith("geo_enc.") for k in a._state)
    assert {"xy", "geo_enc.gamma_raw", "geo_enc.w_q.weight", "geo_enc.norm.bias"} <= set(b._state)
    assert set(a._state) < set(b._state)
    np.testing.assert_array_equal(b._state["xy"][list(NAN_COORDS)], np.full((2, 2), np.nan, dtype=np.float32))


def test_compacting_copies_the_weights_instead_of_aliasing_them(split, feats):
    model = fit_mvnr(split, feats)
    net = model.net
    expected = net.item_bias.weight.detach().clone()
    model.compact()
    with torch.no_grad():
        net.item_bias.weight.add_(5.0)  # the old module is gone, but modifying it must not touch the payload
    np.testing.assert_array_equal(model._state["item_bias.weight"], expected.numpy())


# ---- lifecycle and safety checks -------------------------------------------------------------------------------

@MODELS
def test_a_compacted_model_refuses_to_score_fit_or_attach_twice(fit, split, feats):
    model = fit(split, feats)
    assert model.compact() is model and model.compact() is model  # idempotent
    for call in (lambda: model.score(np.arange(2)), lambda: model.score_history(split.X[:2], split.T[:2]),
                 lambda: model.predict_ratings(np.array([0]), np.array([1]))):
        with pytest.raises(RuntimeError, match="compacted: call attach"):
            call()
    with pytest.raises(RuntimeError, match="compacted"):
        model.fit(split, evaluator=None)
    model.attach(split)
    assert model.score(np.arange(2)).shape == (2, N_ITEMS)
    with pytest.raises(RuntimeError, match="no compacted state"):
        model.attach(split)
    with pytest.raises(RuntimeError, match="not fitted"):
        type(model)(feats, **SMALL).compact()


@MODELS
def test_attach_rejects_a_split_with_other_items(fit, split, feats):
    model = fit(split, feats).compact()
    other = make_split()
    other.items = np.array([f"j{k:02d}" for k in range(N_ITEMS)])
    with pytest.raises(ValueError, match="items differ"):
        model.attach(other)
    shifted = make_split()
    shifted.items = shifted.items[::-1].copy()  # same ids, other column order: still rejected
    with pytest.raises(ValueError, match="items differ"):
        model.attach(shifted)
    assert model.net is None and model._state is not None  # a failed attach leaves the model compacted
    model.attach(split)
    assert model.score(np.arange(3)).shape == (3, N_ITEMS)


def test_st_attach_rejects_changed_coordinates(split, feats):
    model = fit_st(split, feats).compact()
    moved = make_split()
    moved.item_lat = moved.item_lat + 0.01  # roughly 1 km north
    with pytest.raises(ValueError, match="coordinates differ"):
        model.attach(moved)
    known = make_split()
    known.item_lat = known.item_lat.copy()
    known.item_lat[NAN_COORDS[0]] = 39.96  # an unknown location became known
    with pytest.raises(ValueError, match="coordinates differ"):
        model.attach(known)
    model.attach(split)


@MODELS
def test_attach_does_not_disturb_the_global_random_state(fit, split, feats):
    model = fit(split, feats).compact()
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    model.attach(split)
    assert torch.equal(torch.rand(3), expected)  # building the module drew no numbers from the global generator


# ==== Step 6.2: inference API (exclusion-aware two-tier, true scores, history by timestamp) ===========================

ROWS = np.arange(6)


@pytest.fixture(scope="module")
def st(split, feats) -> STMVNR:
    return fit_st(split, feats)  # m = 5


@pytest.fixture(scope="module")
def plain(split, feats) -> MVNR:
    return fit_mvnr(split, feats)


def history_of(split, rows=ROWS):
    return split.X[rows], split.T[rows]


def seen_of(H) -> np.ndarray:
    return np.asarray(H.todense()) > 0


def tier1_scores(model, H, T, t_ref):
    """Tier-1 ``y`` of every item (time-aware u against the base vectors), computed independently of ``rank``."""
    h = model._padded(H, T)
    with torch.no_grad():
        return model.net.score_all(torch.from_numpy(h.item), torch.from_numpy(h.star), torch.from_numpy(h.mask),
                                   hist_t=torch.from_numpy(h.t), t_ref=t_ref).numpy()


def test_excluded_items_never_enter_tier_1_and_the_top_m_is_the_best_eligible(st, split):
    H, T = history_of(split)
    seen = seen_of(H)
    ex = np.random.default_rng(0).random(seen.shape) < 0.5
    S = st.score_history(H, T, t_ref=18100.0, exclude=ex)
    lifted = S > 1.0
    assert not (lifted & (ex | seen)).any()  # nothing excluded or seen was reranked
    assert (np.isneginf(S) == ex).all()  # excluded -> -inf, nothing else is
    eligible = ~(ex | seen)
    assert (lifted.sum(axis=1) == np.minimum(5, eligible.sum(axis=1))).all()  # excluded items did not use up slots
    y1 = tier1_scores(st, H, T, 18100.0)
    for r in range(len(ROWS)):  # exactly the five best *eligible* items by tier-1 score
        best = np.argsort(-np.where(eligible[r], y1[r], -np.inf), kind="stable")[:5]
        assert set(np.flatnonzero(lifted[r])) == set(best[eligible[r][best]])
    ranking = st.rank(H, T, t_ref=18100.0, k=5, exclude=ex)
    for r in range(len(ROWS)):
        got = ranking.items[r][ranking.items[r] >= 0]
        assert not (ex[r][got] | seen[r][got]).any() and set(got) == set(np.flatnonzero(lifted[r]))
    one_d = np.zeros(N_ITEMS, dtype=bool)
    one_d[:6] = True  # a 1-D mask applies to every row
    again = st.rank(H, T, t_ref=18100.0, k=5, exclude=one_d)
    assert not np.isin(again.items, np.arange(6)).any()


def test_fewer_eligible_items_than_m_rerank_all_of_them_and_pad_the_ranking(st, split):
    H, T = history_of(split)
    seen = seen_of(H)
    ex = np.ones_like(seen)
    for r in range(len(ROWS)):
        ex[r, np.flatnonzero(~seen[r])[:4]] = False  # exactly 4 eligible items per row, m = 10
    S = st.score_history(H, T, t_ref=18100.0, m=10, exclude=ex)
    assert ((S > 1.0).sum(axis=1) == 4).all()  # all of them reranked, nothing else
    ranking = st.rank(H, T, t_ref=18100.0, k=6, m=10, exclude=ex)
    assert (ranking.n_valid == 4).all()
    assert (ranking.items[:, 4:] == -1).all() and np.isnan(ranking.scores[:, 4:]).all()
    assert (ranking.items[:, :4] >= 0).all() and not (ex[ROWS[:, None], ranking.items[:, :4]]).any()
    assert np.isfinite(ranking.scores[:, :4]).all() and (np.diff(ranking.scores[:, :4], axis=1) <= 0).all()


def test_when_every_item_is_excluded_nothing_is_ranked(st, plain, split):
    H, T = history_of(split)
    everything = np.ones((len(ROWS), N_ITEMS), dtype=bool)
    S = st.score_history(H, T, t_ref=18100.0, exclude=everything)
    assert np.isneginf(S).all()
    for model, kw in ((st, dict(m=5)), (plain, {})):
        ranking = model.rank(H, T, t_ref=18100.0, k=3, exclude=everything, **kw)
        assert (ranking.items == -1).all() and np.isnan(ranking.scores).all() and (ranking.n_valid == 0).all()
    only_seen_left = st.score_history(H, T, t_ref=18100.0, exclude=~seen_of(H))  # all unseen items excluded
    assert not (only_seen_left > 1.0).any() and np.isneginf(only_seen_left[~seen_of(H)]).all()
    assert (st.rank(H, T, k=2, exclude=~seen_of(H)).items == -1).all()


def test_default_behaviour_is_unchanged_without_or_with_an_empty_exclusion(st, split):
    H, T = history_of(split)
    base = st.score_history(H, T, t_ref=18100.0)
    np.testing.assert_array_equal(st.score_history(H, T, t_ref=18100.0, exclude=None), base)
    np.testing.assert_array_equal(st.score_history(H, T, t_ref=18100.0, exclude=np.zeros(H.shape, dtype=bool)), base)
    assert np.isfinite(base).all() and ((base > 1.0) & ~seen_of(H)).sum(axis=1).tolist() == [5] * len(ROWS)
    np.testing.assert_array_equal(st.score(ROWS), st.score_history(*history_of(split)))  # score() == default path


def test_rank_returns_actual_geo_predictions_not_the_lifted_ranking_scores(st, split):
    H, T = history_of(split)
    S = st.score_history(H, T)
    ranking = st.rank(H, T, k=5)
    assert ((ranking.scores > 0) & (ranking.scores < 1)).all()  # y_geo, never 1 + y_geo
    lifted = S > 1.0
    for r in range(len(ROWS)):
        assert set(ranking.items[r]) == set(np.flatnonzero(lifted[r]))
        np.testing.assert_allclose(ranking.scores[r], S[r, ranking.items[r]] - 1.0, atol=2e-7)  # the lift is only +1
    assert (np.diff(ranking.scores, axis=1) <= 0).all()  # best first
    r_hat = ranking.ratings()
    assert r_hat.min() >= 1.0 and r_hat.max() <= 5.0
    np.testing.assert_allclose(r_hat, np.clip(5.0 * ranking.scores, 1.0, 5.0))


def test_predict_ratings_equals_the_actual_scores_and_ignores_the_ranking_lift(st, plain, split):
    H, T = history_of(split)
    u, i = np.repeat(ROWS, N_ITEMS), np.tile(np.arange(N_ITEMS), len(ROWS))
    before = st.predict_ratings(u, i)
    for model, kw in ((st, dict(m=5)), (plain, {})):
        ranking = model.rank(H, T, k=5, **kw)
        valid = ranking.items >= 0
        pairs_u = np.repeat(ROWS, 5).reshape(ranking.items.shape)[valid]
        np.testing.assert_allclose(model.predict_ratings(pairs_u, ranking.items[valid]), ranking.ratings()[valid],
                                   atol=1e-4)  # exact pair predictions == the ranking's actual scores
    st.score_history(H, T, exclude=np.ones(H.shape, dtype=bool))  # ranking calls do not change predictions
    np.testing.assert_array_equal(st.predict_ratings(u, i), before)
    S = st.score_history(split.X[:6], split.T[:6], m=N_ITEMS)
    assert S.max() > 1.0 and before.max() <= 5.0 and before.min() >= 1.0  # ratings stay in 1..5 whatever the lift


def test_mvnr_rank_matches_the_full_score_matrix_and_honours_the_exclusion(plain, split):
    H, T = history_of(split)
    seen = seen_of(H)
    ex = np.random.default_rng(1).random(seen.shape) < 0.4
    S = plain.score_history(H, T)
    ranking = plain.rank(H, T, k=4, exclude=ex)
    for r in range(len(ROWS)):
        order = np.argsort(-np.where(seen[r] | ex[r], -np.inf, S[r]), kind="stable")[:4]
        np.testing.assert_array_equal(ranking.items[r], order)
        np.testing.assert_allclose(ranking.scores[r], S[r, order], atol=1e-6)
    assert not (ex[ROWS[:, None], ranking.items] | seen[ROWS[:, None], ranking.items]).any()
    assert ((ranking.scores > 0) & (ranking.scores < 1)).all()


@pytest.mark.parametrize("name", ["plain", "st"])
def test_rank_is_independent_of_the_batch_size(name, request, split):
    model = request.getfixturevalue(name)
    H, T = history_of(split, np.arange(11))
    ex = np.random.default_rng(2).random(H.shape) < 0.3
    a = model.rank(H, T, k=5, exclude=ex, batch_size=1024)
    b = model.rank(H, T, k=5, exclude=ex, batch_size=3)  # per-row slices of the (rows, n_items) exclusion
    np.testing.assert_array_equal(a.items, b.items)
    np.testing.assert_allclose(a.scores, b.scores, atol=1e-6)


@pytest.mark.parametrize("name", ["plain", "st"])
def test_rank_inputs_are_validated(name, request, split):
    model = request.getfixturevalue(name)
    H, T = history_of(split, np.arange(3))
    with pytest.raises(ValueError, match="boolean"):
        model.rank(H, T, k=3, exclude=np.zeros(N_ITEMS, dtype=np.int64))
    with pytest.raises(ValueError, match="exclude must have shape"):
        model.rank(H, T, k=3, exclude=np.zeros((2, N_ITEMS), dtype=bool))
    with pytest.raises(ValueError, match="k must be"):
        model.rank(H, T, k=0)
    with pytest.raises(ValueError, match="item columns"):
        model.rank(sp.csr_matrix((2, N_ITEMS + 1), dtype=np.float32), sp.csr_matrix((2, N_ITEMS + 1)), k=3)
    if name == "st":
        with pytest.raises(ValueError, match="k must be"):
            model.rank(H, T, k=6)  # k > m (5)
        with pytest.raises(ValueError, match="k must be"):
            model.rank(H, T, k=N_ITEMS + 1, m=1000)
        with pytest.raises(ValueError, match="review times"):
            model.rank(H, None, k=3)
        with pytest.raises(ValueError, match="m must be"):
            model.rank(H, T, k=1, m=0)
    else:
        with pytest.raises(ValueError, match="k must be"):
            model.rank(H, T, k=N_ITEMS + 1)


@MODELS
def test_rank_survives_the_serialization_round_trip(fit, split, feats):
    model = fit(split, feats)
    H, T = history_of(split)
    ex = np.random.default_rng(3).random(H.shape) < 0.3
    before = model.rank(H, T, t_ref=18100.0, k=4, exclude=ex)
    restored, _ = roundtrip(model, split)
    after = restored.rank(H, T, t_ref=18100.0, k=4, exclude=ex)
    np.testing.assert_array_equal(after.items, before.items)
    np.testing.assert_array_equal(after.scores, before.scores)
    with pytest.raises(RuntimeError, match="compacted"):
        restored.compact().rank(H, T, k=1)


# ---- history selection by review time -------------------------------------------------------------------------------

def one_user(items, stars, days):
    """A 1 x N history with the given items, stars and review days."""
    shape = (1, N_ITEMS)
    X = sp.csr_matrix((np.array(stars, np.float32), ([0] * len(items), items)), shape=shape)
    T = sp.csr_matrix((np.array(days, np.float32), ([0] * len(items), items)), shape=shape)
    return X, T


@pytest.fixture(scope="module", params=["MVNR", "STMVNR"])
def short_model(request, split, feats):
    cls = MVNR if request.param == "MVNR" else STMVNR
    return cls(feats, **{**SMALL, "max_len": 4}).fit(split)


def test_the_most_recent_items_are_chosen_by_time_not_by_item_index(short_model):
    items, stars = list(range(8)), [5, 4, 5, 3, 2, 1, 4, 5]
    days = [18070 - 10 * i for i in range(8)]  # item 0 is the newest, item 7 the oldest
    H, T = one_user(items, stars, days)
    blocked = np.zeros((1, N_ITEMS), dtype=bool)
    blocked[0, items] = True  # the same items are unavailable in every comparison below
    full = short_model.rank(H, T, t_ref=18100.0, k=5, exclude=blocked)

    def with_only(keep):
        return short_model.rank(*one_user(keep, [stars[i] for i in keep], [days[i] for i in keep]), t_ref=18100.0,
                                k=5, exclude=blocked)

    newest = with_only([0, 1, 2, 3])  # what a time-ordered cut keeps (max_len = 4)
    highest_index = with_only([4, 5, 6, 7])  # what an item-index cut would keep
    np.testing.assert_array_equal(full.items, newest.items)
    np.testing.assert_array_equal(full.scores, newest.scores)  # identical: the 4 newest items are what the model saw
    assert not np.allclose(full.scores, highest_index.scores)
    table = np.asarray(H.todense())
    np.testing.assert_array_equal(table > 0, blocked)  # (sanity) the history row is as built


def test_missing_or_invalid_review_times_are_rejected_explicitly(short_model, split):
    items = list(range(7))
    H, T = one_user(items, [4] * 7, [18000 + i for i in range(7)])
    short_model.rank(H, T, k=3)  # valid
    for bad in (np.nan, np.inf, -np.inf):
        T_bad = T.copy()
        T_bad.data[2] = bad
        with pytest.raises(ValueError, match="finite"):
            short_model.rank(H, T_bad, k=3)
        with pytest.raises(ValueError, match="finite"):
            short_model.score_history(H, T_bad)
    wrong = sp.csr_matrix(T.toarray()[:, ::-1])  # not the same sparsity pattern as H
    with pytest.raises(ValueError, match="same shape and sparsity"):
        short_model.rank(H, wrong, k=3)
    if short_model.name == "MVNR":
        with pytest.raises(ValueError, match="review times T are required"):
            short_model.rank(H, None, k=3)  # 7 items > max_len 4 and no times: no silent item-index cut
        fits = sp.csr_matrix(([5.0, 4.0], ([0, 0], [1, 2])), shape=(1, N_ITEMS), dtype=np.float32)
        assert short_model.rank(fits, None, k=3).n_valid.tolist() == [3]  # short enough: nothing to choose
    else:
        with pytest.raises(ValueError, match="review times"):
            short_model.rank(H, None, k=3)
