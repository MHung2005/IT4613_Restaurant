import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

from recsys.config import SEED
from recsys.data.dataset import Split
from recsys.data.mvnr_features import ItemFeatures, TextManifest
from recsys.eval.protocol import Evaluator
from recsys.models.base import Recommender
from recsys.models.mvnr import MVNR, NonFiniteLossError, batch_logits, check_ratings, data_loss
from recsys.models.mvnr_data import HistoryIndex
from recsys.models.mvnr_net import MVNRConfig, MVNRNet

N_USERS, N_ITEMS, HALF = 40, 24, 12
FIT_END = pd.Timestamp("2019-01-01")
SMALL = dict(d=16, heads=4, dropout=0.0, batch_size=64, max_len=6, k=3, lr=1e-2, l2=0.0)


def build_split(rows, n_users, n_items, target=()):
    u, i, s, t = (np.array(c) for c in zip(*rows, strict=True))
    X = sp.csr_matrix((s.astype(np.float32), (u, i)), shape=(n_users, n_items))
    T = sp.csr_matrix((t.astype(np.float32), (u, i)), shape=(n_users, n_items))
    tgt = pd.DataFrame(list(target), columns=["uidx", "iidx", "stars"])
    return Split(fit_end=FIT_END, target_end=pd.Timestamp("2019-07-01"), target=tgt,
                 users=np.arange(n_users).astype(str), items=np.array([f"i{k:02d}" for k in range(n_items)]),
                 X=X, T=T, item_lat=np.full(n_items, 39.95), item_lon=np.full(n_items, -75.16))


def make_split(seed: int = 0) -> Split:
    """Two item groups; each user rates 8 items of its own group 4-5 stars and 2 of the other 1-2 stars."""
    rng = np.random.default_rng(seed)
    rows, target = [], []
    for u in range(N_USERS):
        g = u % 2
        own, other = np.arange(HALF) + g * HALF, np.arange(HALF) + (1 - g) * HALF
        pick = rng.choice(own, 8, replace=False)
        target += [(u, int(i), 5) for i in rng.choice(np.setdiff1d(own, pick), 2, replace=False)]
        items = np.concatenate([pick, rng.choice(other, 2, replace=False)])
        stars = np.concatenate([rng.integers(4, 6, 8), rng.integers(1, 3, 2)])
        days = 18000 + rng.integers(0, 60, 10)  # a few equal days: ties exist
        rows += [(u, int(i), int(s), int(d)) for i, s, d in zip(items, stars, days, strict=True)]
    return build_split(rows, N_USERS, N_ITEMS, target)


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


class ScriptedEvaluator:
    """Returns a prescribed NDCG@10 per call and snapshots the weights it was called with."""

    def __init__(self, split, ndcgs, n_users=7):
        self.split, self.ndcgs, self.users = split, list(ndcgs), np.arange(n_users)
        self.calls, self.snapshots = 0, {}

    def evaluate(self, model, name=None):
        value = self.ndcgs[self.calls]
        self.calls += 1
        self.snapshots[self.calls] = {n: p.detach().clone() for n, p in model.net.named_parameters()}
        return {"ndcg@10": value, "recall@20": value / 2, "seconds": 0.01}, None


# ---- training behaviour ------------------------------------------------------------------------------------------

def test_training_reduces_the_loss_and_separates_the_two_groups(split, feats):
    m = MVNR(feats, epochs=25, **SMALL).fit(split)
    losses = [r["train_loss"] for r in m.fit_log]
    # soft star targets (0.2..1.0) and the negative branch leave an irreducible BCE floor: expect a clear drop, not zero
    assert len(losses) == 25 and losses[-1] < 0.85 * losses[0] and np.mean(losses[-5:]) < np.mean(losses[:5])
    S, unseen = m.score(np.arange(N_USERS)), np.asarray(split.X.todense()) == 0
    group = np.arange(N_ITEMS) // HALF
    better = 0
    for u in range(N_USERS):
        own, other = unseen[u] & (group == u % 2), unseen[u] & (group != u % 2)
        better += S[u, own].mean() > S[u, other].mean()
    assert better >= 0.9 * N_USERS


def test_mse_loss_also_trains(split, feats):
    m = MVNR(feats, epochs=15, loss="mse", **SMALL).fit(split)
    losses = [r["train_loss"] for r in m.fit_log]
    assert np.isfinite(losses).all() and losses[-1] < losses[0]


def test_data_loss_matches_the_formula():
    z = torch.tensor([[0.3, -1.0, 2.0], [-0.5, 0.2, 0.1], [1.5, -0.7, -2.0]])
    y = torch.tensor([0.2, 0.6, 1.0])
    p = 1 / (1 + np.exp(-z.numpy().astype(np.float64)))
    yy = y.numpy().astype(np.float64)
    bce_obs = -(yy * np.log(p[:, 0]) + (1 - yy) * np.log(1 - p[:, 0]))
    bce_neg = -np.log(1 - p[:, 1:])  # label 0
    assert data_loss(z, y, "bce", 0.5).item() == pytest.approx((bce_obs + 0.5 * bce_neg.mean(axis=1)).mean(), rel=1e-5)
    mse = (p[:, 0] - yy) ** 2 + 0.5 * (p[:, 1:] ** 2).mean(axis=1)
    assert data_loss(z, y, "mse", 0.5).item() == pytest.approx(mse.mean(), rel=1e-5)
    assert data_loss(z, y, "bce", 0.0).item() == pytest.approx(bce_obs.mean(), rel=1e-5)  # alpha = 0: no negatives
    assert data_loss(z[:, :1], y, "bce", 0.5).item() == pytest.approx(bce_obs.mean(), rel=1e-5)  # no negative columns


def test_penalty_is_l2_times_the_squared_norm_whatever_the_batch_size(split, feats):
    cfg = MVNRConfig(d=16, heads=4, dropout=0.0)
    torch.manual_seed(SEED)
    expected = 0.01 * MVNRNet.from_features(feats, cfg).theta_sq_norm().item()
    for batch_size in (16, 64, 512):  # lr ~ 0: the weights stay at their initial values, so the penalty is exactly it
        kw = {**SMALL, "lr": 1e-12, "l2": 0.01, "batch_size": batch_size}
        m = MVNR(feats, epochs=1, **kw).fit(split)
        assert m.fit_log[0]["penalty"] == pytest.approx(expected, rel=1e-4)


def test_optimizer_is_plain_adam_over_exactly_theta_and_features_stay_frozen(split, feats):
    m = MVNR(feats, epochs=3, **SMALL).fit(split)
    assert type(m.optimizer) is torch.optim.Adam and len(m.optimizer.param_groups) == 1  # not AdamW
    assert m.optimizer.param_groups[0]["weight_decay"] == 0  # the L2 term is explicit, not hidden in the optimizer
    assert m.optimizer.param_groups[0]["lr"] == SMALL["lr"]  # constant: no scheduler
    in_optimizer = {id(p) for p in m.optimizer.param_groups[0]["params"]}
    assert in_optimizer == {id(p) for p in m.net.named_theta().values()} == {id(p) for p in m.net.parameters()}
    torch.testing.assert_close(m.net.item_enc.txt, torch.from_numpy(feats.txt))
    torch.testing.assert_close(m.net.item_enc.cat, torch.from_numpy(feats.cat))


def test_a_larger_l2_shrinks_the_weights(split, feats):
    free = MVNR(feats, epochs=10, **SMALL).fit(split)
    shrunk = MVNR(feats, epochs=10, **{**SMALL, "l2": 1.0}).fit(split)
    assert shrunk.net.theta_sq_norm().item() < 0.5 * free.net.theta_sq_norm().item()


def test_training_is_deterministic_for_a_seed(split, feats):
    a = MVNR(feats, epochs=4, **SMALL).fit(split)
    b = MVNR(feats, epochs=4, **SMALL).fit(split)
    c = MVNR(feats, epochs=4, seed=SEED + 1, **SMALL).fit(split)
    for (n, pa), (_, pb) in zip(a.net.named_parameters(), b.net.named_parameters(), strict=True):
        assert torch.equal(pa, pb), n
    assert [r["train_loss"] for r in a.fit_log] == [r["train_loss"] for r in b.fit_log]
    assert any(not torch.equal(pa, pc) for pa, pc in zip(a.net.parameters(), c.net.parameters(), strict=True))


def test_batch_logits_equal_the_direct_forward(split, feats):
    net = MVNRNet.from_features(feats, MVNRConfig(d=16, heads=4, dropout=0.0)).eval()
    h = HistoryIndex(split.X, split.T, 6).batch(np.arange(10))
    item, star, mask = torch.from_numpy(h.item), torch.from_numpy(h.star), torch.from_numpy(h.mask)
    cand = torch.randint(0, N_ITEMS, (10, 4))
    torch.testing.assert_close(batch_logits(net, item, star, mask, cand), net(item, star, mask, cand),
                               atol=1e-5, rtol=1e-4)


# ---- early stopping ----------------------------------------------------------------------------------------------

def test_stops_after_patience_and_restores_the_best_weights(split, feats):
    ev = ScriptedEvaluator(split, [0.1, 0.2, 0.3, 0.25, 0.2, 0.2, 0.1, 0.1, 0.05, 0.05])
    m = MVNR(feats, max_epochs=20, patience=5, **SMALL).fit(split, evaluator=ev)
    assert (m.best_epoch, m.stop_reason, len(m.fit_log), ev.calls) == (3, "patience", 8, 8)
    assert m.best_ndcg == 0.3 and m.fit_info["truncated"] is False
    for n, p in m.net.named_parameters():  # the weights of epoch 3, not those of epoch 8
        assert torch.equal(p, ev.snapshots[3][n]), n
    assert not torch.equal(m.net.item_bias.weight, ev.snapshots[8]["item_bias.weight"])
    assert [r["improved"] for r in m.fit_log] == [True, True, True] + [False] * 5


def test_ties_never_improve_and_the_earliest_epoch_wins(split, feats):
    ev = ScriptedEvaluator(split, [0.2, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.1])
    m = MVNR(feats, max_epochs=20, patience=5, **SMALL).fit(split, evaluator=ev)
    assert m.best_epoch == 2 and m.stop_reason == "patience" and len(m.fit_log) == 7  # 2 + 5 epochs without gain
    assert torch.equal(m.net.item_bias.weight, ev.snapshots[2]["item_bias.weight"])


def test_reaching_the_epoch_cap_is_flagged_as_potentially_truncated(split, feats):
    ev, messages = ScriptedEvaluator(split, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), []
    m = MVNR(feats, max_epochs=6, patience=5, **SMALL).fit(split, evaluator=ev, log=messages.append)
    assert (m.best_epoch, m.stop_reason, len(m.fit_log)) == (6, "max_epochs", 6)
    assert m.fit_info["truncated"] is True and any("potentially truncated" in s for s in messages)


def test_each_epoch_logs_users_ndcg_recall_and_evaluation_time(split, feats):
    ev = ScriptedEvaluator(split, [0.1, 0.2, 0.15], n_users=7)
    m = MVNR(feats, max_epochs=3, patience=5, **SMALL).fit(split, evaluator=ev)
    for r in m.fit_log:
        assert r["eval_users"] == 7 and {"ndcg@10", "recall@20", "eval_seconds", "train_loss", "penalty"} <= set(r)
    assert m.fit_log[1]["recall@20"] == pytest.approx(0.1)


def test_a_non_comparable_ndcg_stops_with_a_clear_error(split, feats):
    with pytest.raises(ValueError, match="cannot select an epoch"):  # e.g. an evaluator without any user
        MVNR(feats, max_epochs=3, **SMALL).fit(split, evaluator=ScriptedEvaluator(split, [0.1, float("nan")]))


def test_exactly_one_stopping_mode_and_the_right_split(split, feats):
    ev = ScriptedEvaluator(split, [0.1])
    with pytest.raises(ValueError, match="evaluator .* or a fixed"):
        MVNR(feats, **SMALL).fit(split)
    with pytest.raises(ValueError, match="not both"):
        MVNR(feats, epochs=2, **SMALL).fit(split, evaluator=ev)
    other = ScriptedEvaluator(make_split(seed=1), [0.1])
    with pytest.raises(ValueError, match="another split"):
        MVNR(feats, **SMALL).fit(split, evaluator=other)


def test_real_evaluator_fixed_subsample_full_report_and_restore(split, feats):
    ev = Evaluator(split, max_users=5)
    users = ev.users.copy()
    m = MVNR(feats, max_epochs=4, patience=2, **SMALL).fit(split, evaluator=ev)
    assert np.array_equal(ev.users, users) and len(users) == 5  # the same 5 users at every epoch
    assert all(r["eval_users"] == 5 for r in m.fit_log)
    row, _ = ev.evaluate(m)  # the restored weights reproduce the best epoch's metric on the subsample
    assert row["ndcg@10"] == pytest.approx(m.best_ndcg, abs=1e-9)
    full = Evaluator(split, max_users=5000)  # fewer eval users than the cap: all of them are used
    assert len(full.users) == N_USERS
    assert 0.0 <= full.evaluate(m)[0]["ndcg@10"] <= 1.0


def test_fixed_epochs_do_not_touch_the_target_window(split, feats):
    broken = make_split()
    broken.target = None  # the final fit must work without ever reading split.target
    m = MVNR(feats, epochs=2, **SMALL).fit(broken)
    assert (m.stop_reason, len(m.fit_log), m.best_epoch) == ("fixed_epochs", 2, None)
    assert all("ndcg@10" not in r for r in m.fit_log)


# ---- failure handling --------------------------------------------------------------------------------------------

def test_non_finite_loss_stops_immediately(split, feats):
    txt = feats.txt.copy()
    txt[0, 0] = np.nan  # impossible through build_features, injected to force a NaN loss
    bad = ItemFeatures(items=feats.items, cat=feats.cat, cat_vocab=feats.cat_vocab, attr=feats.attr,
                       attr_names=feats.attr_names, txt=txt, manifest=feats.manifest)
    m = MVNR(bad, epochs=5, **SMALL)
    with pytest.raises(NonFiniteLossError, match="epoch 1"):
        m.fit(split)
    assert m.stop_reason == "non_finite_loss" and m.fit_log == [{"epoch": 1, "non_finite_loss": True}]


def test_ratings_are_validated_not_rounded(split, feats):
    for bad in (4.5, 3.9, 0.0, 6.0, np.nan):
        s = make_split()
        s.X.data[3] = bad
        with pytest.raises(ValueError, match="not in"):
            MVNR(feats, epochs=1, **SMALL).fit(s)
    check_ratings([1, 2.0, 3, 4, 5], "ok")
    m = MVNR(feats, epochs=1, **SMALL).fit(split)
    H = sp.csr_matrix(split.X[:2].copy())
    H.data[0] = 2.5
    with pytest.raises(ValueError, match="history"):
        m.score_history(H)
    broken = make_split()
    m.split = broken
    broken.X.data[0] = 4.4
    with pytest.raises(ValueError, match="history"):
        m.predict_ratings(np.array([0]), np.array([1]))


def test_negative_pool_check_applies_only_when_negatives_are_used():
    rows = [(0, i, 4, 100 + i) for i in range(N_ITEMS - 1)] + [(1, 0, 5, 100), (1, 1, 3, 101), (2, 5, 2, 100)]
    s = build_split(rows, 3, N_ITEMS)  # user 0 has rated all but one item: a pool of 1
    f = make_features(s)
    with pytest.raises(ValueError, match=r"negative pool smaller than K=3 for 1 of 3 users"):
        MVNR(f, epochs=1, **SMALL).fit(s)
    m = MVNR(f, epochs=2, alpha=0.0, **SMALL).fit(s)  # no negatives: nothing to sample
    assert m.fit_info["min_pool"] is None and len(m.fit_log) == 2


def test_parameter_validation(feats):
    with pytest.raises(TypeError, match="unknown"):
        MVNR(feats, learning_rate=1.0)
    with pytest.raises(ValueError, match="loss"):
        MVNR(feats, loss="hinge")
    with pytest.raises(ValueError, match="multiple of heads"):
        MVNR(feats, d=18, heads=4)
    with pytest.raises(ValueError, match="lr must be"):
        MVNR(feats, lr=0.0)


# ---- Recommender interface ---------------------------------------------------------------------------------------

def test_recommender_interface(split, feats):
    m = MVNR(feats, epochs=3, **SMALL)
    assert isinstance(m, Recommender) and m.name == "MVNR"
    with pytest.raises(RuntimeError, match="not fitted"):
        m.score(np.arange(2))
    assert m.fit(split) is m
    u = np.arange(10)
    S = m.score(u)
    assert S.shape == (10, N_ITEMS) and S.dtype == np.float32 and np.isfinite(S).all() and ((S > 0) & (S < 1)).all()
    np.testing.assert_allclose(S, m.score_history(split.X[u], split.T[u]), atol=1e-7)
    with pytest.raises(ValueError, match="review times T are required"):
        m.score_history(split.X[u])  # 10 items > max_len 6: without T the most recent ones cannot be chosen
    short = sp.csr_matrix(([4.0, 5.0], ([0, 1], [3, 7])), shape=(2, N_ITEMS), dtype=np.float32)
    assert m.score_history(short).shape == (2, N_ITEMS)  # fits in max_len: nothing to choose, T not needed
    assert m.score_history(split.X[u], split.T[u], t_ref=20000.0).shape == S.shape  # t_ref accepted and unused
    with pytest.raises(ValueError, match="item columns"):
        m.score_history(sp.csr_matrix((2, N_ITEMS + 1), dtype=np.float32))
    assert m.net.training is False  # inference leaves the network in eval mode


def test_empty_history_user_gets_the_bias_only_ranking(split, feats):
    m = MVNR(feats, epochs=3, **SMALL).fit(split)
    S = m.score_history(sp.csr_matrix((3, N_ITEMS), dtype=np.float32))
    assert np.array_equal(S[0], S[1]) and np.array_equal(S[1], S[2])
    with torch.no_grad():
        _, b = m.net.encode_all()
        expected = torch.sigmoid(b + m.net.b0).numpy()
    np.testing.assert_allclose(S[0], expected, atol=1e-6)


def test_predict_ratings_are_clipped_five_times_y_hat(split, feats):
    m = MVNR(feats, epochs=3, **SMALL).fit(split)
    u = np.repeat(np.arange(6), N_ITEMS)
    i = np.tile(np.arange(N_ITEMS), 6)
    r = m.predict_ratings(u, i)
    S = m.score(np.arange(6))
    np.testing.assert_allclose(r, np.clip(5.0 * S[u, i], 1.0, 5.0), atol=1e-5)
    assert r.min() >= 1.0 and r.max() <= 5.0
    with pytest.raises(ValueError, match="CF item columns"):
        m.predict_ratings(np.array([0]), np.array([N_ITEMS]))
    with pytest.raises(ValueError, match="same length"):
        m.predict_ratings(np.array([0, 1]), np.array([0]))


def test_history_statistics_are_recorded_and_logged(split, feats):
    messages = []
    m = MVNR(feats, epochs=1, **SMALL).fit(split, log=messages.append)
    expected = HistoryIndex(split.X, split.T, SMALL["max_len"]).stats()
    assert m.fit_info["history"] == expected and m.fit_info["min_pool"] == N_ITEMS - 10
    assert any("empty-history rate" in s for s in messages)
