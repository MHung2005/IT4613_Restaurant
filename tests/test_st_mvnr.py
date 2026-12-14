"""ST-MVNR (Step 5): formulas, time weighting, geo attention, edge cases and the trainer, on synthetic data only."""

import math

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

from recsys.config import SEED
from recsys.data.dataset import Split
from recsys.data.mvnr_features import ItemFeatures, TextManifest
from recsys.eval.protocol import Evaluator
from recsys.models.mvnr import MVNR, STMVNR, st_batch_logits
from recsys.models.mvnr_data import HistoryIndex
from recsys.models.mvnr_net import GeoReEncoder, MVNRConfig, MVNRNet, STMVNRConfig, STMVNRNet
from recsys.models.spatiotemporal import day_of, decay_weight

N, D = 15, 16
N_USERS, N_ITEMS, HALF = 40, 24, 12
FIT_END = pd.Timestamp("2019-01-01")
SMALL = dict(d=16, heads=4, dropout=0.0, batch_size=64, max_len=6, k=3, lr=1e-2, l2=0.0)


# ---- network-level helpers ---------------------------------------------------------------------------------------

def arrays(seed: int = 0):
    rng = np.random.default_rng(seed)
    cat = (rng.random((N, 6)) < 0.3).astype(np.float32)
    attr = (rng.random((N, 5)) < 0.5).astype(np.float32)
    txt = rng.normal(size=(N, 384)).astype(np.float32)
    xy = rng.uniform(0, 10, size=(N, 2))
    return cat, attr, txt, xy


def make_net(seed: int = 0, xy=None, **cfg) -> STMVNRNet:
    cat, attr, txt, xy0 = arrays(seed)
    torch.manual_seed(seed)
    kw = dict(d=D, heads=4, dropout=0.0) | cfg
    return STMVNRNet(cat, attr, txt, xy0 if xy is None else xy, STMVNRConfig(**kw)).eval()


def hist(rows, length: int | None = None):
    """rows: one list of (item, star, day) per user -> (item, star, mask, day) tensors, padded at the end."""
    length = length or max(1, max(len(r) for r in rows))
    item = torch.zeros((len(rows), length), dtype=torch.long)
    star = torch.zeros((len(rows), length))
    day = torch.zeros((len(rows), length))
    mask = torch.zeros((len(rows), length), dtype=torch.bool)
    for b, r in enumerate(rows):
        for k, (i, s, t) in enumerate(r):
            item[b, k], star[b, k], day[b, k], mask[b, k] = i, s, t, True
    return item, star, mask, day


H_A = [(1, 5.0, 17000.0), (4, 2.0, 17200.0), (7, 4.0, 17900.0), (9, 1.0, 17950.0)]
H_B = [(2, 3.0, 17500.0), (3, 5.0, 17990.0)]
T_REF = 18000.0


# ---- configuration and the preserved MVNR path -------------------------------------------------------------------

def test_config_and_mvnr_flags_stay_separate():
    c = STMVNRConfig()
    assert (c.use_time, c.use_geo, c.half_life, c.gamma_init) == (True, True, 365.0, 1.0)
    for kw in (dict(use_time=True), dict(use_geo=True)):
        with pytest.raises(NotImplementedError, match="STMVNRConfig"):
            MVNRConfig(**kw)  # an MVNR config can never describe an ST-MVNR network
    for bad in (dict(half_life=0.0), dict(gamma_init=-1.0), dict(time_eps=0.0)):
        with pytest.raises(ValueError, match="must be > 0"):
            STMVNRConfig(**bad)
    with pytest.raises(ValueError, match="multiple of heads"):
        STMVNRConfig(d=18, heads=4)
    cat, attr, txt, xy = arrays()
    with pytest.raises(TypeError, match="STMVNRConfig"):
        STMVNRNet(cat, attr, txt, xy, MVNRConfig(d=D, heads=4))
    with pytest.raises(ValueError, match="shape"):
        STMVNRNet(cat, attr, txt, xy[:, :1], STMVNRConfig(d=D, heads=4))
    bad_xy = xy.copy()
    bad_xy[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite or NaN"):
        STMVNRNet(cat, attr, txt, bad_xy, STMVNRConfig(d=D, heads=4))


def test_without_time_and_geo_the_network_is_exactly_mvnr():
    cat, attr, txt, xy = arrays()
    torch.manual_seed(3)
    mv = MVNRNet(cat, attr, txt, MVNRConfig(d=D, heads=4, dropout=0.0)).eval()
    torch.manual_seed(3)
    st = STMVNRNet(cat, attr, txt, xy, STMVNRConfig(d=D, heads=4, dropout=0.0, use_time=False, use_geo=False)).eval()
    assert [n for n, _ in mv.named_parameters()] == [n for n, _ in st.named_parameters()]
    hi, hs, hm, ht = hist([H_A, H_B])
    cand = torch.tensor([[0, 5, 6], [8, 9, 10]])
    torch.testing.assert_close(st(hi, hs, hm, cand), mv(hi, hs, hm, cand))  # hist_t / t_ref are not even needed
    torch.testing.assert_close(st(hi, hs, hm, cand, ht, T_REF), mv(hi, hs, hm, cand))  # and are ignored when passed
    torch.testing.assert_close(st.score_all(hi, hs, hm), mv.score_all(hi, hs, hm))


# ---- time-aware pooling ------------------------------------------------------------------------------------------

def test_decay_weights_follow_the_half_life_formula():
    net = make_net(half_life=100.0)
    ages = np.array([[0.0, 50.0, 100.0, 200.0, 1000.0]])
    w = net.decay_weights(torch.tensor(T_REF - ages, dtype=torch.float32), T_REF).numpy()
    np.testing.assert_allclose(w, np.exp(-np.log(2) / 100.0 * ages), rtol=1e-5)
    np.testing.assert_allclose(w, decay_weight(ages, 100.0), rtol=1e-5)  # same formula as the shared numpy helper
    np.testing.assert_allclose(w[0, [0, 2, 3]], [1.0, 0.5, 0.25], rtol=1e-5)  # 1, one half-life, two half-lives
    future = net.decay_weights(torch.tensor([[T_REF + 30.0]]), T_REF)  # a review after t_ref: max(0, .) -> weight 1
    assert future.item() == 1.0
    per_row = net.decay_weights(torch.tensor([[100.0], [100.0]]), torch.tensor([200.0, 300.0])).flatten()
    np.testing.assert_allclose(per_row.numpy(), [0.5, 0.25], rtol=1e-5)  # t_ref per example (training: t_ref = t_c)


def test_pooling_adds_ln_w_plus_eps_to_the_attention_logits():
    net = make_net(half_life=180.0, time_eps=1e-6, use_geo=False)
    item, star, mask, day = hist([H_A])
    u = net.encode_user(item, star, mask, hist_t=day, t_ref=T_REF)
    ue = net.user_enc  # independent re-computation of u = sum_m beta_m h_m
    rt = ue.norm_in(net.item_enc(item) + ue.star_emb(star.long() - 1))
    h = ue.norm_out(rt + ue.mhsa(rt, rt, rt, need_weights=False)[0])
    a = ue.pool_q(torch.tanh(ue.pool_w(h))).squeeze(-1)
    w = np.exp(-np.log(2) / 180.0 * np.maximum(T_REF - day.numpy(), 0.0))
    logits = a + torch.from_numpy(np.log(w + 1e-6)).float()
    beta = torch.softmax(logits, dim=1)
    torch.testing.assert_close(u, (beta.unsqueeze(-1) * h).sum(dim=1), atol=1e-5, rtol=1e-4)
    plain = torch.softmax(a, dim=1)
    assert beta[0, 3] > plain[0, 3] and beta[0, 0] < plain[0, 0]  # the newest review gains weight, the oldest loses it


def test_recent_interactions_dominate_and_a_very_old_one_vanishes():
    net = make_net(half_life=30.0)
    item, star, mask, _ = hist([H_A])
    ages = torch.tensor([[2000.0, 1500.0, 1000.0, 1.0]])  # three ancient reviews and one from yesterday
    u_time = net.encode_user(item, star, mask, hist_t=T_REF - ages, t_ref=T_REF)
    ue = net.user_enc
    rt = ue.norm_in(net.item_enc(item) + ue.star_emb(star.long() - 1))
    h = ue.norm_out(rt + ue.mhsa(rt, rt, rt, need_weights=False)[0])
    torch.testing.assert_close(u_time, h[:, 3], atol=1e-4, rtol=1e-3)  # beta ~ (0, 0, 0, 1): u is the recent h
    u_flat = net.encode_user(item, star, mask, hist_t=T_REF - torch.zeros_like(ages), t_ref=T_REF)
    assert not torch.allclose(u_time, u_flat, atol=1e-3)


def test_uniform_shift_of_all_dates_is_invisible_and_use_time_false_ignores_dates():
    net = make_net(use_geo=False)
    item, star, mask, day = hist([H_A, H_B])
    a = net.encode_user(item, star, mask, hist_t=day, t_ref=T_REF)
    b = net.encode_user(item, star, mask, hist_t=day + 500.0, t_ref=T_REF + 500.0)  # same ages -> same weights
    torch.testing.assert_close(a, b, atol=1e-3, rtol=1e-4)  # float32 rounding of day numbers around 18000
    notime = make_net(use_time=False, use_geo=False)
    torch.testing.assert_close(notime.encode_user(item, star, mask, hist_t=day, t_ref=T_REF),
                               notime.encode_user(item, star, mask, hist_t=day * 0, t_ref=0.0))
    with pytest.raises(ValueError, match="hist_t and the reference day"):
        net.encode_user(item, star, mask)


# ---- geo re-encoder ----------------------------------------------------------------------------------------------

def test_geo_attention_with_equal_content_scores_is_a_distance_softmax():
    enc = GeoReEncoder(STMVNRConfig(d=D, heads=4))
    assert enc.gamma.item() == pytest.approx(1.0, rel=1e-6)  # gamma = softplus(gamma~) starts at gamma_init
    with torch.no_grad():
        enc.w_q.weight.zero_()  # content scores vanish: e = -gamma * log(1 + d) only
    r_c, rt = torch.randn(1, 1, D), torch.randn(1, 4, D)
    mask = torch.tensor([[True, True, True, False]])
    dist = torch.tensor([[[0.0, 1.0, 9.0, 0.5]]])
    omega = enc.attention(r_c, rt, mask, dist)[0, 0]
    expected = np.array([1.0, 1 / 2.0, 1 / 10.0])  # (1 + d)^(-gamma), gamma = 1
    np.testing.assert_allclose(omega[:3].detach().numpy(), expected / expected.sum(), rtol=1e-5)
    assert omega[3].item() == 0.0  # padding never receives weight
    with torch.no_grad():
        enc.gamma_raw.copy_(torch.tensor(math.log(math.expm1(2.0))))  # gamma = 2
    omega2 = enc.attention(r_c, rt, mask, dist)[0, 0]
    expected2 = np.array([1.0, 1 / 4.0, 1 / 100.0])
    np.testing.assert_allclose(omega2[:3].detach().numpy(), expected2 / expected2.sum(), rtol=1e-5)


def test_geo_attention_formula_and_residual_layernorm():
    enc = GeoReEncoder(STMVNRConfig(d=D, heads=4)).eval()
    torch.manual_seed(1)
    r_c, rt = torch.randn(2, 3, D), torch.randn(2, 5, D)
    mask = torch.tensor([[True] * 5, [True, True, True, False, False]])
    dist = torch.rand(2, 3, 5) * 8
    with torch.no_grad():
        q, k, v = enc.w_q(r_c), enc.w_k(rt), enc.w_v(rt)
        e = q @ k.transpose(1, 2) / math.sqrt(D) - enc.gamma * torch.log1p(dist)
        e = e.masked_fill(~mask[:, None, :], float("-inf"))
        omega = torch.softmax(e, dim=-1)
        expected = enc.norm(r_c + omega @ v)
        out = enc(r_c, rt, mask, dist)
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-5)
    assert out.shape == (2, 3, D)


def test_a_nearer_history_item_attracts_more_attention_than_a_farther_one():
    net = make_net(use_time=False)
    item, star, mask, _ = hist([[(1, 5.0, 0.0), (2, 5.0, 0.0)]])
    _, geo = net.encode_history(item, star, mask)
    xy = net.xy.clone()
    xy[1], xy[2], xy[3] = torch.tensor([0.0, 0.0]), torch.tensor([30.0, 0.0]), torch.tensor([1.0, 0.0])
    net.xy.copy_(xy)
    _, geo = net.encode_history(item, star, mask)
    dist = net.distances(torch.tensor([[3]]), geo)[0, 0]
    np.testing.assert_allclose(dist.numpy(), [1.0, 29.0], rtol=1e-6)  # Euclidean km
    with torch.no_grad():
        net.geo_enc.w_q.weight.zero_()
        omega = net.geo_enc.attention(net.encode_items(torch.tensor([[3]]))[0], geo.rt, mask, dist[None, None])
    assert omega[0, 0, 0] > omega[0, 0, 1]


def test_history_stars_are_part_of_the_geo_keys_and_values():
    net = make_net(use_time=False)
    item, star, mask, _ = hist([[(1, 5.0, 0.0), (4, 2.0, 0.0)]])
    liked, disliked = star.clone(), star.clone()
    disliked[0, 1] = 1.0  # same restaurants, a worse experience at the second one
    cand = torch.tensor([[6, 8]])
    u1, g1 = net.encode_history(item, liked, mask)
    u2, g2 = net.encode_history(item, disliked, mask)
    assert not torch.allclose(g1.rt, g2.rt)  # r~ = LayerNorm(r + e_star): the key/value carry the rating
    d1, d2 = net.distances(cand, g1), net.distances(cand, g2)
    r = net.encode_items(cand)[0]
    assert not torch.allclose(net.geo_enc(r, g1.rt, mask, d1), net.geo_enc(r, g2.rt, mask, d2))


def test_geo_logit_matches_a_manual_prediction():
    net = make_net(use_time=True)
    with torch.no_grad():
        net.item_bias.weight.normal_(0, 0.5)
        net.b0.fill_(0.3)
    item, star, mask, day = hist([H_A])
    cand = torch.tensor([[0, 5, 6]])
    u, geo = net.encode_history(item, star, mask, hist_t=day, t_ref=T_REF)
    with torch.no_grad():
        r_c, b_c = net.encode_items(cand)
        dist = torch.linalg.vector_norm(net.xy[cand][:, :, None] - net.xy[item][:, None], dim=-1)
        manual = (u[:, None] * net.geo_enc(r_c, geo.rt, mask, dist)).sum(-1) + b_c + net.b0
        z = net(item, star, mask, cand, day, T_REF)
    torch.testing.assert_close(z, manual, atol=1e-5, rtol=1e-4)
    # the geo step really changes the score relative to the base vectors
    base = (u[:, None] * r_c).sum(-1) + b_c + net.b0
    assert not torch.allclose(z, base, atol=1e-4)


# ---- empty histories and missing coordinates ---------------------------------------------------------------------

def test_empty_history_gives_zero_user_zero_context_and_bias_only_scores():
    net = make_net()
    with torch.no_grad():
        net.item_bias.weight.normal_(0, 0.5)
        net.b0.fill_(0.3)
    item, star, mask, day = hist([[], H_A, []], length=5)
    u, geo = net.encode_history(item, star, mask, hist_t=day, t_ref=T_REF)
    assert torch.isfinite(u).all() and u[0].abs().sum() == 0 and u[2].abs().sum() == 0 and u[1].abs().sum() > 0
    cand = torch.arange(N)[None].repeat(3, 1)
    r_c = net.encode_items(cand)[0]
    r_geo = net.geo_enc(r_c, geo.rt, mask, net.distances(cand, geo))
    assert torch.isfinite(r_geo).all()
    torch.testing.assert_close(r_geo[0], net.geo_enc.norm(r_c[0]), atol=1e-6, rtol=1e-5)  # g_c = 0: LayerNorm(r_c)
    z = net(item, star, mask, cand, day, T_REF)
    _, b = net.encode_all()
    torch.testing.assert_close(z[0], b + net.b0, atol=1e-6, rtol=1e-5)  # y_hat = sigmoid(b_c + b_0)
    seen = torch.zeros(3, N, dtype=torch.bool)
    y = net.score_two_tier(item, star, mask, seen, 5, day, T_REF)
    assert torch.isfinite(y).all() and torch.equal(y[0], y[2])


def test_missing_coordinates_give_finite_scores_and_a_zero_penalty():
    xy = arrays()[3].copy()
    xy[[4, 6]] = np.nan  # item 4 is in the history, item 6 is a candidate
    net = make_net(xy=xy)
    item, star, mask, day = hist([H_A])
    cand = torch.tensor([[6, 0, 5]])
    _, geo = net.encode_history(item, star, mask, hist_t=day, t_ref=T_REF)
    dist = net.distances(cand, geo)
    assert torch.isnan(dist[0, 0]).all() and torch.isnan(dist[0, 1, 1]) and torch.isfinite(dist[0, 1, [0, 2, 3]]).all()
    r_c = net.encode_items(cand)[0]
    with_nan = net.geo_enc(r_c, geo.rt, mask, dist)
    zero_pen = dist.clone()
    zero_pen[torch.isnan(zero_pen)] = 0.0  # log1p(0) = 0: the same as "no distance information"
    torch.testing.assert_close(with_nan, net.geo_enc(r_c, geo.rt, mask, zero_pen))
    assert torch.isfinite(net(item, star, mask, cand, day, T_REF)).all()
    # gradients stay finite as well (a NaN distance must not poison the backward pass)
    net.train()
    net(item, star, mask, cand, day, T_REF).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    assert net.geo_enc.gamma_raw.grad is not None


def test_a_history_with_only_unknown_locations_still_attends_by_content():
    net = make_net(xy=np.full((N, 2), np.nan))
    item, star, mask, day = hist([H_A, H_B])
    y = net.score_two_tier(item, star, mask, torch.zeros(2, N, dtype=torch.bool), 6, day, T_REF)
    assert torch.isfinite(y).all()


# ---- candidates: positive item and negatives -----------------------------------------------------------------------

def test_every_candidate_is_reencoded_against_the_same_history_independently():
    net = make_net()
    item, star, mask, day = hist([H_A, H_B])
    cand = torch.tensor([[0, 5, 6, 8], [10, 11, 12, 13]])  # column 0 = observed item, the rest = negatives
    z = net(item, star, mask, cand, day, T_REF)
    for j in range(cand.shape[1]):  # scoring a candidate alone gives the same logit: no interaction between candidates
        torch.testing.assert_close(z[:, j], net(item, star, mask, cand[:, j:j + 1], day, T_REF)[:, 0],
                                   atol=1e-5, rtol=1e-4)
    shuffled = z[:, [3, 1, 0, 2]]
    torch.testing.assert_close(net(item, star, mask, cand[:, [3, 1, 0, 2]], day, T_REF), shuffled, atol=1e-5, rtol=1e-4)


def test_negatives_pass_through_the_geo_reencoder_and_train_it():
    net = make_net().train()
    item, star, mask, day = hist([H_A, H_B])
    cand = torch.tensor([[0, 5, 6, 8], [10, 11, 12, 13]])
    z = net(item, star, mask, cand, day, T_REF)
    with torch.no_grad():
        before = z[:, 1:].clone()
        net.geo_enc.gamma_raw.add_(2.0)  # a different gamma moves the negatives' scores: they use the geo branch
        assert not torch.allclose(net(item, star, mask, cand, day, T_REF)[:, 1:], before, atol=1e-6)
        net.geo_enc.gamma_raw.sub_(2.0)
    net.zero_grad()
    net(item, star, mask, cand, day, T_REF)[:, 1:].sum().backward()  # negatives alone reach geo and time
    for name in ("geo_enc.gamma_raw", "geo_enc.w_q.weight", "geo_enc.w_k.weight", "geo_enc.w_v.weight",
                 "geo_enc.norm.weight", "user_enc.pool_q.weight"):
        assert net.named_theta()[name].grad.abs().sum() > 0, name
    assert net.xy.grad is None and net.item_enc.txt.grad is None  # coordinates and text stay frozen inputs


def test_batch_logits_equal_the_direct_forward():
    net = make_net()
    item, star, mask, day = hist([H_A, H_B, H_A[:1]])
    cand = torch.tensor([[0, 5, 6, 8], [10, 11, 1, 13], [4, 4, 2, 3]])
    t_ref = torch.tensor([18000.0, 18100.0, 18200.0])
    torch.testing.assert_close(st_batch_logits(net, item, star, mask, cand, day, t_ref),
                               net(item, star, mask, cand, day, t_ref), atol=1e-5, rtol=1e-4)


def test_theta_covers_the_geo_parameters_and_all_trainable_ones():
    net = make_net()
    theta = net.named_theta()
    assert {id(p) for p in theta.values()} == {id(p) for p in net.parameters()}
    assert {"geo_enc.gamma_raw", "geo_enc.w_q.weight", "geo_enc.norm.weight"} <= set(theta)
    assert net.theta_sq_norm().item() == pytest.approx(sum(float((p.detach() ** 2).sum()) for p in theta.values()))
    assert set(make_net(use_geo=False).named_theta()) == {n for n in theta if not n.startswith("geo_enc.")}
    assert "xy" not in dict(net.named_parameters()) and "xy" in dict(net.named_buffers())


# ---- two-tier inference ------------------------------------------------------------------------------------------

def test_two_tier_reranks_only_the_top_m_unseen_items():
    net = make_net()
    with torch.no_grad():
        net.item_bias.weight.normal_(0, 0.7)
    item, star, mask, day = hist([H_A, H_B])
    seen = torch.zeros(2, N, dtype=torch.bool)
    for b, rows in enumerate([H_A, H_B]):
        seen[b, [i for i, _, _ in rows]] = True
    m = 5
    y = net.score_two_tier(item, star, mask, seen, m, day, T_REF)
    y1 = net.score_all(item, star, mask, hist_t=day, t_ref=T_REF)  # tier-1 scores (time-aware, no geo)
    for b in range(2):
        order = y1[b].masked_fill(seen[b], -1.0).argsort(descending=True)
        lifted = (y[b] > 1.0).nonzero().flatten().tolist()
        assert sorted(lifted) == sorted(order[:m].tolist())  # exactly the tier-1 top-M unseen items
        assert not seen[b][lifted].any()
        rest = [i for i in range(N) if i not in lifted]
        torch.testing.assert_close(y[b, rest], y1[b, rest])  # the others keep their tier-1 score
        assert y[b, lifted].min() > y[b, rest].max()  # every reranked item outranks every other one
        exact = torch.sigmoid(net(item[b:b + 1], star[b:b + 1], mask[b:b + 1], torch.tensor(lifted)[None],
                                  day[b:b + 1], T_REF))[0]
        torch.testing.assert_close(y[b, lifted] - 1.0, exact, atol=1e-5, rtol=1e-4)  # tier 2 = the exact geo score


def test_two_tier_with_m_larger_than_the_unseen_pool_never_lifts_seen_items():
    net = make_net()
    item, star, mask, day = hist([H_A])
    seen = torch.zeros(1, N, dtype=torch.bool)
    seen[0, [1, 4, 7, 9]] = True
    y = net.score_two_tier(item, star, mask, seen, 500, day, T_REF)
    assert (y[0, [1, 4, 7, 9]] < 1.0).all() and (y[0, ~seen[0]] > 1.0).all() and torch.isfinite(y).all()


# ---- STMVNR trainer ----------------------------------------------------------------------------------------------

def build_split(rows, n_users, n_items, lat=None, lon=None, target=()):
    u, i, s, t = (np.array(c) for c in zip(*rows, strict=True))
    X = sp.csr_matrix((s.astype(np.float32), (u, i)), shape=(n_users, n_items))
    T = sp.csr_matrix((t.astype(np.float32), (u, i)), shape=(n_users, n_items))
    tgt = pd.DataFrame(list(target), columns=["uidx", "iidx", "stars"])
    lat = np.full(n_items, 39.95) if lat is None else lat
    lon = np.full(n_items, -75.16) if lon is None else lon
    return Split(fit_end=FIT_END, target_end=pd.Timestamp("2019-07-01"), target=tgt,
                 users=np.arange(n_users).astype(str), items=np.array([f"i{k:02d}" for k in range(n_items)]),
                 X=X, T=T, item_lat=lat, item_lon=lon)


def make_split(seed: int = 0, nan_coords=()) -> Split:
    """Two item groups in two neighbourhoods; each user rates 8 items of its own group 4-5 stars, 2 of the other 1-2."""
    rng = np.random.default_rng(seed)
    rows, target = [], []
    for u in range(N_USERS):
        g = u % 2
        own, other = np.arange(HALF) + g * HALF, np.arange(HALF) + (1 - g) * HALF
        pick = rng.choice(own, 8, replace=False)
        target += [(u, int(i), 5) for i in rng.choice(np.setdiff1d(own, pick), 2, replace=False)]
        items = np.concatenate([pick, rng.choice(other, 2, replace=False)])
        stars = np.concatenate([rng.integers(4, 6, 8), rng.integers(1, 3, 2)])
        days = 18000 + rng.integers(0, 60, 10)
        rows += [(u, int(i), int(s), int(d)) for i, s, d in zip(items, stars, days, strict=True)]
    g_item = (np.arange(N_ITEMS) >= HALF).astype(float)
    lat = 39.95 + 0.002 * rng.random(N_ITEMS) + 0.05 * g_item
    lon = -75.16 + 0.002 * rng.random(N_ITEMS)
    lat[list(nan_coords)] = np.nan
    return build_split(rows, N_USERS, N_ITEMS, lat, lon, target)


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


@pytest.fixture(scope="module")
def fitted(split, feats) -> STMVNR:
    return STMVNR(feats, epochs=12, **SMALL).fit(split)


def test_training_reduces_the_loss_and_separates_the_two_groups(fitted, split):
    losses = [r["train_loss"] for r in fitted.fit_log]
    assert len(losses) == 12 and np.isfinite(losses).all() and np.mean(losses[-3:]) < 0.9 * np.mean(losses[:3])
    assert fitted.fit_info["missing_coordinates"] == 0 and fitted.name == "STMVNR"
    S = fitted.score(np.arange(N_USERS))
    assert np.isfinite(S).all() and S.shape == (N_USERS, N_ITEMS)
    unseen, group = np.asarray(split.X.todense()) == 0, np.arange(N_ITEMS) // HALF
    ranked = np.where(unseen, S, -np.inf).argsort(axis=1)[:, ::-1][:, :3]  # the three best unseen items per user
    own_group = (group[ranked] == (np.arange(N_USERS) % 2)[:, None]).mean()
    assert own_group > 0.75


def test_training_uses_the_example_time_as_reference_and_all_geo_parameters_get_trained(split, feats):
    m = STMVNR(feats, epochs=1, **{**SMALL, "lr": 1e-12}).fit(split)  # lr ~ 0: still the initial weights
    hist_index = HistoryIndex(split.X, split.T, SMALL["max_len"])
    ids = np.arange(0, hist_index.n_examples, 7)
    h = hist_index.batch(ids)
    ages = hist_index.t[ids][:, None] - h.t
    assert (ages[h.mask] > 0).all()  # strictly earlier histories: every training age is positive
    before = {n: p.detach().clone() for n, p in m.net.named_parameters()}
    m2 = STMVNR(feats, epochs=3, **SMALL).fit(split)
    moved = {n for n, p in m2.net.named_parameters() if not torch.equal(p, before[n])}
    assert {n for n in before if n.startswith("geo_enc.")} <= moved  # gamma, W_q, W_k, W_v and the LayerNorm all moved
    assert m2.net.geo_enc.gamma.item() > 0


def test_mvnr_and_stmvnr_are_independent_models(split, feats):
    mv = MVNR(feats, epochs=3, **SMALL).fit(split)
    snapshot = {n: p.detach().clone() for n, p in mv.net.named_parameters()}
    st = STMVNR(feats, epochs=3, **SMALL).fit(split)
    assert isinstance(st, MVNR) and type(mv.net) is MVNRNet and type(st.net) is STMVNRNet
    assert st.optimizer is not mv.optimizer and st.net is not mv.net
    assert {id(p) for p in st.net.parameters()}.isdisjoint({id(p) for p in mv.net.parameters()})
    assert set(snapshot) < {n for n, _ in st.net.named_parameters()}  # ST-MVNR only adds the geo re-encoder
    for n, p in mv.net.named_parameters():
        assert torch.equal(p, snapshot[n]), n  # fitting ST-MVNR left the MVNR weights untouched
    assert not any(torch.equal(p, dict(st.net.named_parameters())[n]) for n, p in mv.net.named_parameters()
                   if n.startswith("item_bias"))
    with pytest.raises(TypeError, match="unknown MVNR parameters"):
        MVNR(feats, half_life=100.0)  # the ST parameters do not exist on MVNR
    with pytest.raises(TypeError, match="unknown STMVNR parameters"):
        STMVNR(feats, learning_rate=1.0)


def test_training_is_deterministic_for_a_seed(split, feats):
    a = STMVNR(feats, epochs=3, **SMALL).fit(split)
    b = STMVNR(feats, epochs=3, **SMALL).fit(split)
    for (n, pa), (_, pb) in zip(a.net.named_parameters(), b.net.named_parameters(), strict=True):
        assert torch.equal(pa, pb), n
    assert [r["train_loss"] for r in a.fit_log] == [r["train_loss"] for r in b.fit_log]
    c = STMVNR(feats, epochs=3, seed=SEED + 1, **SMALL).fit(split)
    assert any(not torch.equal(pa, pc) for pa, pc in zip(a.net.parameters(), c.net.parameters(), strict=True))


def test_missing_item_coordinates_in_the_data_are_counted_and_harmless():
    s = make_split(nan_coords=[2, 5, 17])
    m = STMVNR(make_features(s), epochs=2, **SMALL).fit(s)
    assert m.fit_info["missing_coordinates"] == 3 and torch.isfinite(m.net.xy[[0, 1]]).all()
    assert torch.isnan(m.net.xy[[2, 5, 17]]).all()
    assert all(np.isfinite(r["train_loss"]) for r in m.fit_log)
    S = m.score(np.arange(10))
    assert np.isfinite(S).all() and np.isfinite(m.predict_ratings(np.arange(10), np.arange(10))).all()


def test_scoring_interface_reference_day_and_required_review_times(fitted, split):
    u = np.arange(10)
    S = fitted.score(u)
    ref = day_of(split.fit_end)
    np.testing.assert_allclose(S, fitted.score_history(split.X[u], split.T[u], t_ref=ref), atol=1e-6)  # default t_ref
    assert fitted.net.training is False
    with pytest.raises(ValueError, match="review times"):
        fitted.score_history(split.X[u])
    with pytest.raises(ValueError, match="item columns"):
        fitted.score_history(sp.csr_matrix((2, N_ITEMS + 1), dtype=np.float32), sp.csr_matrix((2, N_ITEMS + 1)))
    with pytest.raises(ValueError, match="m must be"):
        fitted.score_history(split.X[u], split.T[u], m=0)
    with pytest.raises(RuntimeError, match="not fitted"):
        STMVNR(make_features(split), **SMALL).score(u)
    bad = sp.csr_matrix(split.X[:2].copy())
    bad.data[0] = 2.5
    with pytest.raises(ValueError, match="history"):
        fitted.score_history(bad, split.T[:2])
    late = fitted.score_history(split.X[u], split.T[u], t_ref=ref + 5000.0)  # old histories: different weights
    assert np.isfinite(late).all() and not np.allclose(late, S)


def test_ranking_scores_are_finite_with_lifted_top_m_and_masked_seen_items(fitted, split):
    u = np.arange(12)
    S = fitted.score_history(split.X[u], split.T[u], m=7)
    seen = np.asarray(split.X[u].todense()) > 0
    assert np.isfinite(S).all()
    assert ((S > 1.0) & ~seen).sum(axis=1).tolist() == [7] * 12  # exactly M reranked items, all of them unseen
    assert (S[seen] < 1.0).all()
    full = fitted.score_history(split.X[u], split.T[u], m=N_ITEMS)  # M >= pool: every unseen item reranked
    assert ((full > 1.0) == ~seen).all()


def test_predict_ratings_are_exact_clipped_five_times_y_hat(fitted, split):
    u = np.repeat(np.arange(6), N_ITEMS)
    i = np.tile(np.arange(N_ITEMS), 6)
    r = fitted.predict_ratings(u, i)
    assert r.shape == (len(u),) and np.isfinite(r).all() and r.min() >= 1.0 and r.max() <= 5.0
    full = fitted.score_history(split.X[:6], split.T[:6], m=N_ITEMS)
    pick = (np.asarray(split.X[:6].todense()) == 0).reshape(-1)  # row-major like u / i; reranked = 1 + y_geo
    y_geo = (full - 1.0).reshape(-1)
    np.testing.assert_allclose(r[pick], np.clip(5.0 * y_geo[pick], 1.0, 5.0), atol=1e-4)
    with pytest.raises(ValueError, match="CF item columns"):
        fitted.predict_ratings(np.array([0]), np.array([N_ITEMS]))
    with pytest.raises(ValueError, match="same length"):
        fitted.predict_ratings(np.array([0, 1]), np.array([0]))
    assert np.isfinite(fitted.predict_ratings(u, i, t_ref=day_of(split.fit_end) + 3000.0)).all()


def test_empty_history_users_are_finite_end_to_end(fitted):
    empty = sp.csr_matrix((3, N_ITEMS), dtype=np.float32)
    S = fitted.score_history(empty, empty.copy())
    assert np.isfinite(S).all() and np.array_equal(S[0], S[1])
    with torch.no_grad():
        _, b = fitted.net.encode_all()
        expected = torch.sigmoid(b + fitted.net.b0).numpy()
    reranked = S[0] > 1.0
    assert reranked.all()  # nothing is seen and m (200) >= N_ITEMS: every item went through tier 2
    np.testing.assert_allclose(S[0][reranked] - 1.0, expected[reranked], atol=1e-5)  # bias only (g_c = 0, u = 0)


def test_empty_histories_inside_a_training_batch_keep_the_loss_finite():
    rows = [(0, 3, 4, 100), (1, 0, 5, 100), (1, 1, 3, 101), (2, 5, 2, 90), (2, 6, 4, 95)]  # users 0, 1: a first review
    s = build_split(rows, 3, N_ITEMS)
    m = STMVNR(make_features(s), epochs=3, **SMALL).fit(s)
    assert m.fit_info["history"]["empty_rate"] > 0 and all(np.isfinite(r["train_loss"]) for r in m.fit_log)
    assert all(torch.isfinite(p).all() for p in m.net.parameters())


def test_early_stopping_works_with_the_real_evaluator_and_restores_the_best_checkpoint(split, feats):
    ev = Evaluator(split, max_users=5)
    m = STMVNR(feats, max_epochs=4, patience=2, **SMALL).fit(split, evaluator=ev)
    assert m.best_epoch is not None and len(m.fit_log) <= 4 and all(r["eval_users"] == 5 for r in m.fit_log)
    row, _ = ev.evaluate(m)
    assert row["ndcg@10"] == pytest.approx(m.best_ndcg, abs=1e-9)  # the restored weights reproduce the best epoch


def test_parameter_validation(feats):
    for bad in (dict(half_life=0.0), dict(gamma_init=0.0), dict(m=0)):
        with pytest.raises(ValueError):
            STMVNR(feats, **bad)
    p = STMVNR(feats, half_life=180.0, m=300, **SMALL).params
    assert (p["half_life"], p["m"], p["gamma_init"]) == (180.0, 300, 1.0)
