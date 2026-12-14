import numpy as np
import pytest
import torch

from recsys.models.mvnr_net import MVNRConfig, MVNRNet

N, D, HEADS = 15, 16, 4


def make_net(seed: int = 0, d: int = D, dropout: float = 0.1, hidden: int | None = None) -> MVNRNet:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cat = (rng.random((N, 6)) < 0.3).astype(np.float32)
    attr = (rng.random((N, 5)) < 0.5).astype(np.float32)
    txt = rng.normal(size=(N, 384)).astype(np.float32)  # stands in for frozen Sentence-BERT vectors
    return MVNRNet(cat, attr, txt, MVNRConfig(d=d, heads=HEADS, dropout=dropout, hidden=hidden))


def hist(rows, length: int | None = None, pad_item: int = 0, pad_star: float = 0.0):
    """rows: one list of (item, star) per user -> (item, star, mask) tensors, padded at the end."""
    length = length or max(1, max(len(r) for r in rows))
    item = torch.full((len(rows), length), pad_item, dtype=torch.long)
    star = torch.full((len(rows), length), pad_star)
    mask = torch.zeros((len(rows), length), dtype=torch.bool)
    for b, r in enumerate(rows):
        for k, (i, s) in enumerate(r):
            item[b, k], star[b, k], mask[b, k] = i, s, True
    return item, star, mask


H_A = [(1, 5.0), (4, 2.0), (7, 4.0), (9, 1.0)]
H_B = [(2, 3.0), (3, 5.0)]


def randomize_biases(net: MVNRNet) -> None:
    with torch.no_grad():
        net.item_bias.weight.normal_(0, 0.5)
        net.b0.fill_(0.3)


def test_shapes_and_ranges():
    net = make_net().eval()
    hi, hs, hm = hist([H_A, H_B])
    r, b = net.encode_items(torch.tensor([[0, 1, 2], [3, 4, 5]]))
    assert r.shape == (2, 3, D) and b.shape == (2, 3)
    R, bias = net.encode_all()
    assert R.shape == (N, D) and bias.shape == (N,)
    u = net.encode_user(hi, hs, hm)
    assert u.shape == (2, D)
    cand = torch.tensor([[0, 5, 6], [8, 9, 10]])
    assert net(hi, hs, hm, cand).shape == (2, 3)
    y = net.score_all(hi, hs, hm)
    assert y.shape == (2, N) and ((y > 0) & (y < 1)).all()
    rating = net.to_rating(y)
    assert rating.min() >= 1.0 and rating.max() <= 5.0


def test_view_weights_form_a_convex_combination():
    net = make_net().eval()
    ids = torch.arange(N)
    v, alpha = net.item_enc.views(ids)
    assert v.shape == (N, 3, D) and alpha.shape == (N, 3)
    torch.testing.assert_close(alpha.sum(-1), torch.ones(N))
    assert (alpha > 0).all()
    torch.testing.assert_close(net.item_enc(ids), (alpha.unsqueeze(-1) * v).sum(1))
    # the categories and text views pass through ReLU: non-negative; the attribute MLP has no output activation
    assert (v[:, 0] >= 0).all() and (v[:, 2] >= 0).all() and (v[:, 1] < 0).any()


def test_empty_history_gives_zero_user_and_bias_only_scores():
    net = make_net().eval()
    randomize_biases(net)
    hi, hs, hm = hist([[], H_B])
    u = net.encode_user(hi, hs, hm)
    assert torch.isfinite(u).all() and (u[0] == 0).all() and u[1].abs().sum() > 0
    cand = torch.tensor([[3, 6, 11], [3, 6, 11]])
    z = net(hi, hs, hm, cand)
    assert torch.isfinite(z).all()
    expected = net.item_bias(cand[0]).squeeze(-1) + net.b0  # y_hat = sigmoid(b_c + b_0) when u = 0
    torch.testing.assert_close(z[0], expected)
    allempty = hist([[], []], length=4)
    assert (net.encode_user(*allempty) == 0).all() and torch.isfinite(net.score_all(*allempty)).all()


@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode])
def test_empty_history_is_finite_in_inference_paths(mode):
    # The no-grad / inference path of nn.MultiheadAttention is where a fully masked row turns into NaN.
    net = make_net().eval()
    hi, hs, hm = hist([[], H_B, []], length=4)
    with mode():
        u = net.encode_user(hi, hs, hm)
        y = net.score_all(hi, hs, hm)
    assert torch.isfinite(u).all() and (u[[0, 2]] == 0).all()
    assert torch.isfinite(y).all()


def test_empty_rows_do_not_poison_gradients_in_train_mode():
    net = make_net().train()
    hi, hs, hm = hist([[], H_A, []])
    cand = torch.tensor([[1, 2], [3, 4], [5, 6]])
    loss = torch.nn.functional.binary_cross_entropy_with_logits(net(hi, hs, hm, cand), torch.ones(3, 2))
    loss.backward()
    assert torch.isfinite(loss)
    for name, p in net.named_theta().items():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_rows_of_a_batch_are_independent_of_empty_neighbours():
    net = make_net().eval()
    alone = net.encode_user(*hist([H_A]))
    mixed = net.encode_user(*hist([[], H_A, H_B, []], length=6))
    torch.testing.assert_close(mixed[1], alone[0], atol=1e-6, rtol=1e-5)


def test_padding_length_and_padding_content_do_not_change_the_user():
    net = make_net().eval()
    base = net.encode_user(*hist([H_A, H_B]))
    longer = net.encode_user(*hist([H_A, H_B], length=9))
    torch.testing.assert_close(longer, base, atol=1e-6, rtol=1e-5)
    junk = net.encode_user(*hist([H_A, H_B], length=9, pad_item=13, pad_star=42.0))  # garbage in the masked slots
    torch.testing.assert_close(junk, base, atol=1e-6, rtol=1e-5)


def test_user_vector_does_not_depend_on_history_order():
    net = make_net().eval()  # no positional information in the spec: the encoder is permutation invariant
    perm = [H_A[2], H_A[0], H_A[3], H_A[1]]
    torch.testing.assert_close(net.encode_user(*hist([H_A])), net.encode_user(*hist([perm])), atol=1e-5, rtol=1e-4)


def test_user_vector_depends_on_the_stars_and_on_the_items():
    net = make_net().eval()
    base = net.encode_user(*hist([H_A]))
    flipped = net.encode_user(*hist([[(i, 6.0 - s) for i, s in H_A]]))  # same restaurants, mirrored ratings
    other = net.encode_user(*hist([[(i + 1, s) for i, s in H_A]]))
    assert not torch.allclose(base, flipped, atol=1e-4) and not torch.allclose(base, other, atol=1e-4)


def test_predictor_matches_the_formula_and_the_cached_batch_scoring():
    net = make_net().eval()
    randomize_biases(net)
    hi, hs, hm = hist([H_A, H_B, []], length=5)
    with torch.no_grad():
        u = net.encode_user(hi, hs, hm)
        R, b = net.encode_all()
        cand = torch.arange(N).repeat(3, 1)
        z = net(hi, hs, hm, cand)
        manual = u @ R.T + b + net.b0
        torch.testing.assert_close(z, manual, atol=1e-5, rtol=1e-4)
        y_full = net.score_all(hi, hs, hm)  # sigmoid(U R^T + 1 b^T + b_0), encoders run once
        torch.testing.assert_close(y_full, torch.sigmoid(z), atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(net.score_all(hi, hs, hm, R, b), y_full)  # an explicit cache gives the same scores
        torch.testing.assert_close(net.encode_user(hi, hs, hm, R), u, atol=1e-6, rtol=1e-5)
    y = torch.tensor([0.05, 0.5, 0.99, 1.0, 0.2])
    torch.testing.assert_close(MVNRNet.to_rating(y), torch.tensor([1.0, 2.5, 4.95, 5.0, 1.0]))


def test_item_bias_is_a_free_per_item_scalar_starting_at_zero():
    net = make_net().eval()
    assert isinstance(net.item_bias, torch.nn.Embedding) and net.item_bias.weight.shape == (N, 1)
    assert (net.item_bias.weight == 0).all() and net.b0.item() == 0.0
    y = net.score_all(*hist([[], []], length=3))  # u = 0 and every bias 0: sigmoid(0)
    torch.testing.assert_close(y, torch.full((2, N), 0.5))


def test_dropout_acts_only_in_train_mode():
    net = make_net(dropout=0.5)
    hi, hs, hm = hist([H_A, H_B])
    net.eval()
    torch.testing.assert_close(net.encode_user(hi, hs, hm), net.encode_user(hi, hs, hm))
    net.train()
    assert not torch.allclose(net.encode_user(hi, hs, hm), net.encode_user(hi, hs, hm))


def test_theta_lists_every_trainable_parameter_exactly_once_and_no_buffer():
    net = make_net()
    theta = net.named_theta()
    assert {id(p) for p in net.parameters()} == {id(p) for p in theta.values()}
    assert len(theta) == len(list(net.parameters())) == len({id(p) for p in theta.values()})
    for name in ("item_bias.weight", "b0", "user_enc.star_emb.weight", "user_enc.norm_in.weight",
                 "user_enc.norm_out.bias", "item_enc.view_w.weight", "item_enc.view_q.weight",
                 "user_enc.mhsa.in_proj_weight", "user_enc.pool_q.weight", "item_enc.attr_mlp.0.weight"):
        assert name in theta, name
    assert not any(p.requires_grad is False for p in theta.values())
    assert not {"item_enc.cat", "item_enc.attr", "item_enc.txt"} & set(theta)  # frozen inputs are not regularised
    assert {"item_enc.cat", "item_enc.attr", "item_enc.txt"} <= set(net.state_dict())  # but they are saved/restored
    assert all(not b.requires_grad for b in net.buffers())
    manual = sum(float((p.detach() ** 2).sum()) for p in theta.values())
    assert net.theta_sq_norm().item() == pytest.approx(manual, rel=1e-5)


def test_gradients_reach_the_parameters_that_should_learn():
    net = make_net().train()
    hi, hs, hm = hist([H_A, H_B, H_A])
    cand = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 10]])
    loss = torch.nn.functional.binary_cross_entropy_with_logits(net(hi, hs, hm, cand), torch.full((3, 3), 0.6))
    loss.backward()
    for name, p in net.named_theta().items():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    for name in ("b0", "item_bias.weight", "user_enc.star_emb.weight", "user_enc.mhsa.in_proj_weight",
                 "user_enc.pool_q.weight", "item_enc.view_q.weight"):
        assert net.named_theta()[name].grad.abs().sum() > 0, name
    assert net.item_enc.cat.grad is None and net.item_enc.txt.grad is None  # frozen features


def test_invalid_inputs_and_unimplemented_st_flags_raise():
    net = make_net().eval()
    hi, hs, hm = hist([H_A])
    for bad in (0.0, 6.0, 5.5):
        hs_bad = hs.clone()
        hs_bad[0, 1] = bad
        with pytest.raises(ValueError, match="stars"):
            net.encode_user(hi, hs_bad, hm)
    with pytest.raises(NotImplementedError):
        MVNRConfig(use_time=True)
    with pytest.raises(NotImplementedError):
        MVNRConfig(use_geo=True)
    with pytest.raises(ValueError, match="multiple of heads"):
        MVNRConfig(d=18, heads=4)
    with pytest.raises(ValueError, match="dropout"):
        MVNRConfig(dropout=1.0)
    with pytest.raises(ValueError, match="one row per item"):
        MVNRNet(np.zeros((3, 2)), np.zeros((4, 2)), np.zeros((3, 384)))


def test_wider_attribute_mlp_and_other_embedding_sizes_work():
    net = make_net(d=32, hidden=48).eval()
    assert net.encode_user(*hist([H_A, H_B])).shape == (2, 32)
    assert net.item_enc.attr_mlp[0].out_features == 48
