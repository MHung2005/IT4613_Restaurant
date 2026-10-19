import numpy as np
import pytest

from recsys.eval import metrics as M


def test_topk_sorted():
    s = np.array([[0.1, 0.9, 0.5, 0.7]])
    assert M.topk_from_scores(s, 3).tolist() == [[1, 3, 2]]


def test_ranking_metrics_hand_computed():
    # ranked list [a, b, c], relevant = {a, c}, k = 3
    hits = np.array([[True, False, True]])
    m = M.ranking_metrics(hits, np.array([2]), 3)
    assert m["recall@3"][0] == pytest.approx(1.0)
    assert m["precision@3"][0] == pytest.approx(2 / 3)
    assert m["hr@3"][0] == 1.0
    dcg = 1 + 1 / np.log2(4)
    idcg = 1 + 1 / np.log2(3)
    assert m["ndcg@3"][0] == pytest.approx(dcg / idcg)
    assert m["map@3"][0] == pytest.approx((1 + 2 / 3) / 2)


def test_ranking_metrics_no_hits():
    m = M.ranking_metrics(np.zeros((1, 5), bool), np.array([3]), 5)
    assert m["ndcg@5"][0] == 0 and m["recall@5"][0] == 0 and m["map@5"][0] == 0


def test_more_relevant_than_k_caps_ideal():
    m = M.ranking_metrics(np.ones((1, 2), bool), np.array([10]), 2)
    assert m["ndcg@2"][0] == pytest.approx(1.0)
    assert m["map@2"][0] == pytest.approx(1.0)
    assert m["recall@2"][0] == pytest.approx(0.2)


def test_ild_identical_items_zero():
    v = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert M.intra_list_diversity(np.array([[0, 1]]), v)[0] == pytest.approx(0.0)
    assert M.intra_list_diversity(np.array([[0, 2]]), v)[0] == pytest.approx(1.0)
