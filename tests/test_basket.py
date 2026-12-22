import numpy as np
import pytest
import scipy.sparse as sp

from basket.data import interaction_matrix, popularity, split_repeat_new
from basket.evaluate import (
    _popularity_deciles, basket_stats, precision_at_k, recall_at_k, topk,
)
from basket.models import (
    ALS, Blend, CoPurchaseGraph, PersonalRecency, PersonalTopK, Popularity,
    _prune_rows,
)


def hist2():
    # two customers; customer 0 is a creature of habit
    return [
        [np.array([0, 1]), np.array([0, 1]), np.array([0, 2])],
        [np.array([3, 4]), np.array([4, 5])],
    ]


# -------------------------------------------------------------------- data
def test_interaction_matrix_counts_repeats():
    X = interaction_matrix(hist2(), 6)
    assert X.shape == (2, 6)
    assert X[0, 0] == 3        # customer 0 bought item 0 in all three baskets
    assert X[0, 1] == 2
    assert X[1, 4] == 2


def test_popularity_counts_baskets_not_customers():
    pop = popularity(hist2(), 6)
    assert pop[0] == 3
    assert pop[4] == 2
    assert pop[5] == 1


def test_split_repeat_new_separates_correctly():
    hist = [[np.array([0, 1]), np.array([0, 2])]]
    target = [np.array([0, 2, 7])]
    rep, new = split_repeat_new(hist, target)
    assert sorted(rep[0]) == [0, 2]
    assert sorted(new[0]) == [7]


def test_basket_stats_shares_sum_to_one():
    hist = [[np.array([0, 1])], [np.array([2])]]
    target = [np.array([0, 9]), np.array([2])]
    rep, new = split_repeat_new(hist, target)
    s = basket_stats(target, rep, new)
    assert s["share_of_items_already_bought_by_that_customer"] + \
        s["share_of_items_new_to_that_customer"] == pytest.approx(1.0)
    assert s["baskets_with_no_new_item"] == pytest.approx(0.5)


# ---------------------------------------------------------------- metrics
def test_topk_orders_and_excludes():
    s = np.array([0.1, 0.9, 0.5, 0.7])
    assert list(topk(s, 2)) == [1, 3]
    assert list(topk(s, 2, exclude=np.array([1]))) == [3, 2]


def test_recall_and_precision():
    pred = np.array([1, 2, 3])
    truth = np.array([2, 9])
    assert recall_at_k(pred, truth) == pytest.approx(0.5)
    assert precision_at_k(pred, truth, 3) == pytest.approx(1 / 3)


def test_recall_is_nan_on_an_empty_target():
    assert np.isnan(recall_at_k(np.array([1]), np.array([], dtype=int)))


def test_popularity_deciles_put_bestsellers_last():
    counts = np.arange(100)
    d = _popularity_deciles(counts)
    assert d[0] == 0 and d[-1] == 9
    assert d.max() == 9 and d.min() == 0


# ----------------------------------------------------------------- models
def test_personal_topk_scores_only_bought_items():
    X = interaction_matrix(hist2(), 6)
    m = PersonalTopK(X)
    s = m.score(0, np.array([0, 1, 2]))
    assert s[0] == 3
    assert s[3] == 0            # customer 0 never bought item 3


def test_personal_model_cannot_recommend_anything_new():
    """The headline result in one test: it scores zero on unseen items."""
    X = interaction_matrix(hist2(), 6)
    s = PersonalTopK(X).score(0, np.array([0, 1, 2]))
    unseen = [3, 4, 5]
    assert all(s[i] == 0 for i in unseen)


def test_recency_weights_recent_baskets_more():
    h = [[np.array([0]), np.array([1])]]
    m = PersonalRecency(h, 3, half_life=1.0)
    s = m.score(0, np.array([0, 1]))
    assert s[1] > s[0]


def test_popularity_model_is_user_independent():
    m = Popularity(np.array([5.0, 1.0, 0.0]))
    a = m.score(0, np.array([0]))
    b = m.score(1, np.array([2]))
    assert np.array_equal(a, b)


def test_prune_rows_keeps_the_largest():
    S = sp.csr_matrix(np.array([[0, 3, 1, 2], [4, 0, 0, 1]], dtype=np.float32))
    P = _prune_rows(S, 2).toarray()
    assert sorted(P[0][P[0] > 0]) == [2, 3]
    assert sorted(P[1][P[1] > 0]) == [1, 4]


def test_copurchase_graph_links_co_occurring_items():
    # items 0 and 1 always appear together; item 5 never with them
    B = sp.csr_matrix(np.array([
        [1, 1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 1],
    ], dtype=np.float32))
    keep = np.array([0, 1, 5])
    g = CoPurchaseGraph(B, 6, keep, topk=5)
    s = g.score(0, np.array([0]))
    assert s[1] > 0
    assert s[5] == 0


def test_copurchase_ignores_items_outside_the_graph():
    B = sp.csr_matrix(np.eye(4, dtype=np.float32))
    g = CoPurchaseGraph(B, 4, np.array([0, 1]), topk=2)
    assert g.score(0, np.array([3])).sum() == 0


def test_als_runs_and_shapes_match():
    X = interaction_matrix(hist2(), 6)
    m = ALS(X, factors=4, iters=2, seed=0)
    s = m.score(0, np.array([0]))
    assert s.shape == (6,)
    assert np.isfinite(s).all()


def test_blend_puts_personal_items_first():
    X = interaction_matrix(hist2(), 6)
    personal = PersonalTopK(X)
    pop = Popularity(np.array([0, 0, 0, 0, 0, 100.0]))
    b = Blend(personal, pop, "blend")
    s = b.score(0, np.array([0, 1, 2]))
    # item 5 is wildly popular but unseen; item 0 is a personal staple
    assert s[0] > s[5]
