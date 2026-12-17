import math

import pytest

from recommender.metrics import ndcg_at_k, precision_at_k, recall_at_k, rmse


def test_rmse_is_zero_for_perfect_predictions():
    assert rmse([1, 2, 3], [1, 2, 3]) == 0.0


def test_rmse_known_value():
    # errors are 1 and -1, so the mean squared error is 1
    assert rmse([2, 2], [1, 3]) == 1.0


def test_rmse_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        rmse([1, 2], [1])


def test_precision_counts_hits_in_top_k_only():
    assert precision_at_k([1, 2, 3, 4], relevant={1, 4}, k=2) == 0.5


def test_recall_divides_by_number_of_relevant_items():
    assert recall_at_k([1, 2, 3], relevant={1, 9, 10, 11}, k=3) == 0.25


def test_ndcg_is_one_when_hits_are_ranked_first():
    assert ndcg_at_k([5, 6, 7], relevant={5, 6}, k=3) == pytest.approx(1.0)


def test_ndcg_rewards_earlier_hits():
    early = ndcg_at_k([5, 1, 2], relevant={5}, k=3)
    late = ndcg_at_k([1, 2, 5], relevant={5}, k=3)
    assert early == 1.0
    assert late == pytest.approx(1 / math.log2(4))
