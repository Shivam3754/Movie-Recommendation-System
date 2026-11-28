from __future__ import annotations

import numpy as np
import pytest

from movierec import metrics


def test_rating_errors():
    truth, prediction = np.array([1.0, 3.0, 5.0]), np.array([2.0, 3.0, 3.0])
    assert metrics.rmse(truth, prediction) == pytest.approx(np.sqrt(5 / 3))
    assert metrics.mae(truth, prediction) == pytest.approx(1.0)


def test_ranking_metrics_match_hand_computed_values():
    recommended = np.array(
        [
            [7, 8, 9],  # both relevant items at the top: perfect
            [1, 7, 2],  # one hit, at rank 2
            [1, 2, 3],  # no hits
        ]
    )
    relevant = [np.array([8, 7]), np.array([7, 30, 40, 50]), np.array([99])]
    result = metrics.ranking_metrics(recommended, relevant, k=3)
    np.testing.assert_allclose(result["precision"], [2 / 3, 1 / 3, 0])
    np.testing.assert_allclose(result["recall"], [1.0, 0.25, 0])
    np.testing.assert_allclose(result["hit_rate"], [1, 1, 0])
    ideal_for_three = 1 + 1 / np.log2(3) + 1 / np.log2(4)  # 4 relevant items, k = 3
    np.testing.assert_allclose(result["ndcg"], [1.0, (1 / np.log2(3)) / ideal_for_three, 0])


def test_ranking_metrics_only_look_at_the_first_k_items():
    result = metrics.ranking_metrics(np.array([[1, 2, 3, 4]]), [np.array([4])], k=3)
    assert result["hit_rate"][0] == 0


def test_ranking_metrics_validate_their_inputs():
    with pytest.raises(ValueError, match="at least one relevant"):
        metrics.ranking_metrics(np.array([[1, 2]]), [np.array([], dtype=int)], k=2)
    with pytest.raises(ValueError, match="one relevant set"):
        metrics.ranking_metrics(np.array([[1, 2], [3, 4]]), [np.array([1])], k=2)


def test_catalog_coverage_and_long_tail_share():
    recommended = np.array([[0, 1], [0, 5]])
    assert metrics.catalog_coverage(recommended, n_items=6) == pytest.approx(0.5)
    popularity = np.array([100, 50, 0, 10, 5, 1, 1, 1, 1, 1, 1])  # 10 rated movies
    # the head is the single most-rated movie (10%), item 0: 2 of 4 slots are outside it
    assert metrics.long_tail_share(recommended, popularity) == pytest.approx(0.5)


def test_novelty_is_higher_for_rarely_rated_movies():
    popularity = np.array([100, 1])
    assert metrics.novelty(np.array([[0]]), popularity, n_users=100) == pytest.approx(0.0)
    assert metrics.novelty(np.array([[1]]), popularity, n_users=100) == pytest.approx(np.log2(100))


def test_intra_list_diversity_runs_from_identical_to_unrelated():
    features = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert metrics.intra_list_diversity(np.array([[0, 1]]), features) == pytest.approx(0.0)
    assert metrics.intra_list_diversity(np.array([[0, 2]]), features) == pytest.approx(1.0)


def test_bootstrap_ci_brackets_the_mean_and_is_reproducible():
    values = np.random.default_rng(0).normal(0.3, 0.1, 500)
    mean, low, high = metrics.bootstrap_ci(values)
    assert low < mean < high
    assert mean == pytest.approx(values.mean())
    assert metrics.bootstrap_ci(values) == (mean, low, high)
    assert high - low < 0.03  # standard error ~ 0.1 / sqrt(500)


def test_paired_bootstrap_detects_which_model_is_better():
    rng = np.random.default_rng(1)
    base = rng.random(400)
    better = metrics.paired_bootstrap(base + 0.05, base)
    assert better["mean_difference"] == pytest.approx(0.05)
    assert better["ci_low"] > 0
    assert better["share_of_resamples_a_not_better"] == 0
    tie = metrics.paired_bootstrap(base + np.tile([0.01, -0.01], 200), base)
    assert tie["mean_difference"] == pytest.approx(0.0, abs=1e-12)
    assert tie["ci_low"] < 0 < tie["ci_high"]
