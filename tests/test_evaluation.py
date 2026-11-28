from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from movierec.evaluation import evaluate_ranking, evaluate_rating, relevant_items, top_k_items
from movierec.experiments import make_splits
from movierec.models import EASE, GlobalMean, Popularity
from movierec.models.base import Recommender


@pytest.fixture(scope="module")
def splits(ml):
    return make_splits(ml)


class Oracle(Recommender):
    """Knows the answers: scores exactly the held-out movies the user liked."""

    def __init__(self, answers: sp.csr_matrix):
        self.answers = answers

    def score(self, users):
        return self.answers[np.asarray(users)].toarray()


def test_top_k_items_orders_best_first_and_skips_excluded():
    scores = np.array([[0.1, 0.9, 0.5, 0.7], [3.0, 2.0, 1.0, 0.0]])
    exclude = sp.csr_matrix(np.array([[0, 1, 0, 0], [0, 0, 0, 0]]))
    np.testing.assert_array_equal(top_k_items(scores, 2, exclude), [[3, 2], [0, 1]])
    assert scores[0, 1] == 0.9  # the caller's scores are left alone


def test_an_oracle_gets_perfect_ndcg(splits):
    relevant = relevant_items(splits.test, splits.train, threshold=4)
    rows = np.concatenate([[u] * len(items) for u, items in relevant.items()])
    cols = np.concatenate(list(relevant.values()))
    answers = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=splits.train.R.shape)
    result = evaluate_ranking(Oracle(answers), splits.train, splits.test, k=5)
    assert result.summary["ndcg"] == pytest.approx(1.0)
    assert result.summary["hit_rate"] == 1.0
    assert result.summary["users_evaluated"] == len(relevant)
    assert result.recommendations.shape == (len(relevant), 5)
    assert list(result.per_user.columns) == ["user", "precision", "recall", "ndcg", "hit_rate"]


def test_personalised_model_beats_popularity_on_held_out_ratings(splits):
    popular = evaluate_ranking(Popularity().fit(splits.train), splits.train, splits.test).summary
    ease = evaluate_ranking(EASE(l2=50).fit(splits.train), splits.train, splits.test).summary
    assert ease["ndcg"] > popular["ndcg"] + 0.05
    assert ease["coverage"] > popular["coverage"]
    for summary in (popular, ease):
        assert 0 <= summary["long_tail_share"] <= 1
        assert summary["novelty_bits"] > 0


def test_evaluate_rating_matches_a_direct_computation(splits):
    model = GlobalMean().fit(splits.train)
    result = evaluate_rating(model, splits.train, splits.test)
    truth = splits.test["rating"].to_numpy(float)
    assert result["rmse"] == pytest.approx(
        np.sqrt(np.mean((truth - splits.train.global_mean) ** 2))
    )
    assert result["ratings_evaluated"] == len(splits.test)
