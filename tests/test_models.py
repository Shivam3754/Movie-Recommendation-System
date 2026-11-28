from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.linear_model import Ridge

from movierec.evaluation import evaluate_rating
from movierec.experiments import catalog_ids, make_splits
from movierec.features import content_features
from movierec.interactions import Interactions
from movierec.models import (
    EASE,
    BiasBaseline,
    BiasedMF,
    ClusterCF,
    ContentBased,
    GlobalMean,
    ItemKNN,
    ItemKNNRating,
    Popularity,
    PureSVD,
    TopRated,
)
from movierec.models.base import popularity_tiebreak
from movierec.models.neighbors import cosine_item_similarity, keep_top_k_per_column


@pytest.fixture(scope="module")
def splits(ml):
    return make_splits(ml)


def _ranking_models(ml):
    _, item_ids = catalog_ids(ml)
    content = content_features(ml.movies.set_index("movie_id").loc[item_ids].reset_index())
    return [
        Popularity(),
        TopRated(prior_strength=10),
        ContentBased(content),
        ItemKNN(k=20, shrinkage=5),
        PureSVD(n_factors=6),
        BiasedMF(n_factors=4, n_iter=5),
        EASE(l2=50),
        ClusterCF(ml.movies, n_clusters=4),
    ]


@pytest.mark.parametrize("index", range(8))
def test_every_ranking_model_scores_the_whole_catalogue(ml, splits, index):
    model = _ranking_models(ml)[index].fit(splits.train)
    users = np.arange(10)
    scores = model.score(users)
    assert scores.shape == (10, splits.train.n_items)
    top = model.recommend(0, k=5)
    assert len(set(top)) == 5
    assert not set(top) & set(splits.train.R[0].indices)  # nothing the user already rated
    if model.supports_fold_in:  # a new user with the same ratings gets the same scores
        np.testing.assert_allclose(model.score_rows(splits.train.R[users]), scores, rtol=1e-5)


@pytest.mark.parametrize("model", [EASE(l2=50), ItemKNN(k=20), PureSVD(n_factors=6)])
def test_collaborative_models_learn_the_taste_groups(splits, movie_group, user_group, model):
    model.fit(splits.train)
    in_group = []
    for user in range(40):
        top = model.recommend(user, k=3)
        in_group.append(np.mean(movie_group[top] == user_group[user]))
    assert np.mean(in_group) > 0.8


def test_ease_is_exact_ridge_regression_with_a_zero_diagonal(interactions):
    X = interactions.X[:, :20]
    data = Interactions(sp.csr_matrix(X), interactions.user_ids, interactions.item_ids[:20])
    model = EASE(l2=30.0).fit(data)
    B = model.weights_
    np.testing.assert_array_equal(np.diag(B), 0.0)
    dense = X.toarray()
    for column in (0, 7, 19):  # each column is a ridge regression on all the other movies
        others = np.delete(np.arange(20), column)
        ridge = Ridge(alpha=30.0, fit_intercept=False).fit(dense[:, others], dense[:, column])
        np.testing.assert_allclose(B[others, column], ridge.coef_, atol=1e-5)


def test_popularity_and_top_rated(interactions, movie_group):
    popularity = Popularity().fit(interactions)
    np.testing.assert_array_equal(popularity.scores_, interactions.item_counts())
    top_rated = TopRated(prior_strength=0).fit(interactions)
    counts = interactions.item_counts()
    means = np.asarray(interactions.R.sum(axis=0)).ravel() / np.maximum(counts, 1)
    rated = counts > 0
    np.testing.assert_allclose(top_rated.scores_[rated], means[rated], rtol=1e-6)
    assert np.isneginf(top_rated.scores_[movie_group == "unrated"]).all()
    shrunk = TopRated(prior_strength=1_000).fit(interactions).scores_[rated]
    assert np.ptp(shrunk) < np.ptp(top_rated.scores_[rated])  # pulled towards the global mean


def test_bias_baseline_recovers_additive_ratings():
    rng = np.random.default_rng(0)
    user_bias, item_bias = rng.normal(0, 0.5, 30), rng.normal(0, 0.5, 20)
    dense = 3.5 + user_bias[:, None] + item_bias[None, :]
    data = Interactions(sp.csr_matrix(dense), np.arange(30), np.arange(20))
    model = BiasBaseline(reg_user=1e-6, reg_item=1e-6, n_iter=100).fit(data)
    users, items = np.nonzero(dense)
    np.testing.assert_allclose(model.predict(users, items), dense[users, items], atol=1e-3)
    assert abs(model.residuals(data.R).data).max() < 1e-3


def test_rating_models_beat_the_global_mean(ml, splits):
    floor = evaluate_rating(GlobalMean().fit(splits.train), splits.train, splits.test)["rmse"]
    for model in (
        BiasBaseline(),
        ItemKNNRating(k=20),
        BiasedMF(n_factors=4, n_iter=10),
        ClusterCF(ml.movies, n_clusters=4),
    ):
        rmse = evaluate_rating(model.fit(splits.train), splits.train, splits.test)["rmse"]
        assert rmse < floor, type(model).__name__


def test_cosine_similarity_is_symmetric_and_shrinkage_damps_it(interactions):
    sim = cosine_item_similarity(interactions.X)
    np.testing.assert_allclose(sim, sim.T, atol=1e-6)
    np.testing.assert_array_equal(np.diag(sim), 0.0)
    assert sim.min() >= 0 and sim.max() <= 1 + 1e-6
    shrunk = cosine_item_similarity(interactions.X, shrinkage=20)
    assert (shrunk <= sim + 1e-7).all()
    kept = keep_top_k_per_column(sim, 5)
    assert (np.diff(kept.tocsc().indptr) <= 5).all()


def test_content_based_validates_its_inputs(ml, interactions):
    with pytest.raises(ValueError, match="weighting"):
        ContentBased(sp.csr_matrix((1, 1)), weighting="loved")
    with pytest.raises(ValueError, match="one row per movie"):
        ContentBased(content_features(ml.movies.iloc[:5])).fit(interactions)


def test_cluster_cf_places_a_new_user_in_the_right_tribe(ml, splits, movie_group, user_group):
    model = ClusterCF(ml.movies, n_clusters=4).fit(splits.train)
    tribes = []
    for group in ("scifi", "romance", "family", "classic"):
        labels = model.labels_[user_group == group]
        tribe = np.bincount(labels).argmax()
        assert np.mean(labels == tribe) > 0.9  # each taste group is (almost) one cluster
        tribes.append(tribe)
        favourites = np.flatnonzero(movie_group == group)[:4]
        row = sp.csr_matrix(
            (np.full(4, 5.0), (np.zeros(4, int), favourites)), shape=(1, splits.train.n_items)
        )
        assert model.assign(row)[0] == tribe
    assert len(set(tribes)) == 4


def test_popularity_tiebreak_is_tiny_and_monotone(interactions):
    bonus = popularity_tiebreak(interactions)
    assert bonus.max() <= 1e-6
    order = np.argsort(interactions.item_counts(), kind="stable")
    assert (np.diff(bonus[order]) >= 0).all()


def test_models_report_their_hyperparameters():
    model = EASE(l2=123.0)
    assert model.get_params() == {"l2": 123.0}
    assert repr(model) == "EASE(l2=123.0)"
    assert pd.Series(model.get_params()).index.tolist() == ["l2"]
