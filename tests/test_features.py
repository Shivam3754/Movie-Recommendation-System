from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import norm as sparse_norm

from movierec.data import GENRES
from movierec.features import TasteFeaturizer, content_features, decade_of, genre_matrix


def test_genre_matrix_uses_the_canonical_genre_order(ml):
    genres = genre_matrix(ml.movies)
    assert list(genres.columns) == list(GENRES)
    assert set(np.unique(genres.to_numpy())) <= {0.0, 1.0}
    fractional = genre_matrix(ml.movies, fractional=True)
    np.testing.assert_allclose(fractional.sum(axis=1), 1.0)
    first = fractional.loc[ml.movies["movie_id"].iloc[0]]  # "Action|Sci-Fi"
    assert first["Action"] == first["Sci-Fi"] == 0.5


def test_decade_of_groups_everything_before_1940():
    np.testing.assert_array_equal(
        decade_of(np.array([1919, 1938, 1940, 1999])), [1930, 1930, 1940, 1990]
    )


def test_content_features_are_unit_length_rows(ml):
    features = content_features(ml.movies)
    assert features.shape[0] == len(ml.movies)
    np.testing.assert_allclose(sparse_norm(features, axis=1), 1.0)


def test_taste_features_describe_what_a_user_chooses(ml, interactions, movie_group, user_group):
    featurizer = TasteFeaturizer(ml.movies, interactions.item_ids).fit(interactions.X)
    features = featurizer.transform(interactions.X)
    assert features.shape == (interactions.n_users, len(GENRES) + 2)
    names = featurizer.feature_names_
    frame = pd.DataFrame(features, columns=names)
    by_group = frame.groupby(user_group).mean()
    assert by_group.loc["scifi", "lift:Sci-Fi"] > 0.5 > by_group.loc["romance", "lift:Sci-Fi"]
    assert by_group.loc["family", "lift:Animation"] > 0.5
    assert by_group.loc["classic", "share_pre_1970"] > 0.5 > by_group.loc["scifi", "share_pre_1970"]
    assert by_group.loc["classic", "mean_release_year"] < 1975


def test_a_user_with_no_ratings_looks_like_the_average_user(ml, interactions):
    featurizer = TasteFeaturizer(ml.movies, interactions.item_ids).fit(interactions.X)
    empty = sp.csr_matrix((1, interactions.n_items))
    features = featurizer.transform(empty)[0]
    np.testing.assert_allclose(features[: len(GENRES)], 0.0)
    assert features[-2] == pytest.approx(featurizer.overall_pre_1970_)
    assert features[-1] == pytest.approx(featurizer.overall_year_)


def test_genre_shares_of_a_single_movie(ml, interactions):
    featurizer = TasteFeaturizer(ml.movies, interactions.item_ids)
    row = sp.csr_matrix(([1.0], ([0], [0])), shape=(1, interactions.n_items))
    shares = featurizer.genre_shares(row)[0]
    assert shares[GENRES.index("Action")] == shares[GENRES.index("Sci-Fi")] == 0.5
