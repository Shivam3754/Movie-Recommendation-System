from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from movierec.interactions import Interactions, binarize

RATINGS = pd.DataFrame(
    {"user_id": [10, 10, 30], "movie_id": [7, 3, 7], "rating": [5, 2, 4], "timestamp": [1, 2, 3]}
)
USERS = np.array([10, 20, 30])
MOVIES = np.array([3, 5, 7])  # movie 5 has no ratings but still gets a column


def test_from_frame_maps_ids_to_rows_and_columns():
    data = Interactions.from_frame(RATINGS, USERS, MOVIES)
    np.testing.assert_array_equal(data.R.toarray(), [[2, 0, 5], [0, 0, 0], [0, 0, 4]])
    assert (data.n_users, data.n_items, data.n_ratings) == (3, 3, 3)
    assert data.global_mean == pytest.approx(11 / 3)
    np.testing.assert_array_equal(data.X.toarray(), (data.R.toarray() > 0).astype(float))
    np.testing.assert_array_equal(data.item_counts(), [1, 0, 2])
    np.testing.assert_array_equal(data.user_counts(), [2, 0, 1])
    np.testing.assert_array_equal(data.user_index([30, 10]), [2, 0])
    np.testing.assert_array_equal(data.item_index([5]), [1])


def test_unknown_ids_raise_instead_of_silently_misaligning():
    data = Interactions.from_frame(RATINGS, USERS, MOVIES)
    with pytest.raises(KeyError):
        data.user_index([99])
    with pytest.raises(KeyError):
        data.item_index([4])
    with pytest.raises(KeyError):
        Interactions.from_frame(RATINGS, USERS, np.array([3, 5]))


def test_rows_for_builds_fold_in_rows_for_new_users():
    data = Interactions.from_frame(RATINGS, USERS, MOVIES)
    new = pd.DataFrame({"user_id": [99, 42, 42], "movie_id": [5, 3, 7], "rating": [3, 4, 1]})
    rows = data.rows_for(new)  # rows follow sorted user ids: 42 then 99
    np.testing.assert_array_equal(rows.toarray(), [[4, 0, 1], [0, 3, 0]])


def test_binarize_keeps_the_pattern_and_drops_the_stars():
    R = sp.csr_matrix(np.array([[0, 3.0], [5.0, 0]]))
    np.testing.assert_array_equal(binarize(R).toarray(), [[0, 1], [1, 0]])
    assert R.data.tolist() == [3.0, 5.0]  # the input is not modified


def test_catalogue_includes_movies_nobody_rated(interactions, movie_group):
    counts = interactions.item_counts()
    assert interactions.n_items == len(movie_group)
    assert (counts[movie_group == "unrated"] == 0).all()
    assert (counts[movie_group == "rare"] == 5).all()
