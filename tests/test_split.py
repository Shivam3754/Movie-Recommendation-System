from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from movierec.split import chronological, temporal_user_split, user_holdout_split


def test_temporal_split_holds_out_each_users_latest_ratings(ml):
    train, test = temporal_user_split(ml.ratings, test_fraction=0.2, seed=42)
    assert len(train) + len(test) == len(ml.ratings)
    keys = ["user_id", "movie_id"]
    assert train.merge(test, on=keys).empty  # no rating is in both
    combined = pd.concat([train, test]).sort_values(keys).reset_index(drop=True)
    assert combined.equals(ml.ratings.sort_values(keys).reset_index(drop=True))

    last_train = train.groupby("user_id")["timestamp"].max()
    first_test = test.groupby("user_id")["timestamp"].min()
    assert (last_train.loc[first_test.index] <= first_test).all()  # nothing from the future

    sizes = ml.ratings.groupby("user_id").size()
    expected = np.minimum(np.maximum(1, np.rint(sizes * 0.2)), sizes - 1)
    held_out = test.groupby("user_id").size().reindex(sizes.index)
    np.testing.assert_array_equal(held_out.to_numpy(), expected.to_numpy())
    assert set(train["user_id"]) == set(ml.ratings["user_id"])  # everyone keeps training data


def test_temporal_split_breaks_timestamp_ties_randomly_but_reproducibly():
    # one user rated 100 movies in the same second: which ones are "latest" is a coin flip
    ratings = pd.DataFrame(
        {"user_id": 1, "movie_id": np.arange(100), "rating": 4, "timestamp": 1_000}
    )
    _, test_a = temporal_user_split(ratings, 0.2, seed=1)
    _, test_b = temporal_user_split(ratings, 0.2, seed=1)
    _, test_c = temporal_user_split(ratings, 0.2, seed=2)
    assert test_a.equals(test_b)
    assert set(test_a["movie_id"]) != set(test_c["movie_id"])
    assert test_a["movie_id"].mean() < 80  # not simply the highest ids


def test_temporal_split_keeps_single_rating_users_in_training():
    ratings = pd.DataFrame(
        {
            "user_id": [1, 2, 2],
            "movie_id": [10, 10, 11],
            "rating": [5, 4, 3],
            "timestamp": [1, 1, 2],
        }
    )
    train, test = temporal_user_split(ratings, 0.5)
    assert train["user_id"].tolist().count(1) == 1
    assert test[["user_id", "movie_id"]].values.tolist() == [[2, 11]]


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.5])
def test_temporal_split_rejects_impossible_fractions(ml, fraction):
    with pytest.raises(ValueError):
        temporal_user_split(ml.ratings, fraction)


def test_user_holdout_split_separates_whole_users(ml):
    known, new = user_holdout_split(ml.ratings, holdout_fraction=0.25, seed=0)
    assert not set(known["user_id"]) & set(new["user_id"])
    assert new["user_id"].nunique() == round(ml.ratings["user_id"].nunique() * 0.25)
    assert len(known) + len(new) == len(ml.ratings)


def test_chronological_orders_each_users_ratings_by_time(ml):
    ordered = chronological(ml.ratings)
    assert ordered["user_id"].is_monotonic_increasing
    assert (ordered.groupby("user_id")["timestamp"].diff().dropna() >= 0).all()
