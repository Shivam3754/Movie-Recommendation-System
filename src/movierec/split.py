"""Leak-free train / test splits."""

from __future__ import annotations

import numpy as np
import pandas as pd


def temporal_user_split(
    ratings: pd.DataFrame, test_fraction: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out the most recent ``test_fraction`` of every user's ratings.

    This mirrors how a recommender is used: learn from what a person has rated so far,
    then predict what they rate next. Every user keeps at least one training rating and
    gives at least one test rating. Many MovieLens users rated dozens of movies within the
    same second, so ties in ``timestamp`` are broken randomly (seeded) instead of by
    movie id, which would push older movies (lower ids) into training.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")
    rng = np.random.default_rng(seed)
    ordered = ratings.assign(_tiebreak=rng.random(len(ratings))).sort_values(
        ["user_id", "timestamp", "_tiebreak"], kind="mergesort"
    )
    position = ordered.groupby("user_id").cumcount().to_numpy()
    size = ordered.groupby("user_id")["movie_id"].transform("size").to_numpy()
    n_test = np.maximum(1, np.rint(size * test_fraction)).astype(int)
    n_test = np.minimum(n_test, size - 1)  # users with a single rating stay in training
    is_test = position >= size - n_test
    columns = list(ratings.columns)
    train = ordered.loc[~is_test, columns].reset_index(drop=True)
    test = ordered.loc[is_test, columns].reset_index(drop=True)
    return train, test


def user_holdout_split(
    ratings: pd.DataFrame, holdout_fraction: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split whole users into a "known" and a "new" group (for cold-start experiments)."""
    rng = np.random.default_rng(seed)
    users = np.sort(ratings["user_id"].unique())
    n_new = int(round(len(users) * holdout_fraction))
    new_users = rng.choice(users, size=n_new, replace=False)
    is_new = ratings["user_id"].isin(new_users)
    return ratings.loc[~is_new].reset_index(drop=True), ratings.loc[is_new].reset_index(drop=True)


def chronological(ratings: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Ratings sorted per user by time, with the same seeded tie-break as the split."""
    rng = np.random.default_rng(seed)
    return (
        ratings.assign(_tiebreak=rng.random(len(ratings)))
        .sort_values(["user_id", "timestamp", "_tiebreak"], kind="mergesort")
        .drop(columns="_tiebreak")
        .reset_index(drop=True)
    )
