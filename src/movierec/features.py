"""Movie content features and user taste features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import normalize

from .data import GENRES


def genre_matrix(movies: pd.DataFrame, fractional: bool = False) -> pd.DataFrame:
    """One row per movie, one 0/1 column per genre (in the canonical genre order).

    With ``fractional=True`` each row sums to 1, so a movie tagged Comedy|Romance counts
    half towards each genre. That keeps multi-genre movies from dominating genre shares.
    """
    dummies = movies.set_index("movie_id")["genres"].str.get_dummies(sep="|")
    dummies = dummies.reindex(columns=list(GENRES), fill_value=0).astype(float)
    if fractional:
        dummies = dummies.div(dummies.sum(axis=1), axis=0)
    return dummies


def decade_of(years: pd.Series | np.ndarray) -> np.ndarray:
    """Release decade with everything before 1940 grouped together."""
    return np.maximum((np.asarray(years) // 10) * 10, 1930)


def content_features(movies: pd.DataFrame, decade_weight: float = 0.5) -> sp.csr_matrix:
    """TF-IDF weighted genres plus a one-hot release decade, rows L2-normalised.

    Rare genres (Film-Noir, Documentary) say more about a movie than Drama or Comedy, which
    is what the inverse-document-frequency weight captures.
    """
    genres = genre_matrix(movies).to_numpy()
    idf = np.log(len(genres) / (1.0 + genres.sum(axis=0))) + 1.0
    genre_part = normalize(genres * idf)
    decades = decade_of(movies["year"])
    decade_part = pd.get_dummies(decades).to_numpy(dtype=float) * decade_weight
    return sp.csr_matrix(normalize(np.hstack([genre_part, decade_part])))


class TasteFeaturizer:
    """Describe each user by *what* they choose to watch.

    Features (computed from the binary "has rated" matrix, so they work for a new user
    with only a handful of ratings):

    * ``lift:<genre>`` - log of the user's share of ratings in a genre divided by the
      share across all users. 0 means "as much as an average user", +0.69 means twice as much.
    * ``share_pre_1970`` - fraction of the user's movies released before 1970.
    * ``mean_release_year`` - average release year of the user's movies.

    ``fit`` stores the population genre shares, so the same reference is used for training
    users, validation users and brand-new users (no leakage from test data).
    """

    def __init__(self, movies: pd.DataFrame, item_ids: np.ndarray, smoothing: float = 1e-3):
        indexed = movies.set_index("movie_id").loc[item_ids]
        self.genres_ = genre_matrix(movies, fractional=True).loc[item_ids].to_numpy()
        self.years_ = indexed["year"].to_numpy(dtype=float)
        self.smoothing = smoothing
        self.feature_names_ = [f"lift:{g}" for g in GENRES] + [
            "share_pre_1970",
            "mean_release_year",
        ]

    def _raw(self, X: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        counts = np.asarray(X.sum(axis=1)).ravel()
        genre_counts = np.asarray(X @ self.genres_)
        old = np.asarray(X @ (self.years_ < 1970).astype(float)).ravel()
        years = np.asarray(X @ self.years_).ravel()
        return counts, genre_counts, old, years

    def fit(self, X: sp.csr_matrix) -> TasteFeaturizer:
        counts, genre_counts, old, years = self._raw(X)
        total = counts.sum()
        self.overall_share_ = genre_counts.sum(axis=0) / total
        self.overall_pre_1970_ = old.sum() / total
        self.overall_year_ = years.sum() / total
        return self

    def transform(self, X: sp.csr_matrix) -> np.ndarray:
        counts, genre_counts, old, years = self._raw(X)
        safe = np.maximum(counts, 1.0)[:, None]
        share = genre_counts / safe
        s = self.smoothing
        lift = np.log((share + s) / (self.overall_share_ + s))
        features = np.column_stack([lift, old / safe[:, 0], years / safe[:, 0]])
        empty = counts == 0  # users with no ratings look like the average user
        features[empty] = np.r_[np.zeros(len(GENRES)), self.overall_pre_1970_, self.overall_year_]
        return features

    def fit_transform(self, X: sp.csr_matrix) -> np.ndarray:
        return self.fit(X).transform(X)

    def genre_shares(self, X: sp.csr_matrix) -> np.ndarray:
        counts, genre_counts, _, _ = self._raw(X)
        return genre_counts / np.maximum(counts, 1.0)[:, None]
