"""Non-personalised baselines. Every other model has to beat these to be worth its complexity."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..interactions import Interactions
from .base import Recommender


class Popularity(Recommender):
    """Recommend the most-rated movies the user has not seen yet."""

    name = "Most popular"
    supports_fold_in = True

    def fit(self, train: Interactions) -> Popularity:
        super().fit(train)
        self.scores_ = train.item_counts().astype(np.float32)
        return self

    def score_rows(self, R_rows: sp.csr_matrix) -> np.ndarray:
        return np.tile(self.scores_, (R_rows.shape[0], 1))


class TopRated(Recommender):
    """Recommend the highest-rated movies, using a Bayesian (shrunk) average.

    score = (sum of ratings + m * global mean) / (number of ratings + m)

    A movie with one 5-star rating is pulled towards the global mean, so the list is not
    dominated by obscure films that happened to get a single enthusiastic rating.
    """

    name = "Top rated (Bayesian average)"
    supports_fold_in = True

    def __init__(self, prior_strength: float = 100.0):
        self.prior_strength = prior_strength

    def fit(self, train: Interactions) -> TopRated:
        super().fit(train)
        counts = train.item_counts()
        sums = np.asarray(train.R.sum(axis=0)).ravel()
        m, mu = self.prior_strength, train.global_mean
        with np.errstate(invalid="ignore", divide="ignore"):  # m = 0 and no ratings: 0 / 0
            scores = (sums + m * mu) / (counts + m)
        scores[counts == 0] = -np.inf  # never rated: nothing to base a rating on
        self.scores_ = scores.astype(np.float32)
        return self

    def score_rows(self, R_rows: sp.csr_matrix) -> np.ndarray:
        return np.tile(self.scores_, (R_rows.shape[0], 1))


class GlobalMean(Recommender):
    """Predict the average rating for everything (the floor for rating prediction)."""

    name = "Global mean"
    supports_ranking = False
    supports_rating = True

    def fit(self, train: Interactions) -> GlobalMean:
        super().fit(train)
        self.mu_ = train.global_mean
        return self

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        return np.full(len(users), self.mu_)


class BiasBaseline(Recommender):
    """rating ~ global mean + user bias + movie bias, fitted by regularised alternating updates.

    Captures that some people rate everything generously and some movies are simply better
    liked. Used on its own and as the starting point of the neighbourhood and cluster models.
    """

    name = "Baseline (user + movie bias)"
    supports_ranking = False
    supports_rating = True

    def __init__(self, reg_user: float = 5.0, reg_item: float = 5.0, n_iter: int = 10):
        self.reg_user = reg_user
        self.reg_item = reg_item
        self.n_iter = n_iter

    def fit(self, train: Interactions) -> BiasBaseline:
        super().fit(train)
        coo = train.R.tocoo()
        rows, cols, values = coo.row, coo.col, coo.data.astype(np.float64)
        n_users, n_items = train.R.shape
        user_counts = np.bincount(rows, minlength=n_users)
        item_counts = np.bincount(cols, minlength=n_items)
        mu = values.mean()
        user_bias, item_bias = np.zeros(n_users), np.zeros(n_items)
        for _ in range(self.n_iter):
            item_bias = np.bincount(cols, values - mu - user_bias[rows], n_items) / (
                self.reg_item + item_counts
            )
            user_bias = np.bincount(rows, values - mu - item_bias[cols], n_users) / (
                self.reg_user + user_counts
            )
        self.mu_, self.user_bias_, self.item_bias_ = mu, user_bias, item_bias
        return self

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        return self.mu_ + self.user_bias_[users] + self.item_bias_[items]

    def residuals(self, R: sp.csr_matrix) -> sp.csr_matrix:
        """``R`` minus the baseline prediction, on the observed entries only."""
        coo = R.tocoo()
        values = coo.data - self.predict(coo.row, coo.col)
        E = sp.csr_matrix((values.astype(np.float32), (coo.row, coo.col)), shape=R.shape)
        E.sort_indices()
        return E
