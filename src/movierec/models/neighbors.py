"""Neighbourhood collaborative filtering: "people who rated this also rated..."."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..interactions import Interactions, binarize
from .base import Recommender
from .baselines import BiasBaseline


def cosine_item_similarity(X: sp.csr_matrix, shrinkage: float = 0.0) -> np.ndarray:
    """Dense item x item cosine similarity of the binary rating matrix (diagonal zeroed).

    ``shrinkage`` damps similarities that rest on few co-ratings: sim * n / (n + shrinkage).
    """
    co = np.asarray((X.T @ X).toarray(), dtype=np.float32)
    norms = np.sqrt(np.diag(co)).copy()
    norms[norms == 0] = 1.0
    sim = co / norms[:, None] / norms[None, :]
    if shrinkage > 0:
        sim *= co / (co + shrinkage)
    np.fill_diagonal(sim, 0.0)
    return sim


def keep_top_k_per_column(sim: np.ndarray, k: int) -> sp.csr_matrix:
    """Keep the ``k`` largest entries of every column (each movie's k nearest neighbours)."""
    if k < sim.shape[0]:
        sim = sim.copy()
        drop = np.argpartition(-sim, k, axis=0)[k:, :]
        np.put_along_axis(sim, drop, 0.0, axis=0)
    return sp.csr_matrix(sim)


class ItemKNN(Recommender):
    """Item-based CF for top-N lists.

    score(user, movie) = sum of the cosine similarities between ``movie`` and the movies the
    user rated, using only each movie's ``k`` nearest neighbours.
    """

    name = "Item-kNN (cosine)"
    supports_fold_in = True

    def __init__(self, k: int = 200, shrinkage: float = 0.0):
        self.k = k
        self.shrinkage = shrinkage

    def fit(self, train: Interactions) -> ItemKNN:
        super().fit(train)
        self.similarity_ = keep_top_k_per_column(
            cosine_item_similarity(train.X, self.shrinkage), self.k
        )
        return self

    def score_rows(self, R_rows: sp.csr_matrix) -> np.ndarray:
        return (binarize(R_rows) @ self.similarity_).toarray()


class ItemKNNRating(Recommender):
    """Item-based CF for star ratings (the classic "baseline + neighbours" estimator).

    r_hat(u, i) = b(u, i) + sum_j s(i, j) * (r(u, j) - b(u, j)) / sum_j s(i, j)

    over the ``k`` movies j the user rated that are most similar to i. ``b`` is the bias
    baseline and ``s`` a shrunk Pearson-style correlation of the baseline residuals.
    """

    name = "Item-kNN (baseline-adjusted)"
    supports_ranking = False
    supports_rating = True

    def __init__(self, k: int = 40, shrinkage: float = 100.0, reg: float = 5.0):
        self.k = k
        self.shrinkage = shrinkage
        self.reg = reg

    def fit(self, train: Interactions) -> ItemKNNRating:
        super().fit(train)
        self.baseline_ = BiasBaseline(self.reg, self.reg).fit(train)
        E = self.baseline_.residuals(train.R)
        X = train.X
        numerator = np.asarray((E.T @ E).toarray(), dtype=np.float32)
        squares = np.asarray((E.multiply(E).T @ X).toarray(), dtype=np.float32)
        denominator = np.sqrt(squares * squares.T)
        co = np.asarray((X.T @ X).toarray(), dtype=np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            sim = np.where(denominator > 0, numerator / denominator, 0.0).astype(np.float32)
        sim *= co / (co + self.shrinkage)
        np.fill_diagonal(sim, 0.0)
        self.similarity_ = sim
        self.residuals_ = E
        return self

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        users, items = np.asarray(users), np.asarray(items)
        prediction = self.baseline_.predict(users, items)
        order = np.argsort(users, kind="stable")
        bounds = np.flatnonzero(np.diff(users[order])) + 1
        for group in np.split(order, bounds):
            if len(group) == 0:
                continue
            user = users[group[0]]
            row = self.residuals_[user]
            if row.nnz == 0:
                continue
            sims = self.similarity_[np.ix_(items[group], row.indices)]
            residual = np.broadcast_to(row.data, sims.shape)
            if sims.shape[1] > self.k:
                top = np.argpartition(-sims, self.k - 1, axis=1)[:, : self.k]
                sims = np.take_along_axis(sims, top, axis=1)
                residual = row.data[top]
            weights = np.clip(sims, 0.0, None)
            total = weights.sum(axis=1)
            adjustment = np.divide(
                (weights * residual).sum(axis=1), total, out=np.zeros_like(total), where=total > 0
            )
            prediction[group] += adjustment
        return prediction
