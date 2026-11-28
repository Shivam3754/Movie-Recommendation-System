"""EASE: a linear item-to-item model with a closed-form solution (Steck, 2019)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..interactions import Interactions, binarize
from .base import Recommender


class EASE(Recommender):
    """Learn an item x item weight matrix B so that X @ B reconstructs X (with diag(B) = 0).

    Like item-kNN, but the weights are *learned* by ridge regression instead of being a
    fixed similarity, so overlapping signals are not double-counted. The solution is exact:

        P = (X^T X + l2 * I)^-1,   B = -P / diag(P),   diag(B) = 0

    Every entry of ``B`` is an explanation: B[j, i] is how much having rated movie j
    raises the score of movie i.
    """

    name = "EASE (linear autoencoder)"
    supports_fold_in = True

    def __init__(self, l2: float = 1000.0):
        self.l2 = l2

    def fit(self, train: Interactions) -> EASE:
        super().fit(train)
        gram = np.asarray((train.X.T @ train.X).toarray(), dtype=np.float64)
        gram[np.diag_indices_from(gram)] += self.l2
        precision = np.linalg.inv(gram)
        weights = precision / (-np.diag(precision))
        np.fill_diagonal(weights, 0.0)
        self.weights_ = weights.astype(np.float32)
        return self

    def score_rows(self, R_rows: sp.csr_matrix) -> np.ndarray:
        return np.asarray(binarize(R_rows) @ self.weights_)
