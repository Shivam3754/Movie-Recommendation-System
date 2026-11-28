"""Matrix factorisation: describe users and movies with a few latent "taste" factors."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..interactions import Interactions
from ..linalg import truncated_svd
from .base import Recommender


class PureSVD(Recommender):
    """Truncated SVD of the rating matrix with missing ratings treated as 0 (Cremonesi et al., 2010).

    Unseen movies count as "not watched", so the factors learn what people *choose* to rate,
    which is exactly what a top-N list has to predict. score = r_u V V^T.
    """

    name = "PureSVD (truncated SVD)"
    supports_fold_in = True

    def __init__(self, n_factors: int = 20, random_state: int = 42):
        self.n_factors = n_factors
        self.random_state = random_state

    def fit(self, train: Interactions) -> PureSVD:
        super().fit(train)
        _, s, Vt = truncated_svd(train.R, self.n_factors, self.random_state)
        self.singular_values_ = s
        self.item_factors_ = Vt.T.astype(np.float32)
        return self

    def score_rows(self, R_rows: sp.csr_matrix) -> np.ndarray:
        V = self.item_factors_
        return np.asarray(R_rows @ V) @ V.T


class BiasedMF(Recommender):
    """Explicit-rating matrix factorisation with biases, trained by alternating least squares.

    r_hat(u, i) = mu + b_u + b_i + p_u . q_i

    Each half-step solves a small ridge regression per user (or per movie) in closed form.
    The penalty is scaled by how many ratings the user or movie has ("weighted-lambda" ALS,
    Zhou et al., 2008), which works well with one regularisation value for everyone.
    """

    name = "Biased MF (ALS)"
    supports_rating = True

    def __init__(
        self, n_factors: int = 25, reg: float = 0.05, n_iter: int = 15, random_state: int = 42
    ):
        self.n_factors = n_factors
        self.reg = reg
        self.n_iter = n_iter
        self.random_state = random_state

    @staticmethod
    def _half_step(M, fixed, fixed_bias, mu, out, out_bias, reg):
        f = fixed.shape[1]
        identity = np.eye(f + 1)
        design = np.ones((0, f + 1))
        for row in range(M.shape[0]):
            start, end = M.indptr[row], M.indptr[row + 1]
            if start == end:
                out[row], out_bias[row] = 0.0, 0.0
                continue
            idx = M.indices[start:end]
            if design.shape[0] < end - start:
                design = np.ones((end - start, f + 1))
            A = design[: end - start]
            A[:, :f] = fixed[idx]
            target = M.data[start:end] - mu - fixed_bias[idx]
            solution = np.linalg.solve(A.T @ A + reg * (end - start) * identity, A.T @ target)
            out[row], out_bias[row] = solution[:f], solution[f]

    def fit(self, train: Interactions) -> BiasedMF:
        super().fit(train)
        R = train.R.astype(np.float64)
        Rt = R.T.tocsr()
        rng = np.random.default_rng(self.random_state)
        n_users, n_items = R.shape
        self.mu_ = float(R.data.mean())
        P = rng.normal(0.0, 0.1, (n_users, self.n_factors))
        Q = rng.normal(0.0, 0.1, (n_items, self.n_factors))
        user_bias, item_bias = np.zeros(n_users), np.zeros(n_items)
        for _ in range(self.n_iter):
            self._half_step(R, Q, item_bias, self.mu_, P, user_bias, self.reg)
            self._half_step(Rt, P, user_bias, self.mu_, Q, item_bias, self.reg)
        self.user_factors_, self.item_factors_ = P, Q
        self.user_bias_, self.item_bias_ = user_bias, item_bias
        self.unrated_ = train.item_counts() == 0
        return self

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        users, items = np.asarray(users), np.asarray(items)
        dot = np.einsum("ij,ij->i", self.user_factors_[users], self.item_factors_[items])
        return self.mu_ + self.user_bias_[users] + self.item_bias_[items] + dot

    def score(self, users: np.ndarray) -> np.ndarray:
        users = np.asarray(users)
        scores = self.user_factors_[users] @ self.item_factors_.T + self.item_bias_
        scores[:, self.unrated_] = -np.inf
        return scores
