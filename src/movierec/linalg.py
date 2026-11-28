"""Small linear-algebra helpers shared by models and clustering."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds


def truncated_svd(R: sp.spmatrix, n_factors: int, random_state: int = 42):
    """Deterministic truncated SVD, singular values sorted largest first."""
    rng = np.random.default_rng(random_state)
    v0 = rng.random(min(R.shape))
    U, s, Vt = svds(R.astype(np.float64), k=n_factors, v0=v0)
    order = np.argsort(-s)
    return U[:, order], s[order], Vt[order]
