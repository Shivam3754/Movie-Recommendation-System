"""Content-based filtering: match a user's taste profile to movie metadata."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize

from ..interactions import Interactions
from .base import Recommender, popularity_tiebreak


class ContentBased(Recommender):
    """Score movies by cosine similarity between a user profile and each movie's features.

    The profile is a weighted sum of the feature vectors of the movies the user rated:

    * ``implicit`` - every rated movie counts once (what the user chooses to watch);
    * ``centered`` - weight = rating minus the user's mean (loved movies pull, disliked push);
    * ``liked`` - only movies rated 4 or 5 count.

    Genres + decade cannot tell two comedies of the same decade apart, so exact ties are
    broken by popularity (a bonus of at most 1e-6, it never overrides similarity).
    """

    name = "Content-based (genres + decade)"
    supports_fold_in = True

    def __init__(self, item_features: sp.csr_matrix, weighting: str = "centered"):
        if weighting not in {"implicit", "centered", "liked"}:
            raise ValueError("weighting must be 'implicit', 'centered' or 'liked'")
        self._item_features = item_features
        self.weighting = weighting

    def fit(self, train: Interactions) -> ContentBased:
        super().fit(train)
        if self._item_features.shape[0] != train.n_items:
            raise ValueError("item_features must have one row per movie in the catalogue")
        self.features_ = sp.csr_matrix(normalize(self._item_features))
        self.tiebreak_ = popularity_tiebreak(train)
        return self

    def _weights(self, R_rows: sp.csr_matrix) -> sp.csr_matrix:
        W = sp.csr_matrix(R_rows, dtype=np.float64, copy=True)
        if self.weighting == "implicit":
            W.data[:] = 1.0
        elif self.weighting == "liked":
            W.data = (W.data >= 4).astype(np.float64)
        else:
            counts = np.maximum(np.diff(W.indptr), 1)
            means = np.asarray(W.sum(axis=1)).ravel() / counts
            W.data -= np.repeat(means, np.diff(W.indptr))
        return W

    def score_rows(self, R_rows: sp.csr_matrix) -> np.ndarray:
        profiles = normalize((self._weights(R_rows) @ self.features_).toarray())
        return np.asarray(self.features_ @ profiles.T).T + self.tiebreak_
