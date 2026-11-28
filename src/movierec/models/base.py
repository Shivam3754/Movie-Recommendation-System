"""Common interface for every recommender in the project."""

from __future__ import annotations

from abc import ABC
from typing import Any

import numpy as np
import scipy.sparse as sp

from ..interactions import Interactions


class Recommender(ABC):
    """A model that scores every movie for a user; higher scores rank first.

    * ``score(users)`` scores users that were part of the training matrix.
    * ``score_rows(R_rows)`` scores users described only by their ratings (fold-in), which is
      how new users are served. Models that need a trained user vector do not support it.
    * ``predict(users, items)`` returns star-rating predictions for rating models.
    """

    name: str = "Recommender"
    supports_ranking: bool = True
    supports_rating: bool = False
    supports_fold_in: bool = False

    train_: Interactions

    def fit(self, train: Interactions) -> Recommender:
        self.train_ = train
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.score_rows(self.train_.R[np.asarray(users)])

    def score_rows(self, R_rows: sp.csr_matrix) -> np.ndarray:
        raise NotImplementedError(f"{type(self).__name__} cannot score users outside training")

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        raise NotImplementedError(f"{type(self).__name__} does not predict ratings")

    def recommend(self, user: int, k: int = 10, exclude_seen: bool = True) -> np.ndarray:
        """Top-``k`` item indices for one training user."""
        scores = self.score(np.array([user]))[0].astype(float)
        if exclude_seen:
            scores[self.train_.R[user].indices] = -np.inf
        top = np.argpartition(-scores, k)[:k]
        return top[np.argsort(-scores[top], kind="stable")]

    def get_params(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in vars(self).items()
            if not key.endswith("_") and not key.startswith("_")
        }

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({params})"


def popularity_tiebreak(train: Interactions, scale: float = 1e-6) -> np.ndarray:
    """A tiny, monotone popularity bonus that only matters when two scores are exactly equal."""
    counts = train.item_counts()
    return scale * np.log1p(counts) / max(np.log1p(counts).max(), 1.0)
