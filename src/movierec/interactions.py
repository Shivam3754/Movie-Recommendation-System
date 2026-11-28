"""Ratings as a sparse user x movie matrix with stable integer indices."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass(eq=False)
class Interactions:
    """A ratings matrix ``R`` (users x items) plus the ids behind each row and column.

    Every split of the data is built against the same ``user_ids`` and ``item_ids`` so a
    row or column index means the same user or movie in the training and the test data.
    The item axis is the full movie catalogue, including movies nobody has rated yet.
    """

    R: sp.csr_matrix
    user_ids: np.ndarray
    item_ids: np.ndarray
    _X: sp.csr_matrix | None = field(default=None, repr=False)

    @classmethod
    def from_frame(
        cls, ratings: pd.DataFrame, user_ids: np.ndarray, item_ids: np.ndarray
    ) -> Interactions:
        users, items = pd.Index(user_ids), pd.Index(item_ids)
        rows = users.get_indexer(ratings["user_id"])
        cols = items.get_indexer(ratings["movie_id"])
        if (rows < 0).any() or (cols < 0).any():
            raise KeyError("ratings reference users or movies outside the index")
        R = sp.csr_matrix(
            (ratings["rating"].to_numpy(np.float32), (rows, cols)),
            shape=(len(users), len(items)),
            dtype=np.float32,
        )
        R.sort_indices()
        return cls(R, np.asarray(user_ids), np.asarray(item_ids))

    @property
    def X(self) -> sp.csr_matrix:
        """Binary "has rated" matrix with the same sparsity pattern as ``R``."""
        if self._X is None:
            X = self.R.copy()
            X.data = np.ones_like(X.data)
            self._X = X
        return self._X

    @property
    def n_users(self) -> int:
        return self.R.shape[0]

    @property
    def n_items(self) -> int:
        return self.R.shape[1]

    @property
    def n_ratings(self) -> int:
        return self.R.nnz

    @property
    def global_mean(self) -> float:
        return float(self.R.data.mean())

    def item_counts(self) -> np.ndarray:
        """Number of ratings each movie received."""
        return np.asarray(self.X.sum(axis=0)).ravel()

    def user_counts(self) -> np.ndarray:
        return np.asarray(self.X.sum(axis=1)).ravel()

    def user_index(self, user_ids) -> np.ndarray:
        index = pd.Index(self.user_ids).get_indexer(np.asarray(user_ids))
        if (index < 0).any():
            raise KeyError("unknown user id")
        return index

    def item_index(self, item_ids) -> np.ndarray:
        index = pd.Index(self.item_ids).get_indexer(np.asarray(item_ids))
        if (index < 0).any():
            raise KeyError("unknown movie id")
        return index

    def rows_for(self, ratings: pd.DataFrame) -> sp.csr_matrix:
        """Rating rows for users that are not part of this matrix (cold-start fold-in).

        Row order follows the sorted unique ``user_id`` values of ``ratings``.
        """
        users = np.sort(ratings["user_id"].unique())
        rows = pd.Index(users).get_indexer(ratings["user_id"])
        cols = self.item_index(ratings["movie_id"])
        R = sp.csr_matrix(
            (ratings["rating"].to_numpy(np.float32), (rows, cols)),
            shape=(len(users), self.n_items),
            dtype=np.float32,
        )
        R.sort_indices()
        return R


def binarize(R: sp.csr_matrix) -> sp.csr_matrix:
    X = R.copy().astype(np.float32)
    X.data = np.ones_like(X.data)
    return X
