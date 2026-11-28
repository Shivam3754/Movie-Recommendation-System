"""Cluster-based collaborative filtering: recommend what your "taste tribe" watches."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..clustering import TasteClusters
from ..features import TasteFeaturizer
from ..interactions import Interactions, binarize
from .base import Recommender, popularity_tiebreak
from .baselines import BiasBaseline


class ClusterCF(Recommender):
    """Group users into K-Means taste clusters, then use the cluster as the neighbourhood.

    * Ranking: score(u, i) = share of u's cluster that rated movie i.
    * Rating:  r_hat(u, i) = bias baseline + the cluster's average residual on movie i,
      shrunk towards 0 when few cluster members rated it.

    A new user only needs a few ratings to be placed in a cluster (nearest centroid), which
    makes this a natural cold-start strategy and gives every recommendation a plain-English
    reason: "popular with Classic-film buffs, like you".
    """

    name = "Taste clusters (K-Means)"
    supports_rating = True
    supports_fold_in = True

    def __init__(
        self,
        movies: pd.DataFrame,
        n_clusters: int = 6,
        n_components: int = 8,
        shrinkage: float = 10.0,
        random_state: int = 42,
    ):
        self._movies = movies
        self.n_clusters = n_clusters
        self.n_components = n_components
        self.shrinkage = shrinkage
        self.random_state = random_state

    def fit(self, train: Interactions) -> ClusterCF:
        super().fit(train)
        self.featurizer_ = TasteFeaturizer(self._movies, train.item_ids).fit(train.X)
        features = self.featurizer_.transform(train.X)
        self.clusters_ = TasteClusters(self.n_clusters, self.n_components, self.random_state).fit(
            features
        )
        labels = self.clusters_.labels_
        membership = sp.csr_matrix(
            (np.ones(train.n_users), (labels, np.arange(train.n_users))),
            shape=(self.n_clusters, train.n_users),
        )
        sizes = np.bincount(labels, minlength=self.n_clusters).astype(float)
        counts = (membership @ train.X).toarray()
        self.cluster_popularity_ = counts / np.maximum(sizes, 1.0)[:, None]
        self.baseline_ = BiasBaseline().fit(train)
        residual_sums = (membership @ self.baseline_.residuals(train.R)).toarray()
        self.cluster_offset_ = residual_sums / (counts + self.shrinkage)
        self.labels_ = labels
        self.tiebreak_ = popularity_tiebreak(train)
        return self

    def assign(self, R_rows: sp.csr_matrix) -> np.ndarray:
        """Cluster of each (possibly new) user, from their ratings."""
        return self.clusters_.predict(self.featurizer_.transform(binarize(R_rows)))

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.cluster_popularity_[self.labels_[np.asarray(users)]] + self.tiebreak_

    def score_rows(self, R_rows: sp.csr_matrix) -> np.ndarray:
        return self.cluster_popularity_[self.assign(R_rows)] + self.tiebreak_

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        users, items = np.asarray(users), np.asarray(items)
        return (
            self.baseline_.predict(users, items) + self.cluster_offset_[self.labels_[users], items]
        )
