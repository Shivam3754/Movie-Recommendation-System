"""All recommenders share the :class:`Recommender` interface."""

from .base import Recommender
from .baselines import BiasBaseline, GlobalMean, Popularity, TopRated
from .cluster_based import ClusterCF
from .content import ContentBased
from .factorization import BiasedMF, PureSVD
from .linear import EASE
from .neighbors import ItemKNN, ItemKNNRating

__all__ = [
    "EASE",
    "BiasBaseline",
    "BiasedMF",
    "ClusterCF",
    "ContentBased",
    "GlobalMean",
    "ItemKNN",
    "ItemKNNRating",
    "Popularity",
    "PureSVD",
    "Recommender",
    "TopRated",
]
