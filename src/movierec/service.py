"""A train-once, query-many facade used by the CLI and the Streamlit app."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config
from .clustering import TasteClusters, profile_user_clusters
from .data import MovieLens
from .experiments import catalog_ids
from .features import TasteFeaturizer
from .interactions import Interactions
from .models import EASE
from .models.neighbors import cosine_item_similarity


@dataclass
class Recommendation:
    movie_id: int
    title: str
    genres: str
    score: float
    because_you_liked: str | None


class MovieRecommender:
    """EASE for recommendations, cosine similarity for "more like this", K-Means personas.

    Trained on all 1M ratings. ``l2`` and ``n_personas`` default to the values selected in the
    offline study (see ``reports/metrics/best_params.json`` and the persona analysis).
    """

    def __init__(
        self, ml: MovieLens, l2: float = 10_000.0, n_personas: int = 5, shrinkage: float = 50.0
    ):
        self.ml = ml
        self.l2 = l2
        self.n_personas = n_personas
        self.shrinkage = shrinkage

    @classmethod
    def from_study(cls, ml: MovieLens) -> MovieRecommender:
        """Use the hyperparameters chosen by ``python -m movierec report`` when available."""
        path = config.METRICS_DIR / "summary.json"
        if not path.exists():
            return cls(ml)
        summary = json.loads(path.read_text())
        l2 = summary["best_params"]["ranking"]["EASE (linear autoencoder)"]["l2"]
        return cls(ml, l2=float(l2), n_personas=int(summary["personas"]["chosen_k"]))

    def fit(self) -> MovieRecommender:
        user_ids, item_ids = catalog_ids(self.ml)
        self.data_ = Interactions.from_frame(self.ml.ratings, user_ids, item_ids)
        self.model_ = EASE(self.l2).fit(self.data_)
        self.similarity_ = cosine_item_similarity(self.data_.X, self.shrinkage)
        self.featurizer_ = TasteFeaturizer(self.ml.movies, item_ids).fit(self.data_.X)
        features = self.featurizer_.transform(self.data_.X)
        self.personas_ = TasteClusters(self.n_personas, random_state=42).fit(features)
        self.persona_profile_, self.persona_genre_lift_ = profile_user_clusters(
            self.personas_.labels_, self.data_.X, self.data_.R, user_ids, item_ids,
            self.ml.movies, self.ml.users, self.featurizer_.genre_shares(self.data_.X),
        )  # fmt: skip
        self.movies_ = self.ml.movies.set_index("movie_id").loc[item_ids].reset_index()
        self.counts_ = self.data_.item_counts()
        return self

    # ------------------------------------------------------------------ lookups

    def search(self, query: str, limit: int = 10) -> pd.DataFrame:
        """Movies whose title contains ``query`` (case-insensitive), most-rated first."""
        hits = self.movies_[self.movies_["title"].str.contains(query, case=False, regex=False)]
        order = np.argsort(-self.counts_[hits.index.to_numpy()], kind="stable")
        return hits.iloc[order].head(limit)[["movie_id", "title", "genres"]]

    def title(self, movie_id: int) -> str:
        return str(self.movies_.loc[self.data_.item_index([movie_id])[0], "title"])

    def _frame(
        self, items: np.ndarray, scores: np.ndarray, reasons: list[str | None]
    ) -> pd.DataFrame:
        rows = self.movies_.loc[items]
        return pd.DataFrame(
            {
                "movie_id": rows["movie_id"].to_numpy(),
                "title": rows["title"].to_numpy(),
                "genres": rows["genres"].str.replace("|", ", ", regex=False).to_numpy(),
                "score": scores,
                "because_you_liked": reasons,
            }
        )

    # ------------------------------------------------------------------ recommendations

    def recommend_for_movies(
        self, liked_movie_ids: list[int], k: int = 10, min_ratings: int = 20
    ) -> pd.DataFrame:
        """Recommendations for a new visitor who only told us a few movies they like."""
        liked = self.data_.item_index(liked_movie_ids)
        if len(liked) == 0:
            return self.popular(k)
        scores = self.model_.weights_[liked].sum(axis=0).astype(float)
        scores[liked] = -np.inf
        scores[self.counts_ < min_ratings] = -np.inf  # avoid recommending near-unknown titles
        top = np.argsort(-scores, kind="stable")[:k]
        contributions = self.model_.weights_[np.ix_(liked, top)]
        reasons = [
            self.title(liked_movie_ids[int(np.argmax(contributions[:, j]))])
            for j in range(len(top))
        ]
        return self._frame(top, scores[top], reasons)

    def recommend_for_user(self, user_id: int, k: int = 10) -> pd.DataFrame:
        """Recommendations for an existing MovieLens user (movies they rated are excluded)."""
        user = self.data_.user_index([user_id])[0]
        row = self.data_.X[user]
        scores = np.asarray(row @ self.model_.weights_).ravel().astype(float)
        scores[row.indices] = -np.inf
        top = np.argsort(-scores, kind="stable")[:k]
        liked = row.indices[self.data_.R[user].data >= 4]
        if len(liked) == 0:
            liked = row.indices
        contributions = self.model_.weights_[np.ix_(liked, top)]
        reasons = [
            str(self.movies_.loc[liked[int(np.argmax(contributions[:, j]))], "title"])
            for j in range(len(top))
        ]
        return self._frame(top, scores[top], reasons)

    def similar_movies(self, movie_id: int, k: int = 10, min_ratings: int = 20) -> pd.DataFrame:
        item = self.data_.item_index([movie_id])[0]
        scores = self.similarity_[:, item].astype(float).copy()
        scores[item] = -np.inf
        scores[self.counts_ < min_ratings] = -np.inf
        top = np.argsort(-scores, kind="stable")[:k]
        return self._frame(top, scores[top], [None] * len(top))

    def popular(self, k: int = 10) -> pd.DataFrame:
        top = np.argsort(-self.counts_, kind="stable")[:k]
        return self._frame(top, self.counts_[top].astype(float), [None] * len(top))

    # ------------------------------------------------------------------ personas

    def persona_for_movies(self, liked_movie_ids: list[int]) -> pd.Series:
        """Which taste persona a visitor resembles, from the movies they picked."""
        items = self.data_.item_index(liked_movie_ids)
        row = sp.csr_matrix(
            (np.ones(len(items)), (np.zeros(len(items), int), items)), shape=(1, self.data_.n_items)
        )
        label = int(self.personas_.predict(self.featurizer_.transform(row))[0])
        return self.persona_profile_.iloc[label]

    def persona_for_user(self, user_id: int) -> pd.Series:
        label = int(self.personas_.labels_[self.data_.user_index([user_id])[0]])
        return self.persona_profile_.iloc[label]

    def user_history(self, user_id: int, n: int = 10) -> pd.DataFrame:
        """A user's highest-rated movies (ties broken by popularity)."""
        user = self.data_.user_index([user_id])[0]
        row = self.data_.R[user]
        order = np.lexsort((-self.counts_[row.indices], -row.data))[:n]
        items = row.indices[order]
        frame = self.movies_.loc[items, ["movie_id", "title", "genres"]].copy()
        frame["rating"] = row.data[order].astype(int)
        return frame.reset_index(drop=True)
