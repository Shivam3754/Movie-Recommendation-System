"""Offline evaluation: full-catalogue top-N ranking and rating-prediction error."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import metrics
from .interactions import Interactions
from .models.base import Recommender


def top_k_items(scores: np.ndarray, k: int, exclude: sp.csr_matrix | None = None) -> np.ndarray:
    """Indices of the ``k`` highest scores per row, best first, skipping excluded items."""
    scores = np.array(scores, dtype=np.float64, copy=True)
    if exclude is not None:
        rows, cols = exclude.nonzero()
        scores[rows, cols] = -np.inf
    candidates = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, candidates, axis=1), axis=1, kind="stable")
    return np.take_along_axis(candidates, order, axis=1)


def relevant_items(
    test: pd.DataFrame, index: Interactions, threshold: int
) -> dict[int, np.ndarray]:
    """Held-out movies each user rated ``threshold`` stars or more, keyed by user index."""
    liked = test[test["rating"] >= threshold]
    rows = index.user_index(liked["user_id"])
    cols = index.item_index(liked["movie_id"])
    frame = pd.DataFrame({"row": rows, "col": cols})
    return {row: group.to_numpy() for row, group in frame.groupby("row")["col"]}


@dataclass
class RankingResult:
    summary: dict[str, float]
    per_user: pd.DataFrame  # one row per evaluated user
    recommendations: np.ndarray  # (n_users, k) item indices


def evaluate_ranking(
    model: Recommender,
    train: Interactions,
    test: pd.DataFrame,
    k: int = 10,
    threshold: int = 4,
    item_features: np.ndarray | None = None,
    batch_size: int = 1000,
) -> RankingResult:
    """Rank the *whole* catalogue for every test user (no sampled negatives).

    Movies already rated in training are excluded. A user is evaluated if at least one
    held-out rating is ``threshold`` stars or more.
    """
    relevant = relevant_items(test, train, threshold)
    users = np.array(sorted(relevant))
    recommendations = np.empty((len(users), k), dtype=np.int64)
    start_time = time.perf_counter()
    for start in range(0, len(users), batch_size):
        batch = users[start : start + batch_size]
        scores = model.score(batch)
        recommendations[start : start + len(batch)] = top_k_items(scores, k, train.X[batch])
    elapsed = time.perf_counter() - start_time
    per_user = metrics.ranking_metrics(recommendations, [relevant[u] for u in users], k)
    popularity = train.item_counts()
    summary = {name: float(values.mean()) for name, values in per_user.items()}
    summary.update(
        coverage=metrics.catalog_coverage(recommendations, int((popularity > 0).sum())),
        long_tail_share=metrics.long_tail_share(recommendations, popularity),
        novelty_bits=metrics.novelty(recommendations, popularity, train.n_users),
        users_evaluated=len(users),
        scoring_seconds=elapsed,
    )
    if item_features is not None:
        summary["diversity"] = metrics.intra_list_diversity(recommendations, item_features)
    frame = pd.DataFrame(per_user)
    frame.insert(0, "user", users)
    return RankingResult(summary, frame, recommendations)


def evaluate_rating(
    model: Recommender, train: Interactions, test: pd.DataFrame
) -> dict[str, float]:
    """RMSE and MAE of star predictions (clipped to the 1-5 scale) on held-out ratings."""
    users = train.user_index(test["user_id"])
    items = train.item_index(test["movie_id"])
    predictions = np.clip(model.predict(users, items), 1.0, 5.0)
    truth = test["rating"].to_numpy(dtype=float)
    return {
        "rmse": metrics.rmse(truth, predictions),
        "mae": metrics.mae(truth, predictions),
        "ratings_evaluated": len(truth),
    }
