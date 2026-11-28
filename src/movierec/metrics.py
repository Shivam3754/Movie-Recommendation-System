"""Accuracy and beyond-accuracy metrics for recommendation lists."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def ranking_metrics(
    recommended: np.ndarray, relevant: Sequence[np.ndarray], k: int
) -> dict[str, np.ndarray]:
    """Per-user Precision@k, Recall@k, NDCG@k and HitRate@k with binary relevance.

    ``recommended`` is an (n_users, >=k) array of item indices in rank order and
    ``relevant[u]`` the held-out items user ``u`` liked (non-empty).
    """
    recommended = np.asarray(recommended)[:, :k]
    if len(recommended) != len(relevant):
        raise ValueError("one relevant set per recommendation list is required")
    n_relevant = np.array([len(items) for items in relevant])
    if (n_relevant == 0).any():
        raise ValueError("every user needs at least one relevant item")
    hits = np.zeros(recommended.shape, dtype=bool)
    for row, (items, liked) in enumerate(zip(recommended, relevant, strict=True)):
        hits[row] = np.isin(items, liked)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    ideal = np.cumsum(discounts)[np.minimum(n_relevant, k) - 1]
    n_hits = hits.sum(axis=1)
    return {
        "precision": n_hits / k,
        "recall": n_hits / n_relevant,
        "ndcg": (hits @ discounts) / ideal,
        "hit_rate": (n_hits > 0).astype(float),
    }


def catalog_coverage(recommended: np.ndarray, n_items: int) -> float:
    """Share of the recommendable catalogue that appears in at least one list."""
    return float(len(np.unique(recommended)) / n_items)


def long_tail_share(
    recommended: np.ndarray, item_popularity: np.ndarray, head_fraction: float = 0.1
) -> float:
    """Share of recommended slots filled by movies outside the most-rated ``head_fraction``."""
    rated = np.flatnonzero(item_popularity > 0)
    n_head = max(1, int(round(len(rated) * head_fraction)))
    head = rated[np.argsort(-item_popularity[rated], kind="stable")[:n_head]]
    return float(1.0 - np.isin(recommended, head).mean())


def novelty(recommended: np.ndarray, item_popularity: np.ndarray, n_users: int) -> float:
    """Mean self-information, -log2(share of users who rated the item), in bits."""
    share = np.maximum(item_popularity[recommended], 1) / n_users
    return float(np.mean(-np.log2(share)))


def intra_list_diversity(recommended: np.ndarray, item_features: np.ndarray) -> float:
    """Mean pairwise cosine distance between the items of each list (0 = identical items)."""
    feats = np.asarray(item_features, dtype=float)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    feats = feats / np.where(norms == 0, 1, norms)
    k = recommended.shape[1]
    vectors = feats[recommended]  # (n_users, k, d)
    sims = np.einsum("ukd,ujd->ukj", vectors, vectors)
    off_diagonal = (sims.sum(axis=(1, 2)) - np.trace(sims, axis1=1, axis2=2)) / (k * (k - 1))
    return float(np.mean(1.0 - off_diagonal))


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 1000, level: float = 0.95, seed: int = 42
) -> tuple[float, float, float]:
    """Mean of ``values`` with a percentile bootstrap confidence interval over users."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    alpha = (1.0 - level) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(values.mean()), float(low), float(high)


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, n_boot: int = 2000, level: float = 0.95, seed: int = 42
) -> dict[str, float]:
    """Is model ``a`` better than model ``b`` on the same users? Bootstraps the mean difference."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(axis=1)
    alpha = (1.0 - level) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return {
        "mean_difference": float(diff.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "share_of_resamples_a_not_better": float(np.mean(means <= 0)),
    }
