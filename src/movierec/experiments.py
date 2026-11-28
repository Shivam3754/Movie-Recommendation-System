"""The experiments behind every number in the README.

* :func:`run_rating_benchmark` - star-rating prediction (RMSE / MAE).
* :func:`run_ranking_benchmark` - top-10 recommendation quality (NDCG@10 and friends).
* :func:`run_cold_start` - how many ratings a brand-new user needs before personalisation helps.
* :func:`analyze_personas` / :func:`analyze_movie_clusters` - the clustering study.

Hyperparameters are always chosen on a *validation* split carved out of the training data;
the test split is touched once, by the final, tuned models.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from . import config, metrics
from .clustering import (
    MethodComparison,
    TasteClusters,
    bootstrap_stability,
    compare_methods,
    demographic_association,
    hdbscan_sweep,
    movie_embeddings,
    profile_movie_clusters,
    profile_user_clusters,
    scan_gmm,
    scan_kmeans,
    select_k,
)
from .data import MovieLens
from .evaluation import evaluate_ranking, evaluate_rating, top_k_items
from .features import TasteFeaturizer, content_features, genre_matrix
from .interactions import Interactions, binarize
from .models import (
    EASE,
    BiasBaseline,
    BiasedMF,
    ClusterCF,
    ContentBased,
    GlobalMean,
    ItemKNN,
    ItemKNNRating,
    Popularity,
    PureSVD,
    Recommender,
    TopRated,
)
from .split import chronological, temporal_user_split, user_holdout_split

# --------------------------------------------------------------------------- data splits


def catalog_ids(ml: MovieLens) -> tuple[np.ndarray, np.ndarray]:
    """All user ids and the full movie catalogue (including never-rated movies)."""
    return np.sort(ml.users["user_id"].to_numpy()), np.sort(ml.movies["movie_id"].to_numpy())


@dataclass
class Splits:
    """train/test for the final evaluation; fit/validation (inside train) for tuning."""

    train: Interactions
    test: pd.DataFrame
    fit: Interactions
    validation: pd.DataFrame


def make_splits(
    ml: MovieLens, test_fraction: float = config.TEST_FRACTION, seed: int = config.SEED
) -> Splits:
    user_ids, item_ids = catalog_ids(ml)
    train, test = temporal_user_split(ml.ratings, test_fraction, seed)
    fit, validation = temporal_user_split(train, test_fraction, seed)
    return Splits(
        train=Interactions.from_frame(train, user_ids, item_ids),
        test=test,
        fit=Interactions.from_frame(fit, user_ids, item_ids),
        validation=validation,
    )


def item_genres(ml: MovieLens) -> np.ndarray:
    """0/1 genre matrix aligned with the catalogue order (used for list diversity)."""
    _, item_ids = catalog_ids(ml)
    return genre_matrix(ml.movies).loc[item_ids].to_numpy()


# --------------------------------------------------------------------------- model zoo


@dataclass
class ModelSpec:
    label: str
    family: str
    build: Callable[[dict], Recommender]
    grid: list[dict] = field(default_factory=lambda: [{}])


def ranking_specs(ml: MovieLens) -> list[ModelSpec]:
    _, item_ids = catalog_ids(ml)
    content = content_features(ml.movies.set_index("movie_id").loc[item_ids].reset_index())
    return [
        ModelSpec("Most popular", "Baseline", lambda p: Popularity()),
        ModelSpec(
            "Top rated (Bayesian average)",
            "Baseline",
            lambda p: TopRated(**p),
            [{"prior_strength": m} for m in (10, 100, 1000, 5000, 20000)],
        ),
        ModelSpec(
            "Content-based (genres + decade)",
            "Content-based",
            lambda p: ContentBased(content, **p),
            [{"weighting": w} for w in ("implicit", "centered", "liked")],
        ),
        ModelSpec(
            "Taste clusters (K-Means)",
            "Clustering",
            lambda p: ClusterCF(ml.movies, **p),
            [{"n_clusters": k} for k in (4, 8, 16, 32, 64, 128)],
        ),
        ModelSpec(
            "Item-kNN (cosine)",
            "Collaborative",
            lambda p: ItemKNN(**p),
            [{"k": k} for k in (50, 100, 200, 400, 800, 1600, 3200)],
        ),
        ModelSpec(
            "PureSVD (truncated SVD)",
            "Collaborative",
            lambda p: PureSVD(**p),
            [{"n_factors": f} for f in (5, 10, 15, 20, 30, 50, 100)],
        ),
        ModelSpec(
            "EASE (linear autoencoder)",
            "Collaborative",
            lambda p: EASE(**p),
            [{"l2": v} for v in (100, 300, 1000, 3000, 10000, 30000)],
        ),
    ]


def rating_specs(ml: MovieLens) -> list[ModelSpec]:
    return [
        ModelSpec("Global mean", "Baseline", lambda p: GlobalMean()),
        ModelSpec(
            "Baseline (user + movie bias)",
            "Baseline",
            lambda p: BiasBaseline(**p),
            [{"reg_user": r, "reg_item": r} for r in (1, 3, 5, 10, 25)],
        ),
        ModelSpec(
            "Taste clusters (K-Means)",
            "Clustering",
            lambda p: ClusterCF(ml.movies, **p),
            [{"n_clusters": k} for k in (2, 4, 8, 16, 32, 64)],
        ),
        ModelSpec(
            "Item-kNN (baseline-adjusted)",
            "Collaborative",
            lambda p: ItemKNNRating(**p),
            [{"k": k} for k in (10, 20, 40, 80)],
        ),
        ModelSpec(
            "Biased MF (ALS)",
            "Collaborative",
            lambda p: BiasedMF(**p),
            [{"n_factors": f, "reg": r} for f in (25, 50, 100) for r in (0.05, 0.1, 0.2)],
        ),
    ]


# --------------------------------------------------------------------------- benchmarks


@dataclass
class Benchmark:
    summary: pd.DataFrame  # one row per model, measured on the test split
    tuning: pd.DataFrame  # one row per hyperparameter setting, measured on validation
    best_params: dict[str, dict]
    per_user: pd.DataFrame | None = None  # per-user NDCG@k of every final model
    comparisons: dict[str, dict] = field(default_factory=dict)


def _fit_timed(model: Recommender, train: Interactions) -> tuple[Recommender, float]:
    start = time.perf_counter()
    model.fit(train)
    return model, time.perf_counter() - start


def run_rating_benchmark(ml: MovieLens, splits: Splits, verbose: bool = True) -> Benchmark:
    """Tune each rating model on validation RMSE, then report test RMSE / MAE."""
    tuning_rows, summary_rows, best_params = [], [], {}
    for spec in rating_specs(ml):
        trials = []
        for params in spec.grid:
            model, seconds = _fit_timed(spec.build(params), splits.fit)
            result = evaluate_rating(model, splits.fit, splits.validation)
            trials.append((result["rmse"], params))
            tuning_rows.append(
                {
                    "model": spec.label,
                    "params": params,
                    "val_rmse": result["rmse"],
                    "fit_seconds": seconds,
                }
            )
        best_rmse, params = min(trials, key=lambda t: t[0])
        best_params[spec.label] = params
        model, seconds = _fit_timed(spec.build(params), splits.train)
        result = evaluate_rating(model, splits.train, splits.test)
        summary_rows.append(
            {"model": spec.label, "family": spec.family, "params": params, "val_rmse": best_rmse,
             **result, "fit_seconds": seconds}
        )  # fmt: skip
        if verbose:
            print(f"  {spec.label:<32} test RMSE {result['rmse']:.4f}  ({params})")
    summary = pd.DataFrame(summary_rows).sort_values("rmse").reset_index(drop=True)
    return Benchmark(summary, pd.DataFrame(tuning_rows), best_params)


def run_ranking_benchmark(
    ml: MovieLens,
    splits: Splits,
    mf_params: dict | None = None,
    k: int = config.TOP_K,
    threshold: int = config.RELEVANT_RATING,
    n_boot: int = 1000,
    verbose: bool = True,
) -> Benchmark:
    """Tune each model on validation NDCG@k, then evaluate the tuned models on the test split.

    The explicit-rating MF model is included with its RMSE-tuned settings (``mf_params``) to
    show that the best rating predictor is not automatically the best recommender.
    """
    genres = item_genres(ml)
    specs = ranking_specs(ml)
    if mf_params is not None:
        specs.append(
            ModelSpec(
                "Biased MF (ALS), tuned for RMSE",
                "Collaborative",
                lambda p: BiasedMF(**p),
                [mf_params],
            )
        )
    tuning_rows, summary_rows, per_user, best_params = [], [], {}, {}
    for spec in specs:
        trials = []
        for params in spec.grid:
            model, seconds = _fit_timed(spec.build(params), splits.fit)
            result = evaluate_ranking(model, splits.fit, splits.validation, k, threshold)
            trials.append((result.summary["ndcg"], params))
            tuning_rows.append(
                {"model": spec.label, "params": params, "val_ndcg": result.summary["ndcg"],
                 "val_hit_rate": result.summary["hit_rate"], "fit_seconds": seconds}
            )  # fmt: skip
        best_ndcg, params = max(trials, key=lambda t: t[0])
        best_params[spec.label] = params
        model, seconds = _fit_timed(spec.build(params), splits.train)
        result = evaluate_ranking(model, splits.train, splits.test, k, threshold, genres)
        mean, low, high = metrics.bootstrap_ci(result.per_user["ndcg"].to_numpy(), n_boot)
        per_user[spec.label] = result.per_user.set_index("user")["ndcg"]
        summary_rows.append(
            {"model": spec.label, "family": spec.family, "params": params, "val_ndcg": best_ndcg,
             "ndcg": mean, "ndcg_ci_low": low, "ndcg_ci_high": high,
             **{key: value for key, value in result.summary.items() if key != "ndcg"},
             "fit_seconds": seconds}
        )  # fmt: skip
        if verbose:
            print(
                f"  {spec.label:<34} test NDCG@{k} {mean:.4f} [{low:.4f}, {high:.4f}]  ({params})"
            )
    summary = pd.DataFrame(summary_rows).sort_values("ndcg", ascending=False).reset_index(drop=True)
    per_user_frame = pd.DataFrame(per_user)
    best, runner_up = summary["model"].iloc[0], summary["model"].iloc[1]
    comparisons = {
        f"{best} vs {runner_up}": metrics.paired_bootstrap(
            per_user_frame[best].to_numpy(), per_user_frame[runner_up].to_numpy()
        ),
        f"{best} vs Most popular": metrics.paired_bootstrap(
            per_user_frame[best].to_numpy(), per_user_frame["Most popular"].to_numpy()
        ),
    }
    return Benchmark(summary, pd.DataFrame(tuning_rows), best_params, per_user_frame, comparisons)


# --------------------------------------------------------------------------- cold start

COLD_START_MODELS = (
    "Most popular",
    "Taste clusters (K-Means)",
    "Item-kNN (cosine)",
    "PureSVD (truncated SVD)",
    "EASE (linear autoencoder)",
)


def run_cold_start(
    ml: MovieLens,
    best_params: dict[str, dict],
    sizes: tuple[int, ...] = (1, 2, 3, 5, 10, 15, 20),
    new_user_fraction: float = 0.2,
    min_test_ratings: int = 10,
    k: int = config.TOP_K,
    threshold: int = config.RELEVANT_RATING,
    seed: int = config.SEED,
    n_boot: int = 500,
) -> pd.DataFrame:
    """Simulate sign-up: new users reveal their first n ratings, we recommend, then score the
    recommendations against everything they rated after their first ``max(sizes)`` ratings.

    The models never see the new users during training, and the test ratings are the same
    for every n, so the curves are directly comparable.
    """
    _, item_ids = catalog_ids(ml)
    known, new = user_holdout_split(ml.ratings, new_user_fraction, seed)
    train = Interactions.from_frame(known, np.sort(known["user_id"].unique()), item_ids)
    new = chronological(new, seed)
    position = new.groupby("user_id").cumcount()
    pool_size = max(sizes)
    pool, test = new[position < pool_size], new[position >= pool_size]
    pool_position = position[position < pool_size]

    n_test = test.groupby("user_id").size()
    n_liked = test[test["rating"] >= threshold].groupby("user_id").size()
    eligible = np.sort(np.intersect1d(n_test[n_test >= min_test_ratings].index, n_liked.index))
    liked = test[(test["rating"] >= threshold) & test["user_id"].isin(eligible)]
    relevant_by_user = {
        user: train.item_index(group.to_numpy())
        for user, group in liked.groupby("user_id")["movie_id"]
    }
    relevant = [relevant_by_user[user] for user in eligible]

    builders = {
        "Most popular": lambda: Popularity(),
        "Taste clusters (K-Means)": lambda: ClusterCF(
            ml.movies, **best_params["Taste clusters (K-Means)"]
        ),
        "Item-kNN (cosine)": lambda: ItemKNN(**best_params["Item-kNN (cosine)"]),
        "PureSVD (truncated SVD)": lambda: PureSVD(**best_params["PureSVD (truncated SVD)"]),
        "EASE (linear autoencoder)": lambda: EASE(**best_params["EASE (linear autoencoder)"]),
    }
    models = {name: build().fit(train) for name, build in builders.items()}

    rows = []
    in_pool = pool["user_id"].isin(eligible)
    for n in sizes:
        onboarding = pool[in_pool & (pool_position < n)]
        R_rows = train.rows_for(onboarding)
        assert np.array_equal(np.sort(onboarding["user_id"].unique()), eligible)
        seen = binarize(R_rows)
        for name, model in models.items():
            recs = top_k_items(model.score_rows(R_rows), k, seen)
            per_user = metrics.ranking_metrics(recs, relevant, k)
            mean, low, high = metrics.bootstrap_ci(per_user["ndcg"], n_boot, seed=seed)
            rows.append(
                {"model": name, "onboarding_ratings": n, "ndcg": mean, "ndcg_ci_low": low,
                 "ndcg_ci_high": high, "hit_rate": float(per_user["hit_rate"].mean()),
                 "precision": float(per_user["precision"].mean()), "users": len(eligible)}
            )  # fmt: skip
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- clustering study


@dataclass
class PersonaAnalysis:
    feature_names: list[str]
    features: np.ndarray
    embedding: np.ndarray  # standardised + PCA, what K-Means sees
    explained_variance: np.ndarray
    kmeans_scan: pd.DataFrame
    gmm_scan: pd.DataFrame
    stability: pd.DataFrame
    k_selection: pd.DataFrame
    hdbscan: pd.DataFrame
    chosen_k: int
    model: TasteClusters
    comparison: MethodComparison
    profile: pd.DataFrame
    genre_lift: pd.DataFrame
    association: pd.DataFrame
    user_ids: np.ndarray


def analyze_personas(
    ml: MovieLens,
    chosen_k: int | None = None,
    ks: range = range(2, 13),
    n_components: int = 8,
    seed: int = config.SEED,
    n_boot: int = 20,
) -> PersonaAnalysis:
    """Cluster all 6,040 users on what they watch (descriptive analysis, uses all ratings).

    ``chosen_k=None`` picks k by consensus of four criteria (:func:`select_k`).
    """
    user_ids, item_ids = catalog_ids(ml)
    full = Interactions.from_frame(ml.ratings, user_ids, item_ids)
    featurizer = TasteFeaturizer(ml.movies, item_ids).fit(full.X)
    features = featurizer.transform(full.X)
    # The embedding (standardise + PCA) does not depend on k, so fit it once for the scans.
    Z = TasteClusters(2, n_components, seed).fit(features).embedding_
    kmeans_scan = scan_kmeans(Z, ks, seed)
    gmm_scan = scan_gmm(Z, ks, seed)
    stability = bootstrap_stability(Z, ks, n_boot=n_boot, random_state=seed)
    suggested_k, k_selection = select_k(kmeans_scan, stability)
    k = chosen_k or suggested_k
    model = TasteClusters(k, n_components, seed).fit(features)
    comparison = compare_methods(model.embedding_, k, seed)
    profile, genre_lift = profile_user_clusters(
        model.labels_, full.X, full.R, user_ids, item_ids, ml.movies, ml.users,
        featurizer.genre_shares(full.X),
    )  # fmt: skip
    association = demographic_association(
        model.labels_, ml.users.set_index("user_id").loc[user_ids]
    )
    return PersonaAnalysis(
        feature_names=featurizer.feature_names_,
        features=features,
        embedding=model.embedding_,
        explained_variance=model.pca_.explained_variance_ratio_,
        kmeans_scan=kmeans_scan,
        gmm_scan=gmm_scan,
        stability=stability,
        k_selection=k_selection,
        hdbscan=hdbscan_sweep(model.embedding_),
        chosen_k=k,
        model=model,
        comparison=comparison,
        profile=profile,
        genre_lift=genre_lift,
        association=association,
        user_ids=user_ids,
    )


@dataclass
class MovieClusterAnalysis:
    items: np.ndarray  # catalogue indices of the clustered movies
    embedding: np.ndarray
    scan: pd.DataFrame
    chosen_k: int
    labels: np.ndarray
    profile: pd.DataFrame


def analyze_movie_clusters(
    ml: MovieLens,
    chosen_k: int = 12,
    ks: range = range(4, 31, 2),
    n_factors: int = 32,
    min_ratings: int = 50,
    seed: int = config.SEED,
) -> MovieClusterAnalysis:
    """Cluster movies that are liked by the same people (SVD embeddings + K-Means)."""
    user_ids, item_ids = catalog_ids(ml)
    full = Interactions.from_frame(ml.ratings, user_ids, item_ids)
    items, embedding = movie_embeddings(full.R, n_factors, min_ratings, seed)
    scan = scan_kmeans(embedding, ks, seed)
    raw = KMeans(n_clusters=chosen_k, n_init=20, random_state=seed).fit_predict(embedding)
    order = np.argsort(-np.bincount(raw, minlength=chosen_k), kind="stable")
    relabel = np.empty(chosen_k, dtype=int)
    relabel[order] = np.arange(chosen_k)
    labels = relabel[raw]
    profile = profile_movie_clusters(labels, items, full.R, item_ids, ml.movies)
    return MovieClusterAnalysis(items, embedding, scan, chosen_k, labels, profile)
