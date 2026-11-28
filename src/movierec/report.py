"""Run the whole study and write every figure, table and headline number to ``reports/``.

``python -m movierec report`` is the single command behind the README: nothing in it is
typed in by hand.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

from . import config, eda, plots
from .data import MovieLens, load_movielens
from .experiments import (
    analyze_movie_clusters,
    analyze_personas,
    make_splits,
    run_cold_start,
    run_ranking_benchmark,
    run_rating_benchmark,
)

TUNED_PARAMETER = {
    "Top rated (Bayesian average)": "prior_strength",
    "Taste clusters (K-Means)": "n_clusters",
    "Item-kNN (cosine)": "k",
    "PureSVD (truncated SVD)": "n_factors",
    "EASE (linear autoencoder)": "l2",
}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _write_json(data: dict, path: Path) -> None:
    path.write_text(json.dumps(_jsonable(data), indent=2) + "\n")


def _markdown(frame: pd.DataFrame, floatfmt: str = ".4f") -> str:
    """Small dependency-free DataFrame -> GitHub markdown table."""

    def cell(v):
        if isinstance(v, float):
            return format(v, floatfmt)
        if isinstance(v, list | tuple):
            return ", ".join(str(x) for x in v)
        return str(v)

    header = "| " + " | ".join(frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *rows])


def _log(message: str, start: float, verbose: bool) -> None:
    if verbose:
        print(f"[{time.perf_counter() - start:6.1f}s] {message}", flush=True)


def movie_cluster_label(row: pd.Series) -> str:
    decade = (row["median_year"] // 10) * 10
    return (
        f"{row['top_genres'][0]} & {row['top_genres'][1]} · {decade}s · ★{row['mean_rating']:.1f}"
    )


def build_report(
    ml: MovieLens | None = None, reports_dir: Path | None = None, verbose: bool = True
) -> dict:
    start = time.perf_counter()
    reports_dir = Path(reports_dir) if reports_dir is not None else config.REPORTS_DIR
    figures, tables = reports_dir / "figures", reports_dir / "metrics"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    ml = ml if ml is not None else load_movielens()
    summary: dict = {}

    # ------------------------------------------------------------------ 1. EDA
    overview = eda.overview(ml)
    distribution = eda.rating_distribution(ml.ratings)
    curve, tail = eda.popularity_concentration(ml.ratings)
    per_user, activity = eda.user_activity(ml.ratings)
    monthly = eda.monthly_volume(ml.ratings)
    genres = eda.genre_summary(ml.ratings, ml.movies)
    decades = eda.decade_summary(ml.ratings, ml.movies)
    gap = eda.genre_gender_gap(ml.ratings, ml.users, ml.movies)
    ages = eda.demographic_summary(ml.ratings, ml.users, "age_group")
    genders = eda.demographic_summary(ml.ratings, ml.users, "gender")
    _, quality = eda.popularity_vs_quality(ml.ratings)
    best_movies = eda.top_rated(ml.ratings, ml.movies)
    polarizing = eda.most_polarizing(ml.ratings, ml.movies)
    for name, frame in {
        "eda_genres": genres, "eda_decades": decades, "eda_gender_gap": gap, "eda_age_groups": ages,
        "eda_gender": genders, "eda_top_rated": best_movies, "eda_polarizing": polarizing,
        "eda_rating_distribution": distribution,
    }.items():  # fmt: skip
        frame.to_csv(tables / f"{name}.csv", index=False)
    plots.save(
        lambda t: plots.fig_rating_distribution(distribution, overview["mean_rating"], t),
        "eda_rating_distribution",
        figures,
    )
    plots.save(lambda t: plots.fig_long_tail(curve, tail, t), "eda_long_tail", figures)
    plots.save(
        lambda t: plots.fig_user_activity(per_user, activity, monthly, t),
        "eda_user_activity",
        figures,
    )
    plots.save(
        lambda t: plots.fig_genres(genres, overview["mean_rating"], t), "eda_genres", figures
    )
    plots.save(lambda t: plots.fig_decades(decades, t), "eda_decades", figures)
    plots.save(lambda t: plots.fig_gender_gap(gap, t), "eda_gender_gap", figures)
    summary["eda"] = {**overview, **tail, **activity, "popularity_vs_mean_rating": quality,
                      "share_female_users": float((ml.users["gender"] == "F").mean())}  # fmt: skip
    _log("EDA done", start, verbose)

    # ------------------------------------------------------------------ 2. user personas
    personas = analyze_personas(ml)
    profile = personas.profile
    personas.k_selection.to_csv(tables / "personas_k_selection.csv", index=False)
    personas.gmm_scan.to_csv(tables / "personas_gmm_bic.csv", index=False)
    personas.comparison.summary.to_csv(tables / "personas_method_comparison.csv", index=False)
    personas.comparison.agreement.to_csv(tables / "personas_method_agreement.csv")
    personas.hdbscan.to_csv(tables / "personas_hdbscan_sweep.csv", index=False)
    personas.association.to_csv(tables / "personas_demographics.csv", index=False)
    profile.to_csv(tables / "personas_profile.csv", index=False)
    personas.genre_lift.to_csv(tables / "personas_genre_lift.csv")
    names = list(profile["persona"])
    overall_female = float((ml.users["gender"] == "F").mean())
    plots.save(
        lambda t: plots.fig_k_selection(
            personas.k_selection, personas.gmm_scan, personas.chosen_k, t
        ),
        "personas_k_selection",
        figures,
    )
    plots.save(
        lambda t: plots.fig_persona_heatmap(personas.genre_lift, t),
        "personas_genre_heatmap",
        figures,
    )
    plots.save(
        lambda t: plots.fig_persona_map(personas.embedding, personas.model.labels_, names, t),
        "personas_map",
        figures,
    )
    plots.save(
        lambda t: plots.fig_persona_scorecard(profile, overall_female, t),
        "personas_scorecard",
        figures,
    )
    chosen = personas.k_selection.set_index("k").loc[personas.chosen_k]
    summary["personas"] = {
        "chosen_k": personas.chosen_k,
        "silhouette": float(chosen["silhouette"]),
        "davies_bouldin": float(chosen["davies_bouldin"]),
        "stability_ari": float(chosen["ari_mean"]),
        "pca_variance_explained": float(personas.explained_variance.sum()),
        "personas": profile[
            ["persona", "users", "share_of_users", "top_genres", "signature_movies"]
        ].to_dict("records"),
        "method_comparison": personas.comparison.summary.to_dict("records"),
        "hdbscan": personas.hdbscan.to_dict("records"),
        "demographic_association": personas.association.to_dict("records"),
    }
    _log(f"personas done (k = {personas.chosen_k})", start, verbose)

    # ------------------------------------------------------------------ 3. movie clusters
    movies = analyze_movie_clusters(ml)
    movie_profile = movies.profile.copy()
    movie_profile.insert(1, "name", movie_profile.apply(movie_cluster_label, axis=1))
    movie_profile.to_csv(tables / "movie_clusters.csv", index=False)
    movies.scan.to_csv(tables / "movie_clusters_k_scan.csv", index=False)
    coords = TSNE(
        n_components=2, perplexity=30, init="pca", random_state=config.SEED
    ).fit_transform(movies.embedding)
    plots.save(
        lambda t: plots.fig_movie_clusters(coords, movies.labels, movie_profile, t),
        "movie_clusters_map",
        figures,
    )
    summary["movie_clusters"] = {
        "chosen_k": movies.chosen_k,
        "movies_clustered": int(len(movies.items)),
        "silhouette_range": [
            float(movies.scan["silhouette"].min()),
            float(movies.scan["silhouette"].max()),
        ],
        "nmi_vs_primary_genre": movies.profile.attrs["nmi_vs_primary_genre"],
        "clusters": movie_profile[["name", "movies", "mean_rating", "examples"]].to_dict("records"),
    }
    _log("movie clusters done", start, verbose)

    # ------------------------------------------------------------------ 4. benchmarks
    splits = make_splits(ml)
    rating = run_rating_benchmark(ml, splits, verbose=verbose)
    _log("rating benchmark done", start, verbose)
    ranking = run_ranking_benchmark(
        ml, splits, mf_params=rating.best_params["Biased MF (ALS)"], verbose=verbose
    )
    _log("ranking benchmark done", start, verbose)
    rating.summary.to_csv(tables / "rating_results.csv", index=False)
    rating.tuning.to_csv(tables / "rating_tuning.csv", index=False)
    ranking.summary.to_csv(tables / "ranking_results.csv", index=False)
    ranking.tuning.to_csv(tables / "ranking_tuning.csv", index=False)
    _write_json(
        {"ranking": ranking.best_params, "rating": rating.best_params}, tables / "best_params.json"
    )
    _write_json(ranking.comparisons, tables / "significance.json")
    plots.save(
        lambda t: plots.fig_ranking(ranking.summary, config.TOP_K, t), "models_ranking", figures
    )
    plots.save(
        lambda t: plots.fig_tradeoff(ranking.summary, config.TOP_K, t), "models_tradeoff", figures
    )
    plots.save(lambda t: plots.fig_rating(rating.summary, t), "models_rating", figures)
    plots.save(
        lambda t: plots.fig_tuning(ranking.tuning, TUNED_PARAMETER, t), "models_tuning", figures
    )
    summary["splits"] = {
        "train_ratings": splits.train.n_ratings,
        "test_ratings": len(splits.test),
        "fit_ratings": splits.fit.n_ratings,
        "validation_ratings": len(splits.validation),
    }
    summary["ranking"] = ranking.summary.drop(columns=["params"]).to_dict("records")
    summary["ranking_significance"] = ranking.comparisons
    summary["rating"] = rating.summary.drop(columns=["params"]).to_dict("records")
    summary["best_params"] = {"ranking": ranking.best_params, "rating": rating.best_params}

    # ------------------------------------------------------------------ 5. cold start
    cold = run_cold_start(ml, ranking.best_params)
    cold.to_csv(tables / "cold_start.csv", index=False)
    plots.save(lambda t: plots.fig_cold_start(cold, t), "cold_start", figures)
    summary["cold_start"] = cold.to_dict("records")
    _log("cold start done", start, verbose)

    _write_json(summary, tables / "summary.json")
    (reports_dir / "results.md").write_text(
        results_markdown(ranking.summary, rating.summary, profile, movie_profile, cold)
    )
    _log(f"report written to {reports_dir}", start, verbose)
    return summary


def results_markdown(ranking, rating, personas, movie_clusters, cold) -> str:
    rank_cols = ["model", "ndcg", "ndcg_ci_low", "ndcg_ci_high", "precision", "recall", "hit_rate",
                 "coverage", "long_tail_share", "params"]  # fmt: skip
    rate_cols = ["model", "rmse", "mae", "params"]
    persona_cols = ["persona", "users", "share_of_users", "top_genres", "signature_movies", "share_female",
                    "median_ratings_per_user"]  # fmt: skip
    cold_wide = cold.pivot(index="onboarding_ratings", columns="model", values="ndcg").reset_index()
    parts = [
        "# Results (generated by `python -m movierec report`)\n",
        "## Top-10 ranking (test split)\n",
        _markdown(ranking[rank_cols]),
        "",
        "## Rating prediction (test split)\n",
        _markdown(rating[rate_cols]),
        "",
        "## User taste personas\n",
        _markdown(personas[persona_cols], ".3f"),
        "",
        "## Movie clusters\n",
        _markdown(movie_clusters[["name", "movies", "mean_rating", "examples"]], ".2f"),
        "",
        "## Cold start: NDCG@10 by number of onboarding ratings\n",
        _markdown(cold_wide),
        "",
    ]
    return "\n".join(parts)
