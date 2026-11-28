"""Exploratory data analysis: the tables behind the EDA notebook and charts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .data import GENRES, MovieLens
from .features import decade_of, genre_matrix


def gini(values: np.ndarray) -> float:
    """Gini coefficient of a non-negative distribution (0 = perfectly equal, 1 = one item has all)."""
    x = np.sort(np.asarray(values, dtype=float))
    n = len(x)
    ranks = np.arange(1, n + 1)
    return float(((2 * ranks - n - 1) * x).sum() / (n * x.sum()))


def overview(ml: MovieLens) -> dict[str, float]:
    r = ml.ratings
    n_users, n_rated = r["user_id"].nunique(), r["movie_id"].nunique()
    dates = pd.to_datetime(r["timestamp"], unit="s")
    return {
        "ratings": len(r),
        "users": n_users,
        "movies_in_catalogue": len(ml.movies),
        "movies_rated": n_rated,
        "density": len(r) / (n_users * n_rated),
        "mean_rating": float(r["rating"].mean()),
        "first_rating": str(dates.min().date()),
        "last_rating": str(dates.max().date()),
    }


def rating_distribution(ratings: pd.DataFrame) -> pd.DataFrame:
    counts = ratings["rating"].value_counts().sort_index()
    return pd.DataFrame(
        {
            "rating": counts.index,
            "count": counts.to_numpy(),
            "share": (counts / counts.sum()).to_numpy(),
        }
    )


def popularity_concentration(ratings: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Lorenz-style curve: share of all ratings captured by the most-rated x% of movies."""
    counts = ratings.groupby("movie_id").size().sort_values(ascending=False).to_numpy()
    cumulative = np.cumsum(counts) / counts.sum()
    share_of_movies = np.arange(1, len(counts) + 1) / len(counts)
    curve = pd.DataFrame({"share_of_movies": share_of_movies, "share_of_ratings": cumulative})

    def top(fraction: float) -> float:
        return float(cumulative[max(1, int(round(len(counts) * fraction))) - 1])

    stats = {
        "top_1pct_share": top(0.01),
        "top_10pct_share": top(0.10),
        "top_20pct_share": top(0.20),
        "gini": gini(counts),
        "median_ratings_per_movie": float(np.median(counts)),
        "share_movies_under_20_ratings": float(np.mean(counts < 20)),
        "max_ratings_per_movie": int(counts.max()),
    }
    return curve, stats


def user_activity(ratings: pd.DataFrame) -> tuple[pd.Series, dict[str, float]]:
    """Ratings per user, and how much of it happened in a single sign-up session."""
    per_user = ratings.groupby("user_id").size()
    first = ratings.groupby("user_id")["timestamp"].transform("min")
    within_day = (ratings["timestamp"] - first) < 24 * 3600
    span_days = ratings.groupby("user_id")["timestamp"].agg(lambda s: (s.max() - s.min()) / 86400)
    stats = {
        "min_ratings_per_user": int(per_user.min()),
        "median_ratings_per_user": float(per_user.median()),
        "mean_ratings_per_user": float(per_user.mean()),
        "max_ratings_per_user": int(per_user.max()),
        "share_users_all_ratings_within_24h": float((span_days < 1).mean()),
        "share_ratings_in_first_24h": float(within_day.mean()),
        "gini_ratings_per_user": gini(per_user.to_numpy()),
    }
    return per_user, stats


def monthly_volume(ratings: pd.DataFrame) -> pd.DataFrame:
    months = pd.to_datetime(ratings["timestamp"], unit="s").dt.to_period("M")
    counts = months.value_counts().sort_index()
    return pd.DataFrame({"month": counts.index.to_timestamp(), "ratings": counts.to_numpy()})


def _with_genres(ratings: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    """One row per (rating, genre of the rated movie)."""
    genres = movies.set_index("movie_id")["genres"].str.split("|").explode().rename("genre")
    return ratings.join(genres, on="movie_id")


def genre_summary(ratings: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    """Per genre: catalogue size, ratings received, share of all ratings and mean rating.

    Multi-genre movies count towards each of their genres, so shares add up to more than 1.
    """
    long = _with_genres(ratings, movies)
    stats = long.groupby("genre")["rating"].agg(ratings="size", mean_rating="mean")
    stats["share_of_ratings"] = stats["ratings"] / len(ratings)
    stats["movies"] = genre_matrix(movies).sum(axis=0).astype(int)
    stats = stats.reindex(list(GENRES))
    return stats.reset_index().sort_values("ratings", ascending=False).reset_index(drop=True)


def decade_summary(ratings: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    decades = pd.Series(decade_of(movies["year"]), index=movies["movie_id"], name="decade")
    joined = ratings.join(decades, on="movie_id")
    out = joined.groupby("decade")["rating"].agg(ratings="size", mean_rating="mean")
    out["movies"] = decades.value_counts()
    out["movies_rated"] = joined.groupby("decade")["movie_id"].nunique()
    return out.reset_index()


def demographic_summary(ratings: pd.DataFrame, users: pd.DataFrame, column: str) -> pd.DataFrame:
    joined = ratings.join(users.set_index("user_id")[column], on="user_id")
    out = joined.groupby(column, observed=True).agg(
        ratings=("rating", "size"), mean_rating=("rating", "mean")
    )
    out["users"] = users[column].value_counts()
    out["share_of_users"] = out["users"] / out["users"].sum()
    out["ratings_per_user"] = out["ratings"] / out["users"]
    return out.reset_index()


def popularity_vs_quality(
    ratings: pd.DataFrame, min_ratings: int = 20
) -> tuple[pd.DataFrame, dict]:
    per_movie = ratings.groupby("movie_id")["rating"].agg(ratings="size", mean_rating="mean")
    kept = per_movie[per_movie["ratings"] >= min_ratings]
    rho, p_value = spearmanr(kept["ratings"], kept["mean_rating"])
    return per_movie.reset_index(), {
        "spearman_rho": float(rho),
        "p_value": float(p_value),
        "movies": len(kept),
    }


def top_rated(
    ratings: pd.DataFrame, movies: pd.DataFrame, n: int = 10, prior_strength: float = 500.0
) -> pd.DataFrame:
    """Best-loved movies by Bayesian average, so a handful of 5-star votes cannot win."""
    mu = ratings["rating"].mean()
    stats = ratings.groupby("movie_id")["rating"].agg(ratings="size", mean_rating="mean")
    stats["bayesian_average"] = (stats["ratings"] * stats["mean_rating"] + prior_strength * mu) / (
        stats["ratings"] + prior_strength
    )
    best = stats.sort_values("bayesian_average", ascending=False).head(n)
    return best.join(movies.set_index("movie_id")[["title", "genres"]]).reset_index()


def most_polarizing(
    ratings: pd.DataFrame, movies: pd.DataFrame, n: int = 10, min_ratings: int = 300
) -> pd.DataFrame:
    """Movies with the widest spread of opinions (highest rating standard deviation)."""
    stats = ratings.groupby("movie_id")["rating"].agg(ratings="size", mean_rating="mean", std="std")
    stats["share_1_star"] = (
        ratings.assign(one=ratings["rating"] == 1).groupby("movie_id")["one"].mean()
    )
    stats["share_5_star"] = (
        ratings.assign(five=ratings["rating"] == 5).groupby("movie_id")["five"].mean()
    )
    stats = stats[stats["ratings"] >= min_ratings].sort_values("std", ascending=False).head(n)
    return stats.join(movies.set_index("movie_id")[["title", "genres"]]).reset_index()


def genre_gender_gap(
    ratings: pd.DataFrame, users: pd.DataFrame, movies: pd.DataFrame
) -> pd.DataFrame:
    """Mean rating by women minus mean rating by men, per genre (positive = women rate higher)."""
    long = _with_genres(ratings, movies).join(users.set_index("user_id")["gender"], on="user_id")
    pivot = long.pivot_table(index="genre", columns="gender", values="rating", aggfunc="mean")
    share = long.pivot_table(index="genre", columns="gender", values="rating", aggfunc="size")
    out = pd.DataFrame(
        {
            "mean_rating_women": pivot["F"],
            "mean_rating_men": pivot["M"],
            "gap_women_minus_men": pivot["F"] - pivot["M"],
            "share_of_ratings_by_women": share["F"] / share.sum(axis=1),
        }
    )
    return (
        out.reindex(list(GENRES))
        .reset_index()
        .sort_values("gap_women_minus_men")
        .reset_index(drop=True)
    )
