"""A small synthetic dataset shaped like MovieLens 1M, so the tests never need the real data.

Four groups of users each prefer one group of 15 movies (sci-fi/action, romance, family,
classics) and rate a few movies outside it. Two "rare" movies have only a handful of
ratings and two movies are in the catalogue but never rated, as in the real data. Movie
ids are spaced out (1, 4, 7, ...) so a test catches any mix-up of ids and matrix indices.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from movierec.data import MovieLens, validate
from movierec.experiments import catalog_ids
from movierec.interactions import Interactions

GROUPS = {
    "scifi": (["Action|Sci-Fi", "Action|Thriller", "Sci-Fi", "Sci-Fi|Adventure"], (1978, 1999)),
    "romance": (["Comedy|Romance", "Romance", "Drama|Romance"], (1985, 1999)),
    "family": (["Animation|Children's", "Children's|Comedy", "Animation|Musical"], (1989, 1999)),
    "classic": (["Film-Noir|Thriller", "Western", "Drama|War"], (1940, 1965)),
}
MOVIES_PER_GROUP = 15
N_USERS = 240


def _make_movielens(seed: int = 7) -> MovieLens:
    rng = np.random.default_rng(seed)
    rows, group_of_movie = [], []
    for group, (genres, (first, last)) in GROUPS.items():
        for i in range(MOVIES_PER_GROUP):
            rows.append((genres[i % len(genres)], int(rng.integers(first, last + 1))))
            group_of_movie.append(group)
    rows += [("Drama", 1995), ("Documentary", 1997)]  # rare: rated by five users each
    group_of_movie += ["rare", "rare"]
    rows += [("Horror", 1999), ("Mystery", 1998)]  # in the catalogue, never rated
    group_of_movie += ["unrated", "unrated"]

    movie_ids = 1 + 3 * np.arange(len(rows))
    years = np.array([year for _, year in rows])
    movies = pd.DataFrame(
        {
            "movie_id": movie_ids.astype("int32"),
            "title": [f"Movie {m} ({y})" for m, y in zip(movie_ids, years, strict=True)],
            "year": years,
            "genres": [genres for genres, _ in rows],
            "raw_title": [f"Movie {m} ({y})" for m, y in zip(movie_ids, years, strict=True)],
        }
    )
    group_of_movie = np.array(group_of_movie)

    # stars = generosity of the user + quality of the movie + taste match + noise
    quality = dict(zip(movie_ids, rng.normal(0, 0.6, len(movie_ids)), strict=True))
    group_names = list(GROUPS)
    ratings = []
    for user in range(1, N_USERS + 1):
        group = group_names[(user - 1) % len(group_names)]
        favourites = movie_ids[group_of_movie == group]
        others = movie_ids[np.isin(group_of_movie, [g for g in group_names if g != group])]
        liked = rng.choice(favourites, int(rng.integers(6, 13)), replace=False)
        other = rng.choice(others, int(rng.integers(2, 6)), replace=False)
        picked = np.r_[liked, other]
        match = np.r_[np.full(len(liked), 0.8), np.full(len(other), -0.8)]
        if user <= 5:  # five users also rated each rare movie
            picked = np.r_[picked, movie_ids[group_of_movie == "rare"]]
            match = np.r_[match, [0.0, 0.0]]
        generosity = rng.normal(0, 0.5)
        noise = rng.normal(0, 0.5, len(picked))
        raw = 3.4 + generosity + np.array([quality[m] for m in picked]) + match + noise
        stars = np.clip(np.rint(raw), 1, 5).astype(int)
        times = 978_300_000 + np.sort(rng.integers(0, 10_000_000, len(picked)))
        order = rng.permutation(len(picked))  # rating order is unrelated to movie id
        for movie, star, time in zip(picked[order], stars[order], times, strict=True):
            ratings.append((user, int(movie), int(star), int(time)))
    ratings = pd.DataFrame(ratings, columns=["user_id", "movie_id", "rating", "timestamp"]).astype(
        {"user_id": "int32", "movie_id": "int32", "rating": "int8", "timestamp": "int64"}
    )

    age_codes = np.array([1, 18, 25, 35, 45, 50, 56])
    age = rng.choice(age_codes, N_USERS)
    age_labels = {
        1: "Under 18",
        18: "18-24",
        25: "25-34",
        35: "35-44",
        45: "45-49",
        50: "50-55",
        56: "56+",
    }
    users = pd.DataFrame(
        {
            "user_id": np.arange(1, N_USERS + 1, dtype="int32"),
            "gender": rng.choice(["F", "M"], N_USERS),
            "age": age,
            "age_group": pd.Categorical(
                [age_labels[a] for a in age], categories=list(age_labels.values()), ordered=True
            ),
            "occupation": rng.choice(["programmer", "writer", "scientist"], N_USERS),
            "zip_code": [f"{10000 + i}" for i in range(N_USERS)],
        }
    )
    ml = MovieLens(ratings, movies, users)
    validate(ml)
    return ml


@pytest.fixture(scope="session")
def ml() -> MovieLens:
    return _make_movielens()


@pytest.fixture(scope="session")
def interactions(ml: MovieLens) -> Interactions:
    user_ids, item_ids = catalog_ids(ml)
    return Interactions.from_frame(ml.ratings, user_ids, item_ids)


@pytest.fixture(scope="session")
def movie_group(ml: MovieLens) -> np.ndarray:
    """Taste group of every movie, in catalogue (column) order."""
    names = []
    for group in GROUPS:
        names += [group] * MOVIES_PER_GROUP
    names += ["rare", "rare", "unrated", "unrated"]
    return np.array(names)


@pytest.fixture(scope="session")
def user_group(ml: MovieLens) -> np.ndarray:
    """Taste group of every user, in row order."""
    names = list(GROUPS)
    return np.array([names[(u - 1) % len(names)] for u in np.sort(ml.users["user_id"])])
