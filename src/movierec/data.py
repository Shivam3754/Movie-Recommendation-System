"""Download, load and validate the MovieLens 1M dataset.

The GroupLens licence does not allow redistribution, so the raw files are never
committed: :func:`download_movielens` fetches them from the official host and
checks the published checksum before anything is extracted.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
import ssl
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import config

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
ML1M_MD5 = "c4d9eecfca2ab87c1945afe126590906"  # published at ML1M_URL + ".md5"
ML1M_SHA256 = "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"

GENRES: tuple[str, ...] = (
    "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
    "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
)  # fmt: skip

AGE_GROUPS: dict[int, str] = {
    1: "Under 18", 18: "18-24", 25: "25-34", 35: "35-44", 45: "45-49", 50: "50-55", 56: "56+",
}  # fmt: skip

OCCUPATIONS: dict[int, str] = {
    0: "other / not specified", 1: "academic/educator", 2: "artist", 3: "clerical/admin",
    4: "college/grad student", 5: "customer service", 6: "doctor/health care",
    7: "executive/managerial", 8: "farmer", 9: "homemaker", 10: "K-12 student", 11: "lawyer",
    12: "programmer", 13: "retired", 14: "sales/marketing", 15: "scientist",
    16: "self-employed", 17: "technician/engineer", 18: "tradesman/craftsman",
    19: "unemployed", 20: "writer",
}  # fmt: skip


@dataclass(frozen=True)
class MovieLens:
    """The three MovieLens tables, cleaned and typed."""

    ratings: pd.DataFrame  # user_id, movie_id, rating (1-5), timestamp (unix seconds)
    movies: pd.DataFrame  # movie_id, title, year, genres ("A|B"), raw_title
    users: pd.DataFrame  # user_id, gender, age, age_group, occupation, zip_code


# --------------------------------------------------------------------------- download


def _ssl_contexts() -> Iterator[ssl.SSLContext]:
    """The system trust store first, then Mozilla's bundle from ``certifi`` if installed.

    Some machines ship a trust store without the root that signs files.grouplens.org.
    Falling back to certifi keeps certificate verification on, it only swaps the root list.
    """
    yield ssl.create_default_context()
    try:
        import certifi
    except ImportError:
        return
    yield ssl.create_default_context(cafile=certifi.where())


def _fetch(url: str, timeout: float = 120.0) -> bytes:
    last_error: Exception | None = None
    for context in _ssl_contexts():
        try:
            with urllib.request.urlopen(url, timeout=timeout, context=context) as response:
                return response.read()
        except urllib.error.URLError as error:
            if not isinstance(error.reason, ssl.SSLCertVerificationError):
                raise
            last_error = error
    assert last_error is not None
    raise last_error


def download_movielens(dest: Path | str | None = None, force: bool = False) -> Path:
    """Download and extract MovieLens 1M into ``dest`` and return the ``ml-1m`` folder."""
    dest = Path(dest) if dest is not None else config.RAW_DIR
    target = dest / "ml-1m"
    if (target / "ratings.dat").exists() and not force:
        return target

    payload = _fetch(ML1M_URL)
    sha256 = hashlib.sha256(payload).hexdigest()
    md5 = hashlib.md5(payload, usedforsecurity=False).hexdigest()
    if sha256 != ML1M_SHA256 or md5 != ML1M_MD5:
        raise RuntimeError(f"Checksum mismatch for {ML1M_URL} (md5 {md5}); refusing to extract.")

    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name in archive.namelist():
            if name.startswith(("/", "\\")) or ".." in Path(name).parts:
                raise RuntimeError(f"Unsafe path in archive: {name}")
        archive.extractall(dest)
    return target


# --------------------------------------------------------------------------- loading

_TITLE_YEAR = re.compile(r"^(?P<title>.*\S)\s*\((?P<year>\d{4})\)\s*$")
_TRAILING_ARTICLE = re.compile(
    r"^(?P<body>.*), (?P<article>The|A|An|La|Le|Les|Il|El|Das|Der|Die|L')$"
)


def display_title(title: str) -> str:
    """Move a trailing article to the front: ``"Matrix, The"`` -> ``"The Matrix"``.

    MovieLens keeps alternate titles in brackets, e.g.
    ``"City of Lost Children, The (Cité des enfants perdus, La)"``; only the main title moves.
    """
    main, bracket, alternate = title.partition(" (")
    match = _TRAILING_ARTICLE.match(main)
    if match:
        article = match["article"]
        main = (
            f"{article}{match['body']}" if article.endswith("'") else f"{article} {match['body']}"
        )
    return main + (bracket + alternate if bracket else "")


def _read_dat(path: Path, columns: list[str], dtype: dict | None = None) -> pd.DataFrame:
    """Read a ``::``-separated MovieLens file (latin-1, no quoting)."""
    text = Path(path).read_text(encoding="latin-1").replace("::", "\t")
    return pd.read_csv(
        io.StringIO(text), sep="\t", header=None, names=columns, dtype=dtype, quoting=csv.QUOTE_NONE
    )


def load_ratings(data_dir: Path | str) -> pd.DataFrame:
    ratings = _read_dat(
        Path(data_dir) / "ratings.dat", ["user_id", "movie_id", "rating", "timestamp"]
    )
    return ratings.astype(
        {"user_id": "int32", "movie_id": "int32", "rating": "int8", "timestamp": "int64"}
    )


def load_movies(data_dir: Path | str) -> pd.DataFrame:
    movies = _read_dat(Path(data_dir) / "movies.dat", ["movie_id", "raw_title", "genres"])
    parts = movies["raw_title"].str.extract(_TITLE_YEAR)
    if parts["year"].isna().any():
        bad = movies.loc[parts["year"].isna(), "raw_title"].tolist()[:3]
        raise ValueError(f"Could not parse a release year from titles such as {bad}")
    movies["year"] = parts["year"].astype(int)
    movies["title"] = parts["title"].map(display_title) + " (" + parts["year"] + ")"
    movies["movie_id"] = movies["movie_id"].astype("int32")
    return movies[["movie_id", "title", "year", "genres", "raw_title"]]


def load_users(data_dir: Path | str) -> pd.DataFrame:
    users = _read_dat(
        Path(data_dir) / "users.dat",
        ["user_id", "gender", "age", "occupation_code", "zip_code"],
        dtype={"zip_code": str},
    )
    users["user_id"] = users["user_id"].astype("int32")
    users["age_group"] = pd.Categorical(
        users["age"].map(AGE_GROUPS), categories=list(AGE_GROUPS.values()), ordered=True
    )
    users["occupation"] = users["occupation_code"].map(OCCUPATIONS)
    return users[["user_id", "gender", "age", "age_group", "occupation", "zip_code"]]


def validate(ml: MovieLens) -> None:
    """Raise ``ValueError`` if the tables break any assumption the analysis relies on."""
    ratings, problems = ml.ratings, []
    if ratings.duplicated(["user_id", "movie_id"]).any():
        problems.append("a user rated the same movie twice")
    if not ratings["rating"].between(1, 5).all():
        problems.append("ratings outside the 1-5 star scale")
    if ratings.isna().any().any():
        problems.append("missing values in ratings")
    if not ratings["movie_id"].isin(ml.movies["movie_id"]).all():
        problems.append("ratings for movies missing from movies.dat")
    if not ratings["user_id"].isin(ml.users["user_id"]).all():
        problems.append("ratings from users missing from users.dat")
    if ml.movies["movie_id"].duplicated().any() or ml.users["user_id"].duplicated().any():
        problems.append("duplicate movie or user ids")
    unknown = set(ml.movies["genres"].str.split("|").explode()) - set(GENRES)
    if unknown:
        problems.append(f"unknown genres {sorted(unknown)}")
    if problems:
        raise ValueError("MovieLens validation failed: " + "; ".join(problems))


def load_movielens(data_dir: Path | str | None = None, download: bool = True) -> MovieLens:
    """Load (downloading first if needed) and validate MovieLens 1M."""
    data_dir = Path(data_dir) if data_dir is not None else config.ML1M_DIR
    if not (data_dir / "ratings.dat").exists():
        if not download:
            raise FileNotFoundError(
                f"{data_dir} has no ratings.dat; run `python -m movierec download`"
            )
        data_dir = download_movielens(data_dir.parent)
    ml = MovieLens(load_ratings(data_dir), load_movies(data_dir), load_users(data_dir))
    validate(ml)
    return ml
